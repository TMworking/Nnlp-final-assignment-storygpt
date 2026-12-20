"""Skip-gram with negative sampling (SGNS) on top of BPE token IDs."""
from __future__ import annotations

import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def sgns_loss(center_vectors, positive_vectors, negative_vectors):
    """Mean SGNS loss over the batch.

    Shapes: centers [B,D], positives [B,D], negatives [B,K,D].
    Loss = -log sigmoid(u_c . v_o) - sum_k log sigmoid(-u_c . v_nk).
    Computed with softplus for numerical stability. Negatives are summed over K
    and the result is averaged over B only.
    """
    pos_score = (center_vectors * positive_vectors).sum(dim=-1)
    neg_score = (center_vectors.unsqueeze(1) * negative_vectors).sum(dim=-1)
    per_pair = F.softplus(-pos_score) + F.softplus(neg_score).sum(dim=-1)
    return per_pair.mean()


def build_pairs(docs, radius):
    """All directed (center, context) pairs within ``radius`` inside each doc."""
    pairs = []
    for doc in docs:
        n = len(doc)
        for i in range(n):
            c = int(doc[i])
            lo = max(0, i - radius)
            hi = min(n, i + radius + 1)
            for j in range(lo, hi):
                if j != i:
                    pairs.append((c, int(doc[j])))
    return pairs


def count_pairs(docs, radius):
    total = 0
    for doc in docs:
        n = len(doc)
        for i in range(n):
            total += min(radius, i) + min(radius, n - 1 - i)
    return total


def iter_pairs_lazy(docs, doc_order, radius):
    """Yield directed pairs of the documents in the given order."""
    for di in doc_order:
        doc = docs[di]
        n = len(doc)
        for i in range(n):
            c = int(doc[i])
            lo = max(0, i - radius)
            hi = min(n, i + radius + 1)
            for j in range(lo, hi):
                if j != i:
                    yield (c, int(doc[j]))


def build_negative_probs(freq, special_ids=None, power: float = 0.75):
    """q(i) = f_i^0.75 / sum over ordinary tokens with non-zero frequency."""
    freq = torch.as_tensor(freq, dtype=torch.float64).clone()
    if special_ids:
        for sid in special_ids:
            freq[int(sid)] = 0.0
    weights = freq.clamp_min(0).pow(power)
    total = weights.sum()
    if total <= 0:
        raise ValueError("No ordinary tokens with positive frequency for negatives")
    return (weights / total).to(torch.float32)


class NegativeSampler:
    """Draws K negative token IDs per positive context, excluding that context.

    Rejection sampling from q until the sampled token differs from the positive
    context is equivalent to sampling from q renormalised without that token.
    """

    def __init__(self, probs, generator=None):
        self.probs = probs.detach().clone().to(torch.float32)
        self.generator = generator
        self.allowed = self.probs > 0

    def probabilities_excluding(self, positive_id: int) -> torch.Tensor:
        mask = self.allowed.clone()
        if 0 <= positive_id < mask.numel():
            mask[positive_id] = False
        total = self.probs[mask].sum()
        if total <= 0:
            raise ValueError(
                f"No negative candidates left after excluding token {positive_id}")
        out = torch.zeros_like(self.probs)
        out[mask] = self.probs[mask] / total
        return out

    def sample(self, positive_ids, k: int):
        positive_ids = torch.as_tensor(positive_ids, dtype=torch.long)
        b = positive_ids.shape[0]
        # Fail explicitly if for some positive token no other candidate exists.
        for o in positive_ids.tolist():
            mask = self.allowed.clone()
            mask[o] = False
            if not bool(mask.any()):
                raise ValueError(
                    f"No negative candidates left after excluding token {o}")
        neg = torch.multinomial(self.probs, b * k, replacement=True,
                                generator=self.generator).view(b, k)
        for _ in range(1000):
            bad = neg == positive_ids.unsqueeze(1)
            if not bool(bad.any()):
                break
            count = int(bad.sum())
            repl = torch.multinomial(self.probs, count, replacement=True,
                                     generator=self.generator)
            neg[bad] = repl
        else:
            raise RuntimeError("Negative resampling did not converge")
        return neg


def embedding_norm_stats(table):
    table = table.detach().float().cpu()
    norms = table.norm(dim=-1)
    return {
        "mean_norm": float(norms.mean()),
        "std_norm": float(norms.std(unbiased=False)),
        "min_norm": float(norms.min()),
        "max_norm": float(norms.max()),
        "mean": float(table.mean()),
        "std": float(table.std(unbiased=False)),
        "shape": list(table.shape),
    }


@torch.no_grad()
def nearest_neighbors(U, tokenizer, token_ids, top_n=5):
    """Cosine nearest neighbours among ordinary tokens for given token IDs."""
    n_ord = tokenizer.ordinary_vocab_size
    table = U[:n_ord].detach().float()
    table = table / table.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    out = {}
    for tid in token_ids:
        tid = int(tid)
        sims = table @ table[tid]
        sims[tid] = -float("inf")
        values, indices = torch.topk(sims, min(top_n, n_ord - 1))
        out[tid] = [
            {
                "id": int(i),
                "token": tokenizer.token_text(int(i)),
                "cosine": float(v),
            }
            for v, i in zip(values.tolist(), indices.tolist())
        ]
    return out


def train_sgns(
    docs,
    tokenizer,
    *,
    vocab_size: int,
    d_model: int,
    positive_budget: int,
    k: int = 5,
    radius: int = 4,
    batch_size: int = 512,
    lr: float = 0.01,
    seed: int = 0,
    device: str | torch.device = "cpu",
    log_every: int = 1280,
    verbose: bool = True,
):
    """Train SGNS tables U (center) and V (context) and return artifacts.

    Positive pairs are streamed document by document in a shuffled document
    order, so no full pair list is materialised. A new shuffle starts when a
    pass over the selected stories ends.
    """
    device = torch.device(device)
    special = set(tokenizer.special_ids.values())
    clean_docs = [
        [int(t) for t in doc if int(t) not in special]
        for doc in docs
    ]
    clean_docs = [doc for doc in clean_docs if len(doc) > 0]
    pairs_per_pass = count_pairs(clean_docs, radius)
    if pairs_per_pass == 0:
        raise ValueError("No positive pairs in the SGNS training stories")

    freq = torch.zeros(vocab_size, dtype=torch.float64)
    for doc in clean_docs:
        for tid in doc:
            if 0 <= tid < vocab_size:
                freq[tid] += 1
    probs = build_negative_probs(freq, special)
    if int((probs > 0).sum()) <= 1:
        raise ValueError("Need at least two ordinary tokens for negative sampling")

    order_gen = torch.Generator().manual_seed(seed)
    sampler_gen = torch.Generator().manual_seed(seed + 1)
    sampler = NegativeSampler(probs, generator=sampler_gen)

    torch.manual_seed(seed)
    U = nn.Embedding(vocab_size, d_model).to(device)
    V = nn.Embedding(vocab_size, d_model).to(device)
    with torch.no_grad():
        g = torch.Generator().manual_seed(seed + 2)
        U.weight.normal_(0.0, 0.1, generator=g)
        V.weight.normal_(0.0, 0.1, generator=g)
    stats_before = embedding_norm_stats(U.weight)
    trained_mask = torch.zeros(vocab_size, dtype=torch.bool)
    trained_mask[probs.cpu() > 0] = True

    optimizer = torch.optim.Adam(list(U.parameters()) + list(V.parameters()), lr=lr)
    history = []
    processed = 0
    passes_started = 0
    seg_loss_sum = 0.0
    seg_pairs = 0
    start = time.perf_counter()

    def pair_stream():
        nonlocal passes_started
        while True:
            order = torch.randperm(len(clean_docs), generator=order_gen).tolist()
            passes_started += 1
            yield from iter_pairs_lazy(clean_docs, order, radius)

    stream = pair_stream()
    batch_centers = []
    batch_positives = []

    def flush_batch():
        nonlocal processed, seg_loss_sum, seg_pairs
        centers = torch.tensor(batch_centers, dtype=torch.long, device=device)
        positives = torch.tensor(batch_positives, dtype=torch.long, device=device)
        negatives = sampler.sample(torch.tensor(batch_positives, dtype=torch.long), k)
        c = U(centers)
        o = V(positives)
        n = V(negatives.to(device))
        loss = sgns_loss(c, o, n)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        take = len(batch_centers)
        processed += take
        seg_loss_sum += float(loss.detach()) * take
        seg_pairs += take
        batch_centers.clear()
        batch_positives.clear()
        if processed % log_every == 0 or processed == positive_budget:
            avg = seg_loss_sum / max(seg_pairs, 1)
            history.append({"pairs": processed, "loss": avg})
            if verbose:
                print(f"SGNS pairs={processed:>7} loss={avg:.4f}")
            seg_loss_sum = 0.0
            seg_pairs = 0

    while processed + len(batch_centers) < positive_budget:
        pair = next(stream)
        batch_centers.append(pair[0])
        batch_positives.append(pair[1])
        if len(batch_centers) == batch_size or processed + len(batch_centers) == positive_budget:
            flush_batch()

    elapsed = time.perf_counter() - start
    stats_after = embedding_norm_stats(U.weight)
    return {
        "U": U.weight.detach().cpu(),
        "V": V.weight.detach().cpu(),
        "history": history,
        "stats_before": stats_before,
        "stats_after": stats_after,
        "trained_mask": trained_mask,
        "probs": probs.cpu(),
        "pairs_per_pass": pairs_per_pass,
        "pairs_processed": processed,
        "passes_started": passes_started,
        "passes_equivalent": processed / pairs_per_pass,
        "k": k,
        "radius": radius,
        "elapsed_seconds": elapsed,
        "batch_size": batch_size,
        "lr": lr,
        "seed": seed,
    }


def make_scaled_transfer_table(result, vocab_size, d_model, target_std=0.02, seed=0):
    """Build the GPT input embedding from SGNS U.

    Exact formula on SGNS-trained ordinary rows:
        scaled_row = (U_row - mu_per_dim) / (sigma_per_dim + 1e-6) * target_std
    where mu/sigma are computed over ordinary rows with positive training
    frequency and unbiased=False. Special and unseen rows are replaced by
    deterministic N(0, target_std^2) draws (SGNS never trained them).
    """
    U = result["U"].float().clone()
    trained_mask = result["trained_mask"].bool().clone()
    table = torch.empty(vocab_size, d_model, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    table.normal_(0.0, target_std, generator=g)
    rows = U[trained_mask]
    mu = rows.mean(dim=0, keepdim=True)
    sigma = rows.std(dim=0, unbiased=False, keepdim=True) + 1e-6
    scaled = (U - mu) / sigma * target_std
    table[trained_mask] = scaled[trained_mask]
    transfer_info = {
        "formula": "scaled = (U - mu_per_dim) / (sigma_per_dim + 1e-6) * target_std",
        "target_std": target_std,
        "trained_rows": int(trained_mask.sum()),
        "mu": mu.squeeze(0).tolist(),
        "sigma": sigma.squeeze(0).tolist(),
        "unseen_and_special_init": f"N(0, {target_std}^2), seed={seed}",
    }
    return table, transfer_info
