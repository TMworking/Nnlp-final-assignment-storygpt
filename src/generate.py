"""Greedy / sampling / beam-search decoding implemented from scratch.

Forbidden special tokens (PAD, BOS, USER, ASSISTANT) are masked before any
choice so they can never be generated; EOS stays allowed.  The model always
receives the last ``context_length`` tokens with positions restarted at 0.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F


def _forbidden_mask(vocab_size: int, tokenizer):
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for name in ("<pad>", "<bos>", "<user>", "<assistant>"):
        tid = tokenizer.special_ids.get(name)
        if tid is not None:
            mask[tid] = True
    return mask


def _last_logits(model, context_ids: list[int], device) -> torch.Tensor:
    """Logits of the last position for one context (a plain ``[V]`` tensor)."""
    with torch.no_grad():
        x = torch.tensor([context_ids], dtype=torch.long, device=device)
        return model(x)[0, -1].float().cpu()


def _mask_forbidden(logits: torch.Tensor, forbidden: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(forbidden, float("-inf"))


def greedy_step(logits: torch.Tensor, forbidden: torch.Tensor) -> int:
    return int(_mask_forbidden(logits, forbidden).argmax().item())


def sampling_step(logits: torch.Tensor, forbidden: torch.Tensor, temperature: float,
                  generator: torch.Generator | None = None) -> int:
    """Draw one token from softmax(logits / temperature)."""
    if temperature <= 0:
        # Lab: T=0 is greedy; never divide by zero.
        return greedy_step(logits, forbidden)
    scaled = _mask_forbidden(logits.float(), forbidden) / temperature
    probs = F.softmax(scaled, dim=-1)
    if not bool(torch.isfinite(probs).all()):
        raise ValueError("Non-finite probability mass after masking")
    return int(torch.multinomial(probs, 1, generator=generator).item())


def _effective_context(context_ids, context_length: int):
    if len(context_ids) > context_length:
        return list(context_ids[-context_length:])
    return list(context_ids)


def _run_one(model, prompt_ids, max_new_tokens, step_fn, tokenizer, device):
    """Shared greedy/sampling loop; ``step_fn(logits)`` picks the next ID."""
    if max_new_tokens == 0:
        return [], False
    forbidden = _forbidden_mask(model.vocab_size, tokenizer)
    eos_id = tokenizer.eos_id
    context = list(prompt_ids)
    out: list[int] = []
    for _ in range(max_new_tokens):
        logits = _last_logits(model, _effective_context(context, model.context_length), device)
        nxt = step_fn(logits, forbidden)
        out.append(nxt)
        context.append(nxt)
        if nxt == eos_id:
            break
    return out, bool(out) and out[-1] == eos_id


def greedy(model, prompt_ids, max_new_tokens: int = 128, tokenizer=None, device=None):
    device = device or next(model.parameters()).device
    return _run_one(model, prompt_ids, max_new_tokens,
                    lambda logits, forb: greedy_step(logits, forb), tokenizer, device)


def sampling(model, prompt_ids, max_new_tokens: int = 128, tokenizer=None, device=None,
             temperature: float = 1.0, seed: int = 0):
    if temperature <= 0:
        raise ValueError("temperature must be > 0 for sampling (use greedy for argmax)")
    device = device or next(model.parameters()).device
    gen = torch.Generator().manual_seed(seed)
    return _run_one(model, prompt_ids, max_new_tokens,
                    lambda logits, forb: sampling_step(logits, forb, temperature, gen),
                    tokenizer, device)


def beam_search(model, prompt_ids, max_new_tokens: int = 128, tokenizer=None, device=None,
                beam_width: int = 4, temperature: float = 1.0):
    """Beam search with summed log-probabilities (no length normalisation).

    Finished beams are carried over unchanged; ties break lexicographically
    by token ID so equal scores always give the same winner.
    """
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")
    if temperature != 1.0:
        raise ValueError("Beam search uses temperature=1 without top-k in this lab")
    if max_new_tokens == 0:
        return [], False
    device = device or next(model.parameters()).device
    forbidden = _forbidden_mask(model.vocab_size, tokenizer)
    eos_id = tokenizer.eos_id

    # Each beam: (score, tuple(new_ids), done)
    beams: list[tuple[float, tuple[int, ...], bool]] = [(0.0, (), False)]
    for _step in range(max_new_tokens):
        if all(done for _, _, done in beams):
            break
        candidates: list[tuple[float, tuple[int, ...], bool]] = []
        for score, ids, done in beams:
            if done:
                candidates.append((score, ids, True))
                continue
            context = _effective_context(list(prompt_ids) + list(ids), model.context_length)
            logits = _last_logits(model, context, device)
            logp = F.log_softmax(_mask_forbidden(logits.float(), forbidden), dim=-1)
            # Consider expansions sorted by contribution so ties are stable;
            # pruning to the best ``beam_width`` expansions per beam is a
            # memory optimisation that keeps full-width semantics for the
            # mandatory tests where beam_width <= vocab size anyway.
            values, indices = torch.topk(logp, k=min(beam_width, logp.numel()))
            order = sorted(zip(values.tolist(), indices.tolist()), key=lambda t: (-t[0], t[1]))
            for value, tok in order:
                if not math.isfinite(value):
                    continue
                candidates.append((score + value, ids + (int(tok),), int(tok) == eos_id))
        if not candidates:
            break
        candidates.sort(key=lambda b: (-b[0], b[1]))
        beams = candidates[:beam_width]
    best_score, best_ids, best_done = sorted(beams, key=lambda b: (-b[0], b[1]))[0]
    return list(best_ids), bool(best_done)


def generate(model, prompt_ids, method: str = "greedy", max_new_tokens: int = 128,
             temperature: float = 1.0, beam_width: int = 4, seed: int = 0,
             tokenizer=None, device=None):
    """Unified interface returning ``(new_ids incl. EOS, ended_eos)``."""
    model.eval()
    if method == "greedy":
        return greedy(model, prompt_ids, max_new_tokens, tokenizer, device)
    if method == "sampling":
        return sampling(model, prompt_ids, max_new_tokens, tokenizer, device,
                        temperature=temperature, seed=seed)
    if method == "beam_search":
        return beam_search(model, prompt_ids, max_new_tokens, tokenizer, device,
                           beam_width=beam_width)
    raise ValueError(f"Unknown method {method!r}")


def generate_with_time(model, prompt_ids, method: str = "greedy", max_new_tokens: int = 128,
                       temperature: float = 1.0, beam_width: int = 4, seed: int = 0,
                       tokenizer=None, device=None, sync_cuda: bool = True):
    """``generate`` plus timing (synchronises before/after on CUDA)."""
    model.eval()
    start = time.perf_counter()
    if sync_cuda and device is not None and str(device).startswith("cuda"):
        torch.cuda.synchronize()
    ids, ended = generate(model, prompt_ids, method, max_new_tokens, temperature,
                          beam_width, seed, tokenizer, device)
    if sync_cuda and device is not None and str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return ids, ended, time.perf_counter() - start
