"""Training loops for pretraining (TinyStories LM) and SFT.

Both loops use AdamW + gradient clipping, track target-token counts, report
token-weighted validation loss ("total CE / total targets", never a mean of
per-batch means), and save full checkpoints (model + optimizer + rng) so a
run can be resumed reproducibly.
"""

from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path
import random
import time

import torch

from .train import count_targets, lm_collate, masked_cross_entropy, make_lm_windows, sft_collate


def windows_for_records(records, tokenizer, context_length: int) -> list[tuple]:
    windows = []
    for rec in records:
        z = [tokenizer.bos_id] + list(tokenizer.encode(rec["story"])) + [tokenizer.eos_id]
        windows.extend(make_lm_windows(z, context_length, tokenizer))
    return windows


def sft_examples_for_records(records, tokenizer, context_length: int, limit=None):
    """Ordered list of SFT example dicts; ``None`` when a record exceeds the window."""
    from .train import build_sft_prefix, build_answer_ids, build_sft_example
    out = []
    skipped = 0
    for rec in records:
        prefix = build_sft_prefix(tokenizer, rec["words"], rec["dialogue"])
        answer = build_answer_ids(tokenizer, rec["story"])
        if len(prefix) + len(answer) > context_length + 1:
            skipped += 1
            continue
        out.append(build_sft_example(prefix, answer))
        if limit is not None and len(out) >= limit:
            break
    return out, skipped


class _BatchIterator:
    """Deterministic batch shuffling seeded from the loop seed."""

    def __init__(self, items, batch_size: int, seed: int, device):
        self.items = items
        self.batch_size = batch_size
        self.gen = torch.Generator().manual_seed(seed)
        self.device = device

    def batches(self):
        n = len(self.items)
        order = torch.randperm(n, generator=self.gen).tolist()
        for i in range(0, n, self.batch_size):
            idxs = order[i:i + self.batch_size]
            yield [self.items[j] for j in idxs]


@torch.no_grad()
def evaluate_lm(model, windows, tokenizer, batch_size: int, device, max_batches=None) -> dict:
    model.eval()
    total_loss_sum = 0.0
    total_targets = 0
    iterator = _BatchIterator(windows, batch_size, seed=0, device=device)
    batches = list(iterator.batches())
    if max_batches is not None:
        batches = batches[:max_batches]
    for batch in batches:
        collated = lm_collate(batch, tokenizer.pad_id)
        input_ids = collated["input_ids"].to(device)
        labels = collated["labels"].to(device)
        attention_mask = collated["attention_mask"].to(device)
        logits = model(input_ids, attention_mask=attention_mask)
        targets = count_targets(labels)
        if targets == 0:
            continue
        total_loss_sum += float(masked_cross_entropy(logits, labels)) * targets
        total_targets += targets
    if total_targets == 0:
        raise ValueError("Validation produced no target tokens")
    loss = total_loss_sum / total_targets
    return {"loss": loss, "perplexity": math.exp(loss), "targets": total_targets,
            "batches": len(batches)}


@torch.no_grad()
def evaluate_sft(model, examples, tokenizer, batch_size: int, device, max_batches=None) -> dict:
    model.eval()
    total_loss_sum = 0.0
    total_targets = 0
    iterator = _BatchIterator(examples, batch_size, seed=0, device=device)
    batches = list(iterator.batches())
    if max_batches is not None:
        batches = batches[:max_batches]
    for batch in batches:
        collated = sft_collate(batch, tokenizer.pad_id)
        input_ids = collated["input_ids"].to(device)
        labels = collated["labels"].to(device)
        attention_mask = collated["attention_mask"].to(device)
        logits = model(input_ids, attention_mask=attention_mask)
        targets = count_targets(labels)
        if targets == 0:
            continue
        total_loss_sum += float(masked_cross_entropy(logits, labels)) * targets
        total_targets += targets
    if total_targets == 0:
        raise ValueError("Validation produced no target tokens")
    loss = total_loss_sum / total_targets
    return {"loss": loss, "perplexity": math.exp(loss), "targets": total_targets,
            "batches": len(batches)}


def _save_checkpoint(path, model, optimizer, step, tokens, config, tokenizer, extra=None):
    payload = {
        "model_state": model.state_dict() if not isinstance(model, dict) else model,
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "target_tokens": tokens,
        "config": config,
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "tokenizer_sha1": _tokenizer_sha1(tokenizer),
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def _tokenizer_sha1(tokenizer):
    import hashlib
    payload = json.dumps(
        {"vocab_size": tokenizer.vocab_size,
         "special_ids": tokenizer.special_ids,
         "merges": tokenizer.merges,
         "split_rule": tokenizer.split_rule},
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def load_checkpoint(path, model, device, load_optimizer: bool = False, optimizer=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    if load_optimizer and optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt


def train_pretrain(
    model,
    train_windows,
    val_windows,
    *,
    config: dict,
    tokenizer,
    device,
    out_path: str | None = None,
    history_path: str | None = None,
    seed: int = 0,
):
    """Steps-budgeted pretraining with validation checkpoint selection.

    ``config`` must hold ``batch_size``, ``pretrain_steps`` (or
    ``pretrain_target_tokens``), ``pretrain_lr`` and ``context_length``.  When
    a target-token budget is given it takes precedence over the step count.
    Returns a summary dict; the best-by-validation weights are written to
    ``out_path``.
    """
    torch.manual_seed(seed)
    batch_size = int(config["batch_size"])
    lr = float(config["pretrain_lr"])
    target_budget = config.get("pretrain_target_tokens")
    max_steps = int(config.get("pretrain_steps") or 0)
    if target_budget is None and max_steps <= 0:
        raise ValueError("pretrain_steps or pretrain_target_tokens required")
    iterator = _BatchIterator(train_windows, batch_size, seed, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    pad_id = tokenizer.pad_id
    history = []
    step = 0
    tokens = 0
    positions = 0
    examples = 0
    start = time.perf_counter()
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_step = 0
    best_tokens = 0
    while True:
        if target_budget is not None and tokens >= target_budget:
            break
        if target_budget is None and step >= max_steps:
            break
        did_any = False
        for batch in iterator.batches():
            if target_budget is not None and tokens >= target_budget:
                break
            if target_budget is None and step >= max_steps:
                break
            did_any = True
            collated = lm_collate(batch, pad_id)
            input_ids = collated["input_ids"].to(device)
            labels = collated["labels"].to(device)
            attention_mask = collated["attention_mask"].to(device)
            positions += int(input_ids.numel())
            examples += int(input_ids.size(0))
            model.train()
            logits = model(input_ids, attention_mask=attention_mask)
            loss = masked_cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            n = count_targets(labels)
            tokens += n
            if history_path and (step % 5 == 0 or step == 1):
                val = evaluate_lm(model, val_windows, tokenizer, batch_size, device) if val_windows else None
                row = {"phase": "pretrain", "step": step, "target_tokens": tokens,
                       "loss": float(loss.detach()), "lr": lr,
                       "positions": positions, "examples": examples,
                       "seconds": time.perf_counter() - start}
                if val is not None:
                    row["val_loss"] = val["loss"]
                history.append(row)
                if val is not None and val["loss"] < best_val:
                    best_val = val["loss"]
                    best_state = copy.deepcopy(model.state_dict())
                    best_step, best_tokens = step, tokens
        if not did_any:
            break
    val_after = evaluate_lm(model, val_windows, tokenizer, batch_size, device) if val_windows else None
    if val_after is not None and val_after["loss"] < best_val:
        best_val = val_after["loss"]
        best_state = copy.deepcopy(model.state_dict())
        best_step, best_tokens = step, tokens
    elif best_step == 0:
        best_step, best_tokens = step, tokens
    model.load_state_dict(best_state)
    if out_path:
        _save_checkpoint(out_path, best_state, optimizer, best_step, best_tokens,
                         dict(config), tokenizer,
                         extra={"best_val_loss": best_val})
        resume_path = str(Path(out_path).with_name(Path(out_path).stem + "_resume.pt"))
        _save_checkpoint(resume_path, model.state_dict(), optimizer, step, tokens,
                         dict(config), tokenizer,
                         extra={"best_val_loss": best_val})
    if history_path:
        path = history_path
        write_header = True
        try:
            with open(path, "r", encoding="utf-8"):
                write_header = False
        except FileNotFoundError:
            pass
        fieldnames = ["phase", "step", "target_tokens", "loss", "val_loss", "lr", "positions", "examples", "seconds"]
        with open(path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            for row in history:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
    return {
        "steps": step,
        "target_tokens": tokens,
        "positions_processed": positions,
        "examples_processed": examples,
        "val_loss": val_after["loss"] if val_after else None,
        "best_val_loss": best_val,
        "perplexity": val_after["perplexity"] if val_after else None,
        "seconds": time.perf_counter() - start,
        "history": history,
    }


def train_sft(
    model,
    train_examples,
    val_examples,
    *,
    config: dict,
    tokenizer,
    device,
    out_path: str | None = None,
    history_path: str | None = None,
    seed: int = 0,
    init_from=None,
):
    """Answer-only SFT with a fresh optimizer at the SFT learning rate."""
    if init_from is not None:
        load_checkpoint(init_from, model, device)
    torch.manual_seed(seed)
    batch_size = int(config["batch_size"])
    lr = float(config["sft_lr"])
    target_budget = config.get("sft_target_tokens")
    max_steps = int(config.get("sft_steps") or 0)
    if target_budget is None and max_steps <= 0:
        raise ValueError("sft_steps or sft_target_tokens required")
    iterator = _BatchIterator(train_examples, batch_size, seed, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    pad_id = tokenizer.pad_id
    history = []
    step = 0
    tokens = 0
    positions = 0
    examples = 0
    start = time.perf_counter()
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_step = 0
    best_tokens = 0
    while True:
        if target_budget is not None and tokens >= target_budget:
            break
        if target_budget is None and step >= max_steps:
            break
        did_any = False
        for batch in iterator.batches():
            if target_budget is not None and tokens >= target_budget:
                break
            if target_budget is None and step >= max_steps:
                break
            did_any = True
            collated = sft_collate(batch, pad_id)
            input_ids = collated["input_ids"].to(device)
            labels = collated["labels"].to(device)
            attention_mask = collated["attention_mask"].to(device)
            positions += int(input_ids.numel())
            examples += int(input_ids.size(0))
            model.train()
            logits = model(input_ids, attention_mask=attention_mask)
            loss = masked_cross_entropy(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            n = count_targets(labels)
            tokens += n
            if history_path and (step % 5 == 0 or step == 1):
                val = evaluate_sft(model, val_examples, tokenizer, batch_size, device) if val_examples else None
                row = {"phase": "sft", "step": step, "target_tokens": tokens,
                       "loss": float(loss.detach()), "lr": lr,
                       "positions": positions, "examples": examples,
                       "seconds": time.perf_counter() - start}
                if val is not None:
                    row["val_loss"] = val["loss"]
                history.append(row)
                if val is not None and val["loss"] < best_val:
                    best_val = val["loss"]
                    best_state = copy.deepcopy(model.state_dict())
                    best_step, best_tokens = step, tokens
        if not did_any:
            break
    val_after = evaluate_sft(model, val_examples, tokenizer, batch_size, device) if val_examples else None
    if val_after is not None and val_after["loss"] < best_val:
        best_val = val_after["loss"]
        best_state = copy.deepcopy(model.state_dict())
        best_step, best_tokens = step, tokens
    elif best_step == 0:
        best_step, best_tokens = step, tokens
    model.load_state_dict(best_state)
    if out_path:
        _save_checkpoint(out_path, best_state, optimizer, best_step, best_tokens,
                         dict(config), tokenizer,
                         extra={"best_val_loss": best_val})
        resume_path = str(Path(out_path).with_name(Path(out_path).stem + "_resume.pt"))
        _save_checkpoint(resume_path, model.state_dict(), optimizer, step, tokens,
                         dict(config), tokenizer,
                         extra={"best_val_loss": best_val})
    if history_path:
        path = history_path
        write_header = True
        try:
            with open(path, "r", encoding="utf-8"):
                write_header = False
        except FileNotFoundError:
            pass
        fieldnames = ["phase", "step", "target_tokens", "loss", "val_loss", "lr", "positions", "examples", "seconds"]
        with open(path, "a", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            for row in history:
                writer.writerow({k: row.get(k, "") for k in fieldnames})
    return {
        "steps": step,
        "target_tokens": tokens,
        "positions_processed": positions,
        "examples_processed": examples,
        "val_loss": val_after["loss"] if val_after else None,
        "best_val_loss": best_val,
        "perplexity": val_after["perplexity"] if val_after else None,
        "seconds": time.perf_counter() - start,
        "history": history,
    }
