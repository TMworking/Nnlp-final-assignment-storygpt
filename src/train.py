"""Dataset helpers, LM / SFT batching and masked cross-entropy.

Layout rules follow the lab: ``z`` = full token sequence, ``x = z[:-1]``,
``y = z[1:]``.  For SFT the first answer token is the prediction at position
``p - 1`` of the prefix (logits at ASSISTANT predict the first story token).
Padding uses ``-100`` in labels so the loss is averaged over real target
tokens only (never over padding, never per-story averaged inside the batch).
"""

from __future__ import annotations

import math
import re

import torch
import torch.nn.functional as F


def masked_cross_entropy(logits, labels, ignore_index: int = -100) -> torch.Tensor:
    """Mean CE over non-ignored targets; raises ValueError if there are none.

    Equivalent to ``F.cross_entropy(logits.view(-1, V), labels.view(-1),
    ignore_index=ignore_index)`` but an empty target set raises explicitly
    instead of returning NaN.
    """
    if logits.dim() != 3 or labels.shape != logits.shape[:2]:
        raise ValueError(
            f"logits {tuple(logits.shape)} and labels {tuple(labels.shape)} must match on [B,T]"
        )
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_labels = labels.reshape(-1)
    if not bool((flat_labels != ignore_index).any()):
        raise ValueError("Batch contains no target tokens (all labels are -100).")
    return F.cross_entropy(flat_logits, flat_labels, ignore_index=ignore_index)


class LMDataset:
    """TinyStories-style sequences: ``[BOS] + ids + [EOS]`` tokenised once."""

    def __init__(self, records, tokenizer, context_length: int):
        self.tokenizer = tokenizer
        self.context_length = context_length
        self.sequences: list[tuple[int, ...]] = []
        self.story_ids: list[str] = []
        for rec in records:
            ids = (
                [tokenizer.bos_id]
                + list(tokenizer.encode(rec["story"]))
                + [tokenizer.eos_id]
            )
            self.sequences.append(tuple(ids))
            self.story_ids.append(rec["story_id"])


def make_lm_windows(sequence, context_length: int, tokenizer):
    """Yield ``(input_ids, labels, attention_mask)`` windows of a sequence.

    Each window holds at most ``context_length`` input positions and its
    targets span one contiguous slice of a single story (no EOS injected in
    the middle: EOS only appears as the final element of the last window).
    """
    z = list(sequence)
    inputs = z[:-1]
    targets = z[1:]
    out = []
    step = context_length
    for start in range(0, len(inputs), step):
        x = inputs[start:start + step]
        y = targets[start:start + step]
        out.append((tuple(x), tuple(y), tuple([True] * len(x))))
    return out


def lm_collate(windows, pad_id: int) -> dict:
    """Pad a list of windows on the right; labels PAD -> -100."""
    batch = list(windows)
    if not batch:
        raise ValueError("Empty batch")
    max_len = max(len(w[0]) for w in batch)
    B = len(batch)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    labels = torch.full((B, max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.bool)
    for i, (x, y, mask) in enumerate(batch):
        input_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        labels[i, :len(y)] = torch.tensor(y, dtype=torch.long)
        attention_mask[i, :len(mask)] = torch.tensor(mask, dtype=torch.bool)
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


# --------------------------------------------------------------------------
# SFT
# --------------------------------------------------------------------------

def build_prompt(words: list[str], dialogue: bool = False) -> str:
    prompt = "Write a short story using these words: " + ", ".join(words) + "."
    if dialogue:
        prompt += " Include dialogue."
    return prompt


def build_sft_prefix(tokenizer, words: list[str], dialogue: bool = False) -> list[int]:
    return (
        [tokenizer.bos_id, tokenizer.user_id]
        + list(tokenizer.encode(build_prompt(words, dialogue)))
        + [tokenizer.assistant_id]
    )


def build_answer_ids(tokenizer, story: str) -> list[int]:
    return list(tokenizer.encode(story)) + [tokenizer.eos_id]


def build_sft_example(prefix_ids, answer_ids) -> dict:
    """Shift a prefix/answer pair: input z[:-1], labels with -100 on prefix.

    ``answer_ids`` must already include EOS.  Empty answers are rejected.
    The labels keep ``len(answer_ids)`` real targets, the first one at index
    ``len(prefix_ids) - 1`` (the ASSISTANT position).
    """
    prefix_ids = list(prefix_ids)
    answer_ids = list(answer_ids)
    if not prefix_ids:
        raise ValueError("Empty SFT prefix")
    if not answer_ids:
        raise ValueError("Empty SFT answer (story must contain at least EOS)")
    z = prefix_ids + answer_ids
    input_ids = z[:-1]
    labels = [-100] * (len(prefix_ids) - 1) + answer_ids
    attention_mask = [True] * (len(z) - 1)
    assert len(labels) == len(input_ids)
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def make_sft_example(tokenizer, words: list[str], story: str, dialogue: bool = False) -> dict:
    return build_sft_example(
        build_sft_prefix(tokenizer, words, dialogue),
        build_answer_ids(tokenizer, story),
    )


def find_whole_words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def words_present(text: str, words: list[str]) -> bool:
    return set(w.lower() for w in words) <= find_whole_words(text)


def filter_sft_records(records, tokenizer, context_length: int):
    """Split instruct records into kept / rejected with reason counters.

    Order matters for the audit: first the three-words check, then the length
    check (``len(z) <= context_length + 1``).
    """
    kept = []
    counts = {"total": 0, "after_words": 0, "after_length": 0}
    reject_reasons: dict[str, int] = {}
    for rec in records:
        counts["total"] += 1
        if not words_present(rec["story"], rec["words"]):
            reject_reasons["missing_required_word_forms"] = reject_reasons.get("missing_required_word_forms", 0) + 1
            continue
        counts["after_words"] += 1
        prefix = build_sft_prefix(tokenizer, rec["words"], rec["dialogue"])
        answer = build_answer_ids(tokenizer, rec["story"])
        if len(prefix) + len(answer) > context_length + 1:
            reject_reasons["too_long"] = reject_reasons.get("too_long", 0) + 1
            continue
        counts["after_length"] += 1
        kept.append(rec)
    return kept, counts, reject_reasons


def sft_collate(examples, pad_id: int) -> dict:
    items = [(list(ex["input_ids"]), list(ex["labels"]), list(ex["attention_mask"])) for ex in examples]
    if not items:
        raise ValueError("Empty SFT batch")
    max_len = max(len(x) for x, _, _ in items)
    B = len(items)
    input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    labels = torch.full((B, max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.bool)
    for i, (x, y, mask) in enumerate(items):
        input_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        labels[i, :len(y)] = torch.tensor(y, dtype=torch.long)
        attention_mask[i, :len(mask)] = torch.tensor(mask, dtype=torch.bool)
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


def count_targets(labels: torch.Tensor) -> int:
    return int((labels != -100).sum())
