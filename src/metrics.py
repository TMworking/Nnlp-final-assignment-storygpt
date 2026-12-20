"""Answer metrics (whole-word presence, EOS accounting, trigram repetition)."""

from __future__ import annotations

import re


def word_recall(text: str, words: list[str]) -> float:
    """Fraction of distinct required words found as whole words in ``text``.

    Whole word means bounded by non-``[a-z]`` characters (case-insensitive), so
    ``ball`` is not found inside ``balloon`` and ``jump`` differs from
    ``jumped``.  Each required word counts at most once.
    """
    distinct = list(dict.fromkeys(w.lower() for w in words))
    if not distinct:
        return 0.0
    text_words = set(re.findall(r"[a-z]+", text.lower()))
    hits = sum(1 for w in distinct if w in text_words)
    return hits / len(distinct)


def whole_word_present(text: str, word: str) -> bool:
    return word.lower() in set(re.findall(r"[a-z]+", text.lower()))


def all_three(text: str, words: list[str]) -> bool:
    return word_recall(text, words) == 1.0


def trigram_repetition(text: str) -> float:
    """``1 - unique/ total`` word trigrams; 0 when fewer than 3 words.

    Words are lowercase ``[a-z]+`` tokens.
    """
    words = re.findall(r"[a-z]+", text.lower())
    if len(words) < 3:
        return 0.0
    trigrams = [tuple(words[i:i + 3]) for i in range(len(words) - 2)]
    if not trigrams:
        return 0.0
    return 1.0 - len(set(trigrams)) / len(trigrams)
