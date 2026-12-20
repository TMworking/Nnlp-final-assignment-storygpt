"""Byte-level BPE tokenizer implemented from scratch for the StoryGPT lab.

Optimised (word-frequency / incremental pair counts) implementation. The
pre-tokenisation rule keeps whitespace runs as separate pieces so the original
text is always recoverable byte-for-byte. Merges are learned only inside pieces
and never across story boundaries.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import heapq
import json
from pathlib import Path
import re

SPECIAL_NAMES = ("<pad>", "<bos>", "<eos>", "<user>", "<assistant>")
PIECE_RE = re.compile(r"\s+|\S+")
SPLIT_RULE = "regex \\s+|\\S+ : whitespace runs and non-whitespace runs; spaces kept"


class ByteBPETokenizer:
    """Byte-level BPE with 256 base byte tokens and five special tokens.

    IDs 0..255 are raw bytes. Learned merge tokens start at 256 in training
    order. Special tokens are placed immediately after the last ordinary token
    and are never produced by ``encode``.
    """

    def __init__(self):
        self.id_to_bytes: list[bytes] = [bytes([i]) for i in range(256)]
        self.merges: list[tuple[int, int, int]] = []
        self.special_ids: dict[str, int] = {}
        self.vocab_size: int = 0
        self.split_rule: str = SPLIT_RULE
        self._rank_map: dict[tuple[int, int], tuple[int, int]] = {}
        self._encode_cache: dict[bytes, tuple[int, ...]] = {}

    # ------------------------------------------------------------------ ids
    @property
    def pad_id(self) -> int:
        return self.special_ids["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.special_ids["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.special_ids["<eos>"]

    @property
    def user_id(self) -> int:
        return self.special_ids["<user>"]

    @property
    def assistant_id(self) -> int:
        return self.special_ids["<assistant>"]

    @property
    def ordinary_vocab_size(self) -> int:
        return 256 + len(self.merges)

    def _rebuild_rank_map(self):
        self._rank_map = {
            (a, b): (rank, new_id)
            for rank, (a, b, new_id) in enumerate(self.merges)
        }
        self._encode_cache = {}

    # --------------------------------------------------------------- training
    def train(self, texts, vocab_size: int = 4096):
        if vocab_size < 256 + len(SPECIAL_NAMES):
            raise ValueError("vocab_size must be at least 261")
        self.merges = []
        self.id_to_bytes = [bytes([i]) for i in range(256)]

        piece_counts: Counter = Counter()
        for text in texts:
            for piece in PIECE_RE.findall(str(text)):
                piece_counts[tuple(piece.encode("utf-8"))] += 1

        words: list[tuple[int, ...]] = []
        freqs: list[int] = []
        for piece, count in piece_counts.items():
            words.append(piece)
            freqs.append(count)

        pair_counts: dict[tuple[int, int], int] = defaultdict(int)
        pair_index: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wid, word in enumerate(words):
            f = freqs[wid]
            if len(word) < 2:
                continue
            local = Counter(zip(word, word[1:]))
            for pair, occurrences in local.items():
                pair_counts[pair] += f * occurrences
                pair_index[pair].add(wid)

        heap = [(-cnt, a, b) for (a, b), cnt in pair_counts.items()]
        heapq.heapify(heap)

        max_merges = vocab_size - 256 - len(SPECIAL_NAMES)
        next_id = 256
        while len(self.merges) < max_merges:
            best_pair = None
            while heap:
                neg_cnt, a, b = heapq.heappop(heap)
                cur = pair_counts.get((a, b))
                if cur is not None and cur == -neg_cnt:
                    best_pair = (a, b)
                    break
            if best_pair is None:
                break
            a, b = best_pair
            new_id = next_id
            next_id += 1
            self.merges.append((a, b, new_id))
            self.id_to_bytes.append(self.id_to_bytes[a] + self.id_to_bytes[b])

            affected = list(pair_index.get(best_pair, ()))
            for wid in affected:
                word = words[wid]
                f = freqs[wid]
                old_pairs = Counter(zip(word, word[1:]))
                for pair, occurrences in old_pairs.items():
                    remaining = pair_counts.get(pair, 0) - f * occurrences
                    if remaining > 0:
                        pair_counts[pair] = remaining
                        pair_index[pair].discard(wid)
                    else:
                        pair_counts.pop(pair, None)
                        pair_index[pair].discard(wid)

                merged = []
                i = 0
                n = len(word)
                while i < n:
                    if i + 1 < n and word[i] == a and word[i + 1] == b:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(word[i])
                        i += 1
                new_word = tuple(merged)
                words[wid] = new_word

                if len(new_word) >= 2:
                    new_pairs = Counter(zip(new_word, new_word[1:]))
                    for pair, occurrences in new_pairs.items():
                        total = pair_counts.get(pair, 0) + f * occurrences
                        pair_counts[pair] = total
                        pair_index[pair].add(wid)
                        heapq.heappush(heap, (-total, pair[0], pair[1]))

            pair_index.pop(best_pair, None)
            pair_counts.pop(best_pair, None)

        self.vocab_size = 256 + len(self.merges) + len(SPECIAL_NAMES)
        self.special_ids = {
            name: 256 + len(self.merges) + i for i, name in enumerate(SPECIAL_NAMES)
        }
        self.split_rule = SPLIT_RULE
        self._rebuild_rank_map()
        return self

    # -------------------------------------------------------------- encoding
    def _encode_piece(self, data: bytes) -> tuple[int, ...]:
        cached = self._encode_cache.get(data)
        if cached is not None:
            return cached
        seq = list(data)
        ranks = self._rank_map
        while len(seq) >= 2:
            best_rank = None
            best_pair = None
            best_new_id = None
            for i in range(len(seq) - 1):
                info = ranks.get((seq[i], seq[i + 1]))
                if info is not None and (best_rank is None or info[0] < best_rank):
                    best_rank = info[0]
                    best_pair = (seq[i], seq[i + 1])
                    best_new_id = info[1]
            if best_pair is None:
                break
            a, b = best_pair
            out = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    out.append(best_new_id)
                    i += 2
                else:
                    out.append(seq[i])
                    i += 1
            seq = out
        result = tuple(seq)
        if len(self._encode_cache) > 400_000:
            self._encode_cache.clear()
        self._encode_cache[data] = result
        return result

    def encode(self, text: str) -> list[int]:
        """Ordinary text -> list[int]; never emits special tokens."""
        out: list[int] = []
        for piece in PIECE_RE.findall(str(text)):
            out.extend(self._encode_piece(piece.encode("utf-8")))
        return out

    def decode(self, ids) -> str:
        """Decode IDs back to text.

        All bytes are concatenated first and decoded as one UTF-8 sequence.
        Invalid UTF-8 (possible for arbitrary generated IDs) is replaced by
        U+FFFD instead of raising. Special token IDs contribute no bytes.
        """
        special = set(self.special_ids.values())
        chunks = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id in special:
                continue
            if token_id < 0 or token_id >= len(self.id_to_bytes):
                raise ValueError(f"Unknown token id: {token_id}")
            chunks.append(self.id_to_bytes[token_id])
        return b"".join(chunks).decode("utf-8", errors="replace")

    def decode_strict(self, ids) -> str:
        special = set(self.special_ids.values())
        chunks = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id in special:
                continue
            if token_id < 0 or token_id >= len(self.id_to_bytes):
                raise ValueError(f"Unknown token id: {token_id}")
            chunks.append(self.id_to_bytes[token_id])
        return b"".join(chunks).decode("utf-8", errors="strict")

    def token_bytes(self, token_id: int) -> bytes:
        return self.id_to_bytes[int(token_id)]

    def token_text(self, token_id: int) -> str:
        token_id = int(token_id)
        if token_id in set(self.special_ids.values()):
            for name, tid in self.special_ids.items():
                if tid == token_id:
                    return name
        return self.id_to_bytes[token_id].decode("utf-8", errors="replace")

    # ------------------------------------------------------------ persistence
    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "format": "byte_bpe_v1",
            "split_rule": self.split_rule,
            "vocab_size": self.vocab_size,
            "ordinary_vocab_size": self.ordinary_vocab_size,
            "special_ids": self.special_ids,
            "merges": [
                {"rank": rank, "pair": [a, b], "new_id": c}
                for rank, (a, b, c) in enumerate(self.merges)
            ],
            "id_to_bytes": [list(b) for b in self.id_to_bytes],
        }
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls()
        obj.split_rule = data.get("split_rule", obj.split_rule)
        obj.vocab_size = int(data["vocab_size"])
        obj.special_ids = {k: int(v) for k, v in data["special_ids"].items()}
        obj.merges = [
            (int(m["pair"][0]), int(m["pair"][1]), int(m["new_id"]))
            for m in sorted(data["merges"], key=lambda m: m["rank"])
        ]
        obj.id_to_bytes = [bytes(b) for b in data["id_to_bytes"]]
        obj._rebuild_rank_map()
        return obj
