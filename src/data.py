"""Data loading, raw record parsing, deduplication and a shared split."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

import requests

ENDOFTEXT = "<|endoftext|>"
HEADER_RE = re.compile(r"^(Words|Features|Summary|Random sentence|Story):(.*)$")


class ParseReject(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def normalize_story(text: str) -> str:
    return " ".join(text.split())


def story_hash(text: str) -> str:
    return hashlib.sha1(normalize_story(text).encode("utf-8")).hexdigest()


def split_instruct_records(text: str) -> list[str]:
    """Split a raw Instruct text into records by ``<|endoftext|>`` lines."""
    records = []
    buf = []
    for line in text.splitlines():
        if line.strip() == ENDOFTEXT:
            if buf and "\n".join(buf).strip():
                records.append("\n".join(buf))
            buf = []
        else:
            buf.append(line)
    if buf and "\n".join(buf).strip():
        records.append("\n".join(buf))
    return records


def parse_instruct_record(raw: str):
    """Parse one raw Instruct record.

    Recognised fields start at the beginning of a line. ``Story:`` keeps all
    following lines until the next recognised header (e.g. ``Summary:``).
    Returns ``{"story": str, "words": list[str], "dialogue": bool, "fields": ...}``.
    Raises ``ParseReject`` with a short reason for records unusable in the task.
    """
    sections: dict[str, list[str]] = {}
    current = None
    for line in raw.splitlines():
        m = HEADER_RE.match(line)
        if m:
            name = m.group(1)
            current = name
            sections.setdefault(name, [m.group(2)])
        elif current is not None:
            sections[current].append(line)

    if "Story" not in sections:
        raise ParseReject("missing_story")
    story = "\n".join(sections["Story"]).strip()
    if not story:
        raise ParseReject("empty_story")

    if "Words" not in sections:
        raise ParseReject("missing_words")
    words_text = "\n".join(sections["Words"]).strip()
    parts = [p.strip() for p in words_text.split(",")]
    if len(parts) != 3 or any(not p for p in parts):
        raise ParseReject("not_three_words")
    if len({p.lower() for p in parts}) != 3:
        raise ParseReject("duplicate_words")

    features_text = "\n".join(sections.get("Features", [])).strip()
    features = [f.strip() for f in features_text.split(",") if f.strip()]
    dialogue = any(f.lower() == "dialogue" for f in features)

    return {
        "story": story,
        "words": parts,
        "dialogue": dialogue,
        "features": features,
        "fields": [k for k in sections],
    }


def iter_raw_records(source_cfg: dict, limit=None, timeout: int = 120):
    """Stream raw records from the Hugging Face text file(s) of a source."""
    count = 0
    for filename in source_cfg["files"]:
        url = f"https://huggingface.co/datasets/{source_cfg['repo']}/resolve/main/{filename}"
        with requests.get(url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            response.encoding = "utf-8"
            buf = []
            for line in response.iter_lines(decode_unicode=True):
                if line is None:
                    continue
                if line.strip() == ENDOFTEXT:
                    yield "\n".join(buf)
                    count += 1
                    buf = []
                    if limit is not None and count >= limit:
                        return
                else:
                    buf.append(line)
            if buf and "\n".join(buf).strip():
                yield "\n".join(buf)
                count += 1
                if limit is not None and count >= limit:
                    return


def read_corpus(source_name: str, source_cfg: dict, limit=None):
    """Read, parse and deduplicate (first occurrence) one raw corpus."""
    kept = []
    seen = set()
    stats = {
        "raw_read": 0,
        "parsed_ok": 0,
        "rejected": 0,
        "rejected_reasons": Counter(),
        "duplicates_removed": 0,
        "kept": 0,
    }
    first_valid = None
    first_rejected = None
    for num, raw in enumerate(iter_raw_records(source_cfg, limit=limit), start=1):
        stats["raw_read"] += 1
        try:
            if source_name == "tinystories":
                story = raw.strip()
                if not story:
                    raise ParseReject("empty_story")
                parsed = {"story": story, "words": [], "dialogue": False, "features": []}
            else:
                parsed = parse_instruct_record(raw)
        except ParseReject as exc:
            stats["rejected"] += 1
            stats["rejected_reasons"][exc.reason] += 1
            if first_rejected is None:
                first_rejected = {
                    "story_id": f"{source_name}:{num:06d}",
                    "source": source_name,
                    "reason": exc.reason,
                    "raw": raw,
                }
            continue
        stats["parsed_ok"] += 1
        story = parsed["story"]
        norm = normalize_story(story)
        if first_valid is None:
            first_valid = {
                "story_id": f"{source_name}:{num:06d}",
                "source": source_name,
                "raw": raw,
                "parsed": parsed,
            }
        if norm in seen:
            stats["duplicates_removed"] += 1
            continue
        seen.add(norm)
        record = {
            "story_id": f"{source_name}:{num:06d}",
            "story": story,
            "source": source_name,
            "words": list(parsed["words"]),
            "dialogue": bool(parsed["dialogue"]),
            "normalized": norm,
            "normalized_sha1": story_hash(story),
        }
        kept.append(record)
        stats["kept"] += 1
    stats["rejected_reasons"] = dict(stats["rejected_reasons"])
    return kept, stats, first_valid, first_rejected


def prepare_data(config, data_sources, artifacts_dir, seed: int, profile: str, verbose: bool = True):
    """Read both corpora, deduplicate per corpus, split unique stories once.

    Returns (splits, usable_records, audit, preview) where:
      - splits: dict split -> list of story_ids (across both corpora)
      - usable_records: dict source -> list of records with "split" set
      - audit: JSON-serialisable audit dictionary
    """
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    limit = config.get("source_record_limit")

    ts_kept, ts_stats, ts_valid, ts_rejected = read_corpus(
        "tinystories", data_sources["tinystories"], limit)
    ins_kept, ins_stats, ins_valid, ins_rejected = read_corpus(
        "instruct", data_sources["instruct"], limit)

    # Common ordered universe: first appearance, TinyStories then Instruct.
    universe = []
    seen = set()
    for rec in ts_kept + ins_kept:
        norm = rec["normalized"]
        if norm not in seen:
            seen.add(norm)
            universe.append(norm)

    rng = random.Random(seed)
    rng.shuffle(universe)
    ratios = config["split_ratios"]
    n = len(universe)
    b0 = int(n * ratios[0])
    b1 = int(n * (ratios[0] + ratios[1]))
    split_of_norm = {}
    for i, norm in enumerate(universe):
        if i < b0:
            split_name = "train"
        elif i < b1:
            split_name = "validation"
        else:
            split_name = "test"
        split_of_norm[norm] = split_name

    for rec in ts_kept + ins_kept:
        rec["split"] = split_of_norm[rec["normalized"]]

    # Verify no normalized story leaks across splits for either corpus.
    split_sets = {"train": set(), "validation": set(), "test": set()}
    for rec in ts_kept + ins_kept:
        split_sets[rec["split"]].add(rec["normalized"])
    assert not (split_sets["train"] & split_sets["validation"])
    assert not (split_sets["train"] & split_sets["test"])
    assert not (split_sets["validation"] & split_sets["test"])

    splits = {name: [] for name in ("train", "validation", "test")}
    for rec in ts_kept + ins_kept:
        splits[rec["split"]].append(rec["story_id"])

    def per_split(records):
        c = Counter(r["split"] for r in records)
        return {s: c.get(s, 0) for s in ("train", "validation", "test")}

    audit = {
        "profile": profile,
        "seed": seed,
        "split_ratios": list(ratios),
        "sources": {k: v for k, v in data_sources.items()},
        "source_stats": {
            "tinystories": ts_stats,
            "instruct": ins_stats,
        },
        "unique_stories_total": n,
        "unique_story_splits": {
            "train": b0,
            "validation": b1 - b0,
            "test": n - b1,
        },
        "rows_by_source_and_split": {
            "tinystories": per_split(ts_kept),
            "instruct": per_split(ins_kept),
        },
        "rows_before_sft_filters": {
            s: sum(1 for r in ins_kept if r["split"] == s)
            for s in ("train", "validation", "test")
        },
        "first_valid_examples": {
            "tinystories": ts_valid,
            "instruct": ins_valid,
        },
        "first_rejected_examples": {
            k: v for k, v in {
                "tinystories": ts_rejected,
                "instruct": ins_rejected,
            }.items() if v is not None
        },
    }

    usable_records = {"tinystories": ts_kept, "instruct": ins_kept}

    # Save records (full texts) and split index.
    with (artifacts_dir / "data_records.jsonl").open("w", encoding="utf-8") as f:
        for source in ("tinystories", "instruct"):
            for rec in usable_records[source]:
                out = {k: rec[k] for k in
                       ("story_id", "story", "source", "split", "words", "dialogue")}
                out["normalized_sha1"] = rec["normalized_sha1"]
                f.write(json.dumps(out, ensure_ascii=False) + "\n")

    split_doc = {
        "profile": profile,
        "seed": seed,
        "split_ratios": list(ratios),
        "sources": data_sources,
        "unique_story_splits": audit["unique_story_splits"],
        "split_story_ids": splits,
        "entries": [
            {
                "story_id": rec["story_id"],
                "source": rec["source"],
                "split": rec["split"],
                "normalized_sha1": rec["normalized_sha1"],
                "words": rec["words"],
                "dialogue": rec["dialogue"],
            }
            for source in ("tinystories", "instruct")
            for rec in usable_records[source]
        ],
    }
    (artifacts_dir / "data_splits.json").write_text(
        json.dumps(split_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (artifacts_dir / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print("Data audit:")
        for source in ("tinystories", "instruct"):
            st = audit["source_stats"][source]
            print(f"  {source}: raw={st['raw_read']} ok={st['parsed_ok']} "
                  f"rejected={st['rejected']} dup={st['duplicates_removed']} "
                  f"kept={st['kept']} splits={audit['rows_by_source_and_split'][source]}")
        print(f"  unique stories: {n}, split sizes: {audit['unique_story_splits']}")

    return splits, usable_records, audit, {
        "valid": audit["first_valid_examples"],
        "rejected": audit["first_rejected_examples"],
    }


def preview_first_records(data_sources, n=3, seed=20261119, random_n=3):
    """Print first n and random records of each train file for inspection."""
    for source_name, cfg in data_sources.items():
        print("=" * 30, source_name, cfg["repo"], cfg["files"])
        url = f"https://huggingface.co/datasets/{cfg['repo']}/resolve/main/{cfg['files'][0]}"
        records = []
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            response.encoding = "utf-8"
            buf = []
            for line in response.iter_lines(decode_unicode=True):
                if line is None:
                    continue
                if line.strip() == ENDOFTEXT:
                    rec = "\n".join(buf)
                    if rec.strip():
                        records.append(rec)
                    buf = []
                else:
                    buf.append(line)
                if len(records) >= 25:
                    break
        for i, raw in enumerate(records[:n], 1):
            print(f"--- {source_name} record {i} (raw head) ---")
            print(raw[:600])
            try:
                if source_name == "tinystories":
                    parsed = {"story": raw.strip()}
                else:
                    parsed = parse_instruct_record(raw)
                print("PARSED:", json.dumps(parsed, ensure_ascii=False)[:600])
            except ParseReject as exc:
                print("REJECTED:", exc.reason)
        rng = random.Random(seed)
        for i in rng.sample(range(len(records)), min(random_n, len(records))):
            raw = records[i]
            print(f"--- {source_name} random record index {i} ---")
            print(raw[:400])
            try:
                parsed = ({"story": raw.strip()} if source_name == "tinystories"
                          else parse_instruct_record(raw))
                print("PARSED:", json.dumps(parsed, ensure_ascii=False)[:400])
            except ParseReject as exc:
                print("REJECTED:", exc.reason)
