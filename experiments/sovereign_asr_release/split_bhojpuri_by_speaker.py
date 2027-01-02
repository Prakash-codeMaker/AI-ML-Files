#!/usr/bin/env python3
"""Create a provisional deterministic speaker-disjoint 80/10/10 split.

This is a local preflight split, not an official itdb PASS attestation. The
official BackHalf must still run after the locked Core tokenizer is available.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


SPLIT_NAMES = ("train", "dev", "test")


def stable_key(seed: int, speaker_id: str) -> str:
    return hashlib.sha256(f"{seed}:{speaker_id}".encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: row is not a JSON object")
            rows.append(row)
    return rows


def assign_speakers(
    rows: list[dict[str, Any]],
    ratios: dict[str, float],
    seed: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    if set(ratios) != set(SPLIT_NAMES):
        raise ValueError(f"ratios must contain exactly {SPLIT_NAMES}")
    if any(value <= 0 for value in ratios.values()) or abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("split ratios must be positive and sum to 1")

    groups: dict[str, list[dict[str, Any]]] = {}
    seen_ids: set[str] = set()
    for row in rows:
        sample_id = str(row.get("id") or "").strip()
        speaker = str(row.get("speaker_id") or "").strip()
        if not sample_id or sample_id in seen_ids:
            raise ValueError(f"missing or duplicate sample id: {sample_id!r}")
        if not speaker:
            raise ValueError(f"sample {sample_id} has no speaker_id")
        if row.get("lang") != "bho":
            raise ValueError(f"sample {sample_id} has unexpected language: {row.get('lang')!r}")
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError(f"sample {sample_id} has empty chunk-level text")
        if float(row.get("duration") or 0) <= 0:
            raise ValueError(f"sample {sample_id} has missing/invalid duration")
        seen_ids.add(sample_id)
        groups.setdefault(speaker, []).append(row)

    if len(groups) < len(SPLIT_NAMES):
        raise ValueError("at least three distinct speakers are required for three non-empty splits")

    ordered = sorted(groups, key=lambda speaker: (stable_key(seed, speaker), speaker))
    targets = {name: ratios[name] * len(rows) for name in SPLIT_NAMES}
    boundaries = (
        targets["train"],
        targets["train"] + targets["dev"],
    )
    counts = Counter({name: 0 for name in SPLIT_NAMES})
    assignment: dict[str, str] = {}
    buckets: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_NAMES}
    cumulative = 0

    for speaker in ordered:
        group_rows = groups[speaker]
        midpoint = cumulative + len(group_rows) / 2
        if midpoint < boundaries[0]:
            split = "train"
        elif midpoint < boundaries[1]:
            split = "dev"
        else:
            split = "test"
        assignment[speaker] = split
        buckets[split].extend(group_rows)
        counts[split] += len(group_rows)
        cumulative += len(group_rows)

    # Rare edge case: a very large speaker group can skip a boundary. Move one
    # whole group only; never split a speaker across partitions.
    for empty in ("dev", "test"):
        if buckets[empty]:
            continue
        candidates = [
            speaker for speaker, split in assignment.items()
            if split == "train" and len(buckets["train"]) - len(groups[speaker]) > 0
        ]
        if not candidates:
            raise ValueError(f"cannot populate {empty} without leaving train empty")
        selected = min(
            candidates,
            key=lambda speaker: (
                abs((counts[empty] + len(groups[speaker])) - targets[empty]),
                stable_key(seed, speaker),
            ),
        )
        assignment[selected] = empty
        buckets["train"] = [row for row in buckets["train"] if row["speaker_id"] != selected]
        buckets[empty].extend(groups[selected])
        counts["train"] -= len(groups[selected])
        counts[empty] += len(groups[selected])

    for split in SPLIT_NAMES:
        buckets[split].sort(key=lambda row: row["id"])

    return buckets, assignment


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20270102)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--dev-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    args = parser.parse_args()

    try:
        rows = read_jsonl(args.manifest)
        metadata = read_jsonl(args.metadata)
        if len(rows) != len(metadata):
            raise ValueError(f"manifest/metadata row mismatch: {len(rows)} != {len(metadata)}")
        for row, meta in zip(rows, metadata):
            if row.get("id") != meta.get("id") or row.get("speaker_id") != meta.get("speaker_id"):
                raise ValueError("manifest and metadata identity/speaker mismatch")
        ratios = {"train": args.train_ratio, "dev": args.dev_ratio, "test": args.test_ratio}
        buckets, assignment = assign_speakers(rows, ratios, args.seed)

        # Hard verification: speaker sets are pairwise disjoint and every input
        # sample appears in exactly one partition.
        speaker_sets = {
            split: {row["speaker_id"] for row in buckets[split]}
            for split in SPLIT_NAMES
        }
        for i, left in enumerate(SPLIT_NAMES):
            for right in SPLIT_NAMES[i + 1:]:
                overlap = speaker_sets[left] & speaker_sets[right]
                if overlap:
                    raise ValueError(f"speaker leakage between {left} and {right}: {sorted(overlap)[:5]}")
        output_ids = [row["id"] for split in SPLIT_NAMES for row in buckets[split]]
        input_ids = [row["id"] for row in rows]
        if len(output_ids) != len(set(output_ids)) or set(output_ids) != set(input_ids):
            raise ValueError("split manifests do not form a one-to-one partition of the input")

        out_dir = args.output_dir.expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "status": "PROVISIONAL_SPEAKER_DISJOINT_SPLIT",
            "official_itdb_attestation": "NOT_RUN_TOKENIZER_ACCESS_REQUIRED",
            "seed": args.seed,
            "ratios_requested": ratios,
            "total_rows": len(rows),
            "total_speakers": len(assignment),
            "splits": {},
        }
        for split in SPLIT_NAMES:
            path = out_dir / f"{split}.jsonl"
            with path.open("w", encoding="utf-8") as handle:
                for row in buckets[split]:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary["splits"][split] = {
                "rows": len(buckets[split]),
                "speakers": len(speaker_sets[split]),
                "audio_hours": round(sum(float(r["duration"]) for r in buckets[split]) / 3600, 4),
            }

        speaker_registry = {
            "seed": args.seed,
            "ratios": ratios,
            "speaker_to_split": dict(sorted(assignment.items())),
        }
        (out_dir / "speaker_split.json").write_text(
            json.dumps(speaker_registry, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (out_dir / "split_report.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        parser.exit(2, f"SPEAKER SPLIT FAILED: {type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
