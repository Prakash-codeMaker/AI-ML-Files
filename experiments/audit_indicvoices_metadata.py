#!/usr/bin/env python3
"""Metadata-only IndicVoices split/speaker audit; never reads audio or stores text."""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

DATASET_ID = "ai4bharat/IndicVoices"
LANGUAGES = ("assamese", "bengali", "hindi", "odia")
SPLITS = ("train", "valid")
METADATA_COLUMNS = ("text", "duration", "speaker_id", "scenario", "task_name")
LICENSE = "CC-BY-4.0"
FULL_COMMIT = re.compile(r"^[0-9a-f]{40,64}$", re.IGNORECASE)


def speaker_hmac(language: str, speaker_id: str, secret: str) -> str:
    """Return a stable per-language HMAC; never expose the source speaker ID."""
    if not language.strip() or not speaker_id.strip():
        raise ValueError("language and speaker_id must be non-empty")
    if len(secret.encode("utf-8")) < 32:
        raise ValueError("speaker HMAC secret must contain at least 32 UTF-8 bytes")
    payload = f"{DATASET_ID}|{language.strip().lower()}|{speaker_id.strip()}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def _category(value: Any) -> str:
    value = str(value or "").strip()
    return value[:120] if value else "<missing>"


def summarize_metadata_rows(
    rows: Iterable[dict[str, Any]],
    *,
    language: str,
    split: str,
    secret: str,
    max_rows: int = 0,
) -> tuple[dict[str, Any], set[str]]:
    if split not in SPLITS:
        raise ValueError(f"IndicVoices split must be one of {SPLITS}")
    speaker_ids: set[str] = set()
    scenario_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()
    duration_buckets: Counter[str] = Counter()
    row_count = 0
    transcript_nonempty = 0
    missing_speaker = 0
    duration_sum = 0.0
    duration_min: float | None = None
    duration_max: float | None = None

    for row in rows:
        if max_rows and row_count >= max_rows:
            break
        row_count += 1
        if str(row.get("text") or "").strip():
            transcript_nonempty += 1
        speaker_id = str(row.get("speaker_id") or "").strip()
        if speaker_id:
            speaker_ids.add(speaker_hmac(language, speaker_id, secret))
        else:
            missing_speaker += 1
        try:
            duration = float(row.get("duration") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        if duration < 0:
            duration = 0.0
        duration_sum += duration
        duration_min = duration if duration_min is None else min(duration_min, duration)
        duration_max = duration if duration_max is None else max(duration_max, duration)
        if duration < 5:
            duration_buckets["lt_5s"] += 1
        elif duration < 10:
            duration_buckets["5_to_10s"] += 1
        elif duration < 20:
            duration_buckets["10_to_20s"] += 1
        elif duration < 30:
            duration_buckets["20_to_30s"] += 1
        else:
            duration_buckets["ge_30s"] += 1
        scenario_counts[_category(row.get("scenario"))] += 1
        task_counts[_category(row.get("task_name"))] += 1

    stats = {
        "rows_scanned": row_count,
        "transcript_nonempty_rows": transcript_nonempty,
        "missing_speaker_rows": missing_speaker,
        "unique_speaker_hmacs": len(speaker_ids),
        "duration_seconds_sum": round(duration_sum, 3),
        "duration_seconds_min": round(duration_min, 3) if duration_min is not None else None,
        "duration_seconds_max": round(duration_max, 3) if duration_max is not None else None,
        "duration_buckets": dict(sorted(duration_buckets.items())),
        "scenario_counts": dict(scenario_counts.most_common(30)),
        "task_name_counts": dict(task_counts.most_common(30)),
        "sampled_not_full_scan": bool(max_rows),
    }
    return stats, speaker_ids


def _load_split(language: str, split: str, revision: str, token: str):
    from datasets import load_dataset

    dataset = load_dataset(
        DATASET_ID,
        language,
        split=split,
        revision=revision,
        streaming=True,
        token=token,
    )
    # Column projection is deliberate: audio_filepath is not selected or decoded.
    return dataset.select_columns(list(METADATA_COLUMNS))


def build_audit(
    *,
    revision: str,
    token: str,
    speaker_secret: str,
    max_rows: int = 0,
) -> dict[str, Any]:
    if not FULL_COMMIT.fullmatch(revision):
        raise ValueError("--revision must be a full immutable 40-64 character commit hash")
    if not token.strip():
        raise ValueError("HF_TOKEN is required because IndicVoices is gated")
    if len(speaker_secret.encode("utf-8")) < 32:
        raise ValueError("speaker HMAC secret must contain at least 32 UTF-8 bytes")

    result: dict[str, Any] = {
        "status": "metadata_audit_complete",
        "dataset_id": DATASET_ID,
        "dataset_revision": revision,
        "license": LICENSE,
        "languages": {},
        "access": {
            "gated_token_used_from_environment": True,
            "audio_column_selected": False,
            "audio_decoded": False,
            "audio_downloaded_by_script": False,
            "transcript_values_written": False,
            "raw_speaker_ids_written": False,
            "speaker_ids_hmac_only": True,
            "publisher_test_accessed": False,
        },
        "scan": {
            "mode": "sampled_prefix" if max_rows else "full_metadata_stream",
            "max_rows_per_language_split": max_rows or None,
        },
    }

    for language in LANGUAGES:
        split_results: dict[str, dict[str, Any]] = {}
        speaker_sets: dict[str, set[str]] = {}
        for split in SPLITS:
            stream = _load_split(language, split, revision, token)
            stats, speakers = summarize_metadata_rows(
                stream,
                language=language,
                split=split,
                secret=speaker_secret,
                max_rows=max_rows,
            )
            split_results[split] = stats
            speaker_sets[split] = speakers
        overlap = speaker_sets["train"] & speaker_sets["valid"]
        split_results["speaker_overlap_audit"] = {
            "overlap_hmac_count": len(overlap),
            "train_unique_speaker_hmacs": len(speaker_sets["train"]),
            "valid_unique_speaker_hmacs": len(speaker_sets["valid"]),
            "complete_scan": not max_rows,
            "speaker_disjoint_claim_supported": not max_rows and len(overlap) == 0,
        }
        result["languages"][language] = split_results
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Full immutable IndicVoices dataset commit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-env", default="HF_TOKEN")
    parser.add_argument("--speaker-hmac-env", default="SOVEREIGN_SPEAKER_HMAC_KEY")
    parser.add_argument("--max-rows-per-language-split", type=int, default=0,
                        help="Optional smoke-scan cap; zero means full metadata scan")
    args = parser.parse_args()
    if args.max_rows_per_language_split < 0:
        raise SystemExit("--max-rows-per-language-split cannot be negative")
    token = os.environ.get(args.token_env, "")
    secret = os.environ.get(args.speaker_hmac_env, "")
    try:
        result = build_audit(
            revision=args.revision,
            token=token,
            speaker_secret=secret,
            max_rows=args.max_rows_per_language_split,
        )
    except Exception as exc:
        raise SystemExit(f"indicvoices-metadata-audit: {exc}") from exc
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing audit: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
