#!/usr/bin/env python3
"""Build a deterministic, speaker-balanced IndicVoices TRAIN row plan.

This is a metadata-only planning pass. It does not select or decode audio,
write transcript values, or materialize audio. The row indexes are meaningful
only for the exact pinned dataset revision and recorded datasets-library version.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import hmac
import importlib.metadata
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

from audit_indicvoices_metadata import (
    DATASET_ID,
    FULL_COMMIT,
    LANGUAGES,
    _load_split,
    speaker_hmac,
)

PINNED_REVISION = "c96f9088f138cf89d419da7e8e643e1f05c00a87"


def _rank(secret: str, namespace: str, value: str) -> int:
    message = f"{namespace}|{value}".encode("utf-8")
    return int.from_bytes(
        hmac.new(secret.encode("utf-8"), message, hashlib.sha256).digest(),
        "big",
    )


def _category(value: Any) -> str:
    value = str(value or "").strip()
    return value[:120] if value else "<missing>"


def plan_language_rows(
    rows: Iterable[dict[str, Any]],
    *,
    language: str,
    secret: str,
    speakers_per_language: int = 64,
    clips_per_speaker: int = 8,
    min_duration: float = 1.0,
    max_duration: float = 30.5,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select bounded row indexes using keyed deterministic priorities.

    Every eligible row is considered. At most clips_per_speaker candidates are
    retained per speaker, and speakers are selected by a separate HMAC rank.
    Neither transcript strings nor source speaker IDs leave this function.
    """
    if language not in LANGUAGES:
        raise ValueError(f"unsupported language config: {language}")
    if len(secret.encode("utf-8")) < 32:
        raise ValueError("speaker HMAC secret must contain at least 32 UTF-8 bytes")
    if speakers_per_language < 1 or clips_per_speaker < 1:
        raise ValueError("speaker and clip caps must both be positive")
    if not (math.isfinite(min_duration) and math.isfinite(max_duration)):
        raise ValueError("duration bounds must be finite")
    if min_duration <= 0 or max_duration < min_duration:
        raise ValueError("invalid duration bounds")

    # Per-speaker max-heaps retain the clips with the smallest private HMAC
    # priorities without keeping every row in memory.
    speaker_heaps: dict[str, list[tuple[int, int, float, str, str]]] = {}
    speaker_ranks: dict[str, int] = {}
    stats = {
        "rows_scanned": 0,
        "empty_transcript_rows": 0,
        "missing_speaker_rows": 0,
        "invalid_duration_rows": 0,
        "out_of_range_duration_rows": 0,
        "eligible_rows": 0,
    }

    for row_index, row in enumerate(rows):
        stats["rows_scanned"] += 1

        # Inspect only the boolean/non-empty property. Never copy transcript text.
        if not str(row.get("text") or "").strip():
            stats["empty_transcript_rows"] += 1
            continue

        speaker_id = str(row.get("speaker_id") or "").strip()
        if not speaker_id:
            stats["missing_speaker_rows"] += 1
            continue

        try:
            duration = float(row.get("duration"))
        except (TypeError, ValueError):
            stats["invalid_duration_rows"] += 1
            continue
        if not math.isfinite(duration) or duration <= 0:
            stats["invalid_duration_rows"] += 1
            continue
        if duration < min_duration or duration > max_duration:
            stats["out_of_range_duration_rows"] += 1
            continue

        stats["eligible_rows"] += 1
        speaker_digest = speaker_hmac(language, speaker_id, secret)
        if speaker_digest not in speaker_heaps:
            speaker_heaps[speaker_digest] = []
            speaker_ranks[speaker_digest] = _rank(
                secret, "indicvoices-speaker-sample-v1", f"{language}|{speaker_digest}"
            )

        clip_priority = _rank(
            secret, "indicvoices-clip-sample-v1", f"{language}|{row_index}"
        )
        entry = (
            -clip_priority,
            -row_index,
            round(duration, 3),
            _category(row.get("scenario")),
            _category(row.get("task_name")),
        )
        heap = speaker_heaps[speaker_digest]
        if len(heap) < clips_per_speaker:
            heapq.heappush(heap, entry)
        elif entry > heap[0]:
            heapq.heapreplace(heap, entry)

    chosen_speakers = sorted(
        speaker_heaps,
        key=lambda digest: (speaker_ranks[digest], digest),
    )[:speakers_per_language]

    selected: list[dict[str, Any]] = []
    for digest in chosen_speakers:
        entries = sorted(
            speaker_heaps[digest],
            key=lambda entry: (-entry[0], -entry[1]),
        )
        for entry in entries:
            selected.append(
                {
                    "row_index": -entry[1],
                    "speaker_hmac": digest,
                    "duration_seconds": entry[2],
                    "scenario": entry[3],
                    "task_name": entry[4],
                }
            )

    selected.sort(key=lambda item: (item["speaker_hmac"], item["row_index"]))
    stats["unique_eligible_speakers"] = len(speaker_heaps)
    stats["selected_speakers"] = len(chosen_speakers)
    stats["selected_clips"] = len(selected)
    return selected, stats


def build_sample_plan(
    *,
    revision: str,
    token: str,
    speaker_secret: str,
    speakers_per_language: int,
    clips_per_speaker: int,
    min_duration: float,
    max_duration: float,
) -> dict[str, Any]:
    if not FULL_COMMIT.fullmatch(revision):
        raise ValueError("--revision must be a full immutable commit hash")
    if revision != PINNED_REVISION:
        raise ValueError(
            "revision differs from the reviewed IndicVoices pin; update the "
            "project config and re-audit before changing this safety pin"
        )
    if not token.strip():
        raise ValueError("HF_TOKEN is required because IndicVoices is gated")
    if len(speaker_secret.encode("utf-8")) < 32:
        raise ValueError("speaker HMAC secret must contain at least 32 UTF-8 bytes")

    result: dict[str, Any] = {
        "schema_version": 1,
        "status": "metadata_only_train_sample_plan",
        "dataset_id": DATASET_ID,
        "dataset_revision": revision,
        "license": "CC-BY-4.0",
        "dataset_library": {
            "name": "datasets",
            "version": importlib.metadata.version("datasets"),
            "row_order": "default unshuffled streaming iteration",
        },
        "selection": {
            "split": "train",
            "languages": list(LANGUAGES),
            "speakers_per_language_cap": speakers_per_language,
            "clips_per_speaker_cap": clips_per_speaker,
            "min_duration_seconds": min_duration,
            "max_duration_seconds": max_duration,
            "priority": "keyed HMAC deterministic sampling",
            "full_metadata_scan": True,
        },
        "access": {
            "metadata_columns_only": ["text", "duration", "speaker_id", "scenario", "task_name"],
            "transcript_values_inspected_for_nonempty_filter": True,
            "transcript_values_written": False,
            "raw_speaker_ids_written": False,
            "audio_column_selected": False,
            "audio_decoded": False,
            "audio_downloaded": False,
            "valid_split_accessed": False,
            "publisher_test_accessed": False,
        },
        "languages": {},
        "materialization_contract": (
            "Row indexes are valid only for this exact dataset revision, language "
            "config, train split, unshuffled streaming order, and recorded datasets "
            "library version. Recheck all of these before any later audio stage."
        ),
    }

    for language in LANGUAGES:
        stream = _load_split(language, "train", revision, token)
        selected, stats = plan_language_rows(
            stream,
            language=language,
            secret=speaker_secret,
            speakers_per_language=speakers_per_language,
            clips_per_speaker=clips_per_speaker,
            min_duration=min_duration,
            max_duration=max_duration,
        )
        result["languages"][language] = {
            "stats": stats,
            "selected_rows": selected,
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--token-env", default="HF_TOKEN")
    parser.add_argument("--speaker-hmac-env", default="SOVEREIGN_SPEAKER_HMAC_KEY")
    parser.add_argument("--speakers-per-language", type=int, default=64)
    parser.add_argument("--clips-per-speaker", type=int, default=8)
    parser.add_argument("--min-duration", type=float, default=1.0)
    parser.add_argument("--max-duration", type=float, default=30.5)
    args = parser.parse_args()

    token = os.environ.get(args.token_env, "")
    secret = os.environ.get(args.speaker_hmac_env, "")
    try:
        result = build_sample_plan(
            revision=args.revision,
            token=token,
            speaker_secret=secret,
            speakers_per_language=args.speakers_per_language,
            clips_per_speaker=args.clips_per_speaker,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
    except FileExistsError:
        raise SystemExit(f"Refusing to overwrite existing sample plan: {args.output}")
    except Exception as exc:
        raise SystemExit(f"indicvoices-sample-plan: {exc}") from exc

    print(json.dumps({
        "status": result["status"],
        "dataset_revision": result["dataset_revision"],
        "selected_clips_total": sum(
            item["stats"]["selected_clips"] for item in result["languages"].values()
        ),
        "languages": {
            language: item["stats"] for language, item in result["languages"].items()
        },
        "output": str(args.output),
        "raw_transcripts_or_speaker_ids_written": False,
        "audio_accessed": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
