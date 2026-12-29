#!/usr/bin/env python3
"""Metadata-only preflight for the locked all-22-language Indic DiarBench corpus.

Only Hub config/split metadata is inspected. No split rows are streamed; no
audio bytes, transcripts, recording IDs, speaker IDs, or demographics are read.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

DATASET_ID = "sarvamai/indic-diarbench"
DATASET_REVISION = "2edac741ebf5aa3b669dfef9a584ddb344d210e4"
LICENSE = "CC-BY-4.0"
LANGUAGES = (
    "Assamese", "Bengali", "Bodo", "Dogri", "Gujarati", "Hindi",
    "Kannada", "Kashmiri", "Konkani", "Maithili", "Malayalam", "Manipuri",
    "Marathi", "Nepali", "Odia", "Punjabi", "Sanskrit", "Santali",
    "Sindhi", "Tamil", "Telugu", "Urdu",
)
EXPECTED_ROW_FIELDS = {
    "audio", "recording_id", "language", "annotated_transcript",
    "dataset_type", "sample_id", "num_speakers", "num_segments", "duration_seconds",
}
EXPECTED_CONDITIONS = {"near field", "far field", "in the wild"}
SPLIT_POLICY = "metadata only; no train, validation or test split rows are read"


def _seconds(value: Any) -> float:
    if isinstance(value, (int, float)):
        result = float(value)
    else:
        parts = str(value or "").strip().split(":")
        if len(parts) == 1:
            result = float(parts[0])
        elif len(parts) == 3:
            result = float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        else:
            raise ValueError("unsupported timestamp format")
    if result < 0 or result == float("inf") or result != result:
        raise ValueError("timestamp must be finite and non-negative")
    return result


def inspect_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Synthetic-fixture row validator. Never called on publisher TEST rows."""
    missing = sorted(EXPECTED_ROW_FIELDS - set(row.keys()))
    if missing:
        raise ValueError("required row fields missing: " + ",".join(missing))
    audio = row.get("audio")
    if not isinstance(audio, Mapping) or not (audio.get("bytes") is not None or audio.get("path")):
        raise ValueError("audio must expose bytes or a path when decoded=False")
    audio_size = len(audio["bytes"]) if audio.get("bytes") is not None else None
    segments = row.get("annotated_transcript")
    if not isinstance(segments, list) or not segments:
        raise ValueError("annotated_transcript must be a non-empty list")
    duration = float(row.get("duration_seconds") or 0.0)
    if duration <= 0 or duration != duration or duration == float("inf"):
        raise ValueError("duration_seconds must be positive and finite")

    segment_keys, local_speakers = set(), set()
    speaker_missing = valid = invalid = invalid_text = 0
    for segment in segments:
        if not isinstance(segment, Mapping):
            raise ValueError("annotated_transcript items must be mappings")
        segment_keys.update(str(k) for k in segment.keys())
        if not isinstance(segment.get("transcript"), str) or not segment["transcript"].strip():
            invalid_text += 1
        speaker = segment.get("speaker_id")
        if speaker is None or not str(speaker).strip():
            speaker_missing += 1
        else:
            local_speakers.add(str(speaker))
        try:
            start, end = _seconds(segment.get("start_time")), _seconds(segment.get("end_time"))
            if end <= start or end > duration + 1.0:
                invalid += 1
            else:
                valid += 1
        except (TypeError, ValueError):
            invalid += 1

    condition = str(row.get("dataset_type") or "").strip().casefold()
    if condition not in EXPECTED_CONDITIONS:
        raise ValueError("dataset_type contains an unrecognised condition")
    if not str(row.get("recording_id") or "").strip() or not str(row.get("sample_id") or "").strip():
        raise ValueError("recording_id or sample_id is blank")
    if str(row.get("language") or "").strip().casefold() not in {x.casefold() for x in LANGUAGES}:
        raise ValueError("language does not match requested configuration")

    return {
        "row_fields": sorted(str(k) for k in row.keys()),
        "segment_fields": sorted(segment_keys),
        "audio_mapping_fields": sorted(str(k) for k in audio.keys()),
        "audio_bytes_size": audio_size,
        "audio_path_present": bool(audio.get("path")),
        "duration_seconds": round(duration, 3),
        "dataset_type": condition,
        "segment_count": len(segments),
        "speaker_id_present_count": len(segments) - speaker_missing,
        "speaker_id_missing_count": speaker_missing,
        "speaker_id_unique_local_count": len(local_speakers),
        "valid_intervals": valid,
        "invalid_intervals": invalid,
        "invalid_transcript_text_count": invalid_text,
    }


def run_preflight() -> dict[str, Any]:
    try:
        from datasets import get_dataset_config_names, load_dataset_builder
    except ImportError as exc:
        raise RuntimeError("Install datasets before running the preflight") from exc

    config_names = get_dataset_config_names(
        DATASET_ID,
        revision=DATASET_REVISION,
    )
    config_set = {str(name).casefold() for name in config_names}
    results: dict[str, Any] = {}
    missing: list[str] = []

    for language in LANGUAGES:
        if language.casefold() not in config_set:
            missing.append(language)
            continue
        builder = load_dataset_builder(
            DATASET_ID,
            name=language,
            revision=DATASET_REVISION,
        )
        split_names = sorted(str(name) for name in (builder.info.splits or {}).keys())
        if "test" not in split_names:
            raise ValueError(language + ": pinned dataset metadata does not expose the locked TEST split")
        results[language] = {
            "config_present": True,
            "available_split_metadata": split_names,
            "locked_test_split_present": True,
            "split_rows_read": 0,
            "audio_bytes_read": 0,
            "transcripts_read": 0,
        }

    if missing:
        raise ValueError("Pinned DiarBench revision is missing language configs: " + ", ".join(missing))
    if len(results) != 22:
        raise ValueError(f"Expected all 22 language configs; found {len(results)}")

    return {
        "status": "completed",
        "purpose": "Hub config/split metadata preflight only; no model inference or split-row access",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "license": LICENSE,
        "language_config_count": len(results),
        "languages": results,
        "split_policy": SPLIT_POLICY,
        "publisher_test_split_rows_read": False,
        "audio_downloaded_or_decoded": False,
        "transcripts_read": False,
        "privacy": {
            "audio_exported": False,
            "transcripts_exported": False,
            "sample_ids_exported": False,
            "recording_ids_exported": False,
            "speaker_ids_exported": False,
            "demographics_exported": False,
        },
        "limitations": [
            "This is metadata-only and does not validate row-level data at runtime.",
            "Synthetic unit tests separately validate the expected row and segment schema.",
            "The public TEST split remains locked for a future frozen-model evaluation.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_preflight()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "summary.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "dataset_id": result["dataset_id"],
        "dataset_revision": result["dataset_revision"],
        "language_config_count": result["language_config_count"],
        "languages": sorted(result["languages"]),
        "publisher_test_split_rows_read": False,
        "audio_downloaded_or_decoded": False,
        "transcripts_read": False,
        "output": str(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
