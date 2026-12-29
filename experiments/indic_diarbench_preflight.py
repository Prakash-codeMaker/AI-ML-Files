#!/usr/bin/env python3
"""Bounded metadata-only preflight for the locked Indic DiarBench test corpus."""
from __future__ import annotations
import argparse, json, math
from collections import Counter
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
PREFLIGHT_SPLIT = "train"
EXPECTED_ROW_FIELDS = {
    "audio", "recording_id", "language", "annotated_transcript",
    "dataset_type", "sample_id", "num_speakers", "num_segments", "duration_seconds",
}
EXPECTED_CONDITIONS = {"near field", "far field", "in the wild"}

def _seconds(value: Any) -> float:
    if isinstance(value, (int, float)):
        result = float(value)
    else:
        parts = str(value or "").strip().split(":")
        if len(parts) == 1:
            result = float(parts[0])
        elif len(parts) == 3:
            result = float(parts[0])*3600 + float(parts[1])*60 + float(parts[2])
        else:
            raise ValueError("unsupported timestamp format")
    if not math.isfinite(result) or result < 0:
        raise ValueError("timestamp must be finite and non-negative")
    return result

def inspect_row(row: Mapping[str, Any]) -> dict[str, Any]:
    keys = set(row.keys())
    missing = sorted(EXPECTED_ROW_FIELDS - keys)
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
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("duration_seconds must be positive and finite")

    segment_keys, timestamp_types, local_speakers = set(), Counter(), set()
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
        start_value, end_value = segment.get("start_time"), segment.get("end_time")
        timestamp_types[type(start_value).__name__ + "/" + type(end_value).__name__] += 1
        try:
            start, end = _seconds(start_value), _seconds(end_value)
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
        "row_fields": sorted(str(k) for k in keys),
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
        "timestamp_types": dict(timestamp_types),
        "valid_intervals": valid,
        "invalid_intervals": invalid,
        "invalid_transcript_text_count": invalid_text,
    }

def run_preflight(rows_per_language: int = 3) -> dict[str, Any]:
    if not 1 <= rows_per_language <= 5:
        raise ValueError("rows_per_language must be between 1 and 5")
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError("Install datasets before running the preflight") from exc

    results = {}
    for language in LANGUAGES:
        stream = load_dataset(DATASET_ID, language, split=PREFLIGHT_SPLIT,
                              revision=DATASET_REVISION, streaming=True)
        stream = stream.cast_column("audio", Audio(decode=False))
        row_keys, segment_keys = set(), set()
        conditions, timestamp_types = Counter(), Counter()
        segment_counts, durations = [], []
        speaker_present = speaker_missing = valid = invalid = invalid_text = 0
        audio_bytes = audio_paths = recording_groups = observed = 0
        # Source IDs are counted in memory only; never emitted.
        recording_ids = set()
        for row in stream:
            d = inspect_row(row)
            observed += 1
            row_keys.update(d["row_fields"])
            segment_keys.update(d["segment_fields"])
            conditions[d["dataset_type"]] += 1
            timestamp_types.update(d["timestamp_types"])
            segment_counts.append(d["segment_count"])
            durations.append(d["duration_seconds"])
            speaker_present += d["speaker_id_present_count"]
            speaker_missing += d["speaker_id_missing_count"]
            valid += d["valid_intervals"]
            invalid += d["invalid_intervals"]
            invalid_text += d["invalid_transcript_text_count"]
            audio_bytes += d["audio_bytes_size"] or 0
            audio_paths += int(d["audio_path_present"])
            recording_ids.add(str(row["recording_id"]))
            if observed >= rows_per_language:
                break
        if observed == 0:
            raise ValueError(language + ": test split is empty or unavailable")
        results[language] = {
            "rows_sampled": observed,
            "row_fields": sorted(row_keys),
            "segment_fields": sorted(segment_keys),
            "conditions_seen": dict(conditions),
            "segments_seen": sum(segment_counts),
            "segments_per_row_min": min(segment_counts),
            "segments_per_row_max": max(segment_counts),
            "unique_recording_groups_in_sample": len(recording_ids),
            "speaker_id_present_segments": speaker_present,
            "speaker_id_missing_segments": speaker_missing,
            "timestamp_types": dict(timestamp_types),
            "valid_intervals": valid,
            "invalid_intervals": invalid,
            "invalid_transcript_text_count": invalid_text,
            "audio_bytes_observed": audio_bytes,
            "rows_with_audio_path": audio_paths,
            "duration_seconds_min": min(durations),
            "duration_seconds_max": max(durations),
        }
    return {
        "status": "completed",
        "purpose": "metadata-only streaming schema preflight; no model inference",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "license": LICENSE,
        "split": "train (metadata-only schema preflight; no model training)",
        "languages": results,
        "privacy": {
            "audio_exported": False, "transcripts_exported": False,
            "sample_ids_exported": False, "recording_ids_exported": False,
            "speaker_ids_exported": False, "demographics_exported": False,
        },
        "limitations": [
            "Only the first bounded TRAIN rows per language are inspected for schema; no TEST rows are read.",
            "This is a schema and stream-access preflight, not an ASR score; the publisher TEST split remains locked.",
            "Clips from one recording are not independent; recording_id is the bootstrap cluster.",
            "Speaker labels are never treated as globally unique across recordings.",
            "In-the-wild speaker identity is not a cross-recording cluster; recording_id remains the safe cluster.",
        ],
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-per-language", type=int, default=3)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_preflight(args.rows_per_language)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "summary.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "dataset_id": result["dataset_id"],
        "dataset_revision": result["dataset_revision"],
        "rows_sampled_per_language": {k:v["rows_sampled"] for k,v in result["languages"].items()},
        "field_contract": {k:{"row_fields":v["row_fields"],"segment_fields":v["segment_fields"],
                              "conditions":v["conditions_seen"],"invalid_intervals":v["invalid_intervals"]}
                           for k,v in result["languages"].items()},
        "output": str(output),
        "privacy": result["privacy"],
    }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
