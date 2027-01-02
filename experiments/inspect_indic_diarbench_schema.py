#!/usr/bin/env python3
"""Metadata-only schema and eligibility diagnostics for public Indic DiarBench."""
from __future__ import annotations
import json
from collections import Counter, defaultdict
from datasets import load_dataset

DATASET = "sarvamai/indic-diarbench"
REVISION = "dc576310b20db241c7e76f95ed9eb0d23f1d8b3d"
TARGETS = {"as": {"assamese", "as"}, "bn": {"bengali", "bn"}, "or": {"odia", "or"}}


def overlap_ratio(a, b):
    if a["speaker"] == b["speaker"]:
        return 0.0
    overlap = max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))
    return overlap / max(1e-9, a["end"] - a["start"])


def main():
    ds = load_dataset(DATASET, split="test", revision=REVISION, streaming=True)
    metadata_columns = [
        "recording_id", "language", "annotated_transcript",
        "dataset_type", "sample_id", "num_speakers", "num_segments",
        "duration_seconds",
    ]
    ds = ds.select_columns(metadata_columns)
    print("DATASET_SCHEMA", json.dumps({
        "features": {k: str(v) for k, v in ds.features.items()},
        "mode": "streaming_metadata_columns_only",
        "revision": REVISION,
    }, sort_keys=True))
    stats = {code: {
        "rows": 0, "recordings": set(), "conditions": Counter(),
        "segments_total": 0, "duration_bins": Counter(),
        "with_2plus_speakers": 0, "rows_with_transcript": 0,
        "overlap_segments": 0, "eligible_segments_08_20": 0,
        "eligible_nonoverlap_segments": 0,
        "eligible_recordings_current_rule": set(),
        "eligible_recordings_relaxed_rule": set(),
        "example_segment_keys": None, "segment_value_types": None,
        "duration_min": None, "duration_max": None,
    } for code in TARGETS}
    total_rows_scanned = 0
    for row in ds:
        total_rows_scanned += 1
        language = str(row.get("language") or "").strip().casefold()
        code = next((c for c, aliases in TARGETS.items() if language in aliases), None)
        if code is None:
            continue
        s = stats[code]
        s["rows"] += 1
        recording = str(row.get("recording_id") or "")
        if recording:
            s["recordings"].add(recording)
        s["conditions"][str(row.get("dataset_type") or "unknown")] += 1
        raw_segments = row.get("annotated_transcript") or []
        if raw_segments:
            s["rows_with_transcript"] += 1
        if raw_segments and s["example_segment_keys"] is None:
            s["example_segment_keys"] = sorted(list(raw_segments[0].keys())) if isinstance(raw_segments[0], dict) else type(raw_segments[0]).__name__
            s["segment_value_types"] = {k: type(v).__name__ for k, v in raw_segments[0].items()} if isinstance(raw_segments[0], dict) else {}
        segments = []
        for item in raw_segments:
            if not isinstance(item, dict):
                continue
            try:
                start = float(item.get("start_time"))
                end = float(item.get("end_time"))
                text = str(item.get("transcript") or "").strip()
                speaker = str(item.get("speaker_id") or "").strip()
            except (TypeError, ValueError):
                continue
            if not text or not speaker or end <= start:
                continue
            duration = end - start
            segments.append({"start": start, "end": end, "speaker": speaker, "duration": duration})
            s["segments_total"] += 1
            s["duration_min"] = duration if s["duration_min"] is None else min(s["duration_min"], duration)
            s["duration_max"] = duration if s["duration_max"] is None else max(s["duration_max"], duration)
            bucket = "<0.8" if duration < 0.8 else ("0.8-20" if duration <= 20.0 else ">20")
            s["duration_bins"][bucket] += 1
            if 0.8 <= duration <= 20.0:
                s["eligible_segments_08_20"] += 1
        if len({x["speaker"] for x in segments}) >= 2:
            s["with_2plus_speakers"] += 1
        nonoverlap = [
            item for item in segments
            if not any(overlap_ratio(item, other) > 0.10 for other in segments if other is not item)
            and 0.8 <= item["duration"] <= 20.0
        ]
        s["overlap_segments"] += sum(1 for item in segments if any(overlap_ratio(item, other) > 0.10 for other in segments if other is not item))
        s["eligible_nonoverlap_segments"] += len(nonoverlap)
        distinct_speakers = {x["speaker"] for x in nonoverlap}
        if len(nonoverlap) >= 4 and len(distinct_speakers) >= 2:
            s["eligible_recordings_relaxed_rule"].add(recording)
        # Original pack algorithm requires a recording to offer >=4 selected turns
        # while distributing at least two turns to two speakers.
        per_speaker = Counter(x["speaker"] for x in nonoverlap)
        can_supply_four = 0
        speaker_count = 0
        for count in sorted(per_speaker.values(), reverse=True):
            can_supply_four += min(count, 2)
            speaker_count += 1
            if can_supply_four >= 4:
                break
        if can_supply_four >= 4 and speaker_count >= 2:
            s["eligible_recordings_current_rule"].add(recording)

    output = {}
    for code, s in stats.items():
        output[code] = {
            "rows": s["rows"],
            "recording_clusters": len(s["recordings"]),
            "recording_conditions_row_counts": dict(s["conditions"]),
            "rows_with_transcript": s["rows_with_transcript"],
            "segments_total": s["segments_total"],
            "duration_bins_seconds": dict(s["duration_bins"]),
            "duration_min_seconds": s["duration_min"],
            "duration_max_seconds": s["duration_max"],
            "rows_with_two_or_more_speakers": s["with_2plus_speakers"],
            "segments_excluded_as_overlapping": s["overlap_segments"],
            "segments_in_duration_range": s["eligible_segments_08_20"],
            "segments_after_overlap_filter": s["eligible_nonoverlap_segments"],
            "recordings_eligible_current_turn_selection_rule": len(s["eligible_recordings_current_rule"]),
            "recordings_eligible_relaxed_turn_selection_rule": len(s["eligible_recordings_relaxed_rule"]),
            "example_segment_keys_only": s["example_segment_keys"],
            "example_segment_value_types_only": s["segment_value_types"],
        }
    print("AGGREGATE_SCHEMA_DIAGNOSTICS", json.dumps({
        "total_rows_scanned": total_rows_scanned,
        "per_language": output,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
