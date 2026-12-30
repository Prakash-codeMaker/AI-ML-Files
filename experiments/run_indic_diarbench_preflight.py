#!/usr/bin/env python3
"""Metadata-only preflight for the public Indic DiarBench test configs.

Fetches only the Hugging Face datasets-server rows API metadata for Assamese,
Bengali, Hindi and Odia. It checks pinned revision, test-row counts, audio URL
availability, transcript/speaker/timestamp structure, recording grouping and
acoustic condition coverage. Audio bytes and transcript text are not saved or
uploaded; this is a preflight, not an ASR benchmark.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone

DATASET = "sarvamai/indic-diarbench"
EXPECTED_REVISION = "92877bad8aab6e598167d91c6ee02aa8ca6ede09"
EXPECTED_ROWS = {"Assamese": 27, "Bengali": 104, "Hindi": 94, "Odia": 48}
DATASET_TYPES = {"Near field", "Far field", "In the wild"}
PAGE_SIZE = 100
USER_AGENT = "SOVEREIGN-ASR-Research/1.0"


def request_json(url: str, attempts: int = 6) -> dict:
    last_error = None
    for attempt in range(attempts):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=60) as response:
                if response.status != 200:
                    raise RuntimeError(f"Unexpected HTTP {response.status} for {url}")
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"Could not fetch {url}: {last_error}")


def check_audio_url(url: str) -> None:
    if EXPECTED_REVISION not in url:
        raise RuntimeError("Audio URL is not pinned to the expected dataset revision")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Range": "bytes=0-1023"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as response:
            if response.status not in (200, 206):
                raise RuntimeError(f"Audio range probe returned HTTP {response.status}")
            mime = response.headers.get("Content-Type", "").lower()
            if "audio" not in mime and "octet-stream" not in mime:
                raise RuntimeError(f"Audio URL has unexpected content type {mime!r}")
            first = response.read(1024)
            if not first:
                raise RuntimeError("Audio range probe returned an empty body")
    except Exception as exc:
        raise RuntimeError(f"Could not read audio asset: {exc}") from exc


def overlap_duration(intervals: list[tuple[float, float]]) -> float:
    """Return total time covered by two or more annotated intervals."""
    events = []
    for start, end in intervals:
        if end > start:
            events.append((start, 1))
            events.append((end, -1))
    events.sort(key=lambda event: (event[0], event[1]))
    active = 0
    previous = None
    overlap = 0.0
    index = 0
    while index < len(events):
        current_time = events[index][0]
        if previous is not None and active >= 2:
            overlap += max(0.0, current_time - previous)
        # Apply all events at the current timestamp together.
        while index < len(events) and events[index][0] == current_time:
            active += events[index][1]
            index += 1
        previous = current_time
    return overlap


def load_config(config: str) -> list[dict]:
    rows = []
    offset = 0
    total = None
    while total is None or offset < total:
        query = urllib.parse.urlencode({
            "dataset": DATASET,
            "config": config,
            "split": "test",
            "offset": offset,
            "length": PAGE_SIZE,
        })
        data = request_json("https://datasets-server.huggingface.co/rows?" + query)
        if total is None:
            total = int(data.get("num_rows_total", 0))
            if total != EXPECTED_ROWS[config]:
                raise RuntimeError(
                    f"{config}: rows API reports {total}, expected {EXPECTED_ROWS[config]}"
                )
        batch = data.get("rows") or []
        if not batch:
            if offset < total:
                raise RuntimeError(f"{config}: empty page at offset {offset} of {total}")
            break
        rows.extend(item["row"] for item in batch)
        offset += len(batch)
    if len(rows) != total:
        raise RuntimeError(f"{config}: fetched {len(rows)} rows, expected {total}")
    return rows


def inspect_config(config: str) -> dict:
    rows = load_config(config)
    conditions = Counter()
    recording_rows = Counter()
    speakers_by_recording = defaultdict(set)
    total_duration = 0.0
    total_segments = 0
    nonempty_segments = 0
    empty_segments = 0
    overlapped_samples = 0
    overlap_seconds = 0.0
    first_asset_ok = False
    sample_ids = set()

    for index, row in enumerate(rows):
        if row.get("language") != config:
            raise RuntimeError(f"{config}: language mismatch in row {index}")
        recording_id = str(row.get("recording_id") or "").strip()
        sample_id = str(row.get("sample_id") or "").strip()
        condition = str(row.get("dataset_type") or "").strip()
        duration = float(row.get("duration_seconds") or 0)
        audio = row.get("audio")
        if not recording_id or not sample_id or not condition or duration <= 0:
            raise RuntimeError(f"{config}: missing recording, sample, condition or duration")
        if condition not in DATASET_TYPES:
            raise RuntimeError(f"{config}: unrecognized acoustic condition {condition!r}")
        if sample_id in sample_ids:
            raise RuntimeError(f"{config}: duplicate sample_id {sample_id}")
        sample_ids.add(sample_id)
        conditions[condition] += 1
        recording_rows[recording_id] += 1
        total_duration += duration

        if not isinstance(audio, list) or not audio or not isinstance(audio[0], dict):
            raise RuntimeError(f"{config}: invalid audio feature for sample {sample_id}")
        audio_url = str(audio[0].get("src") or "")
        if not audio_url.startswith("https://"):
            raise RuntimeError(f"{config}: missing HTTPS audio URL for {sample_id}")
        if not first_asset_ok:
            check_audio_url(audio_url)
            first_asset_ok = True

        annotations = row.get("annotated_transcript")
        if not isinstance(annotations, list) or not annotations:
            raise RuntimeError(f"{config}: missing annotations for sample {sample_id}")
        intervals = []
        for segment in annotations:
            if not isinstance(segment, dict):
                raise RuntimeError(f"{config}: malformed annotation segment")
            speaker_id = str(segment.get("speaker_id") or "").strip()
            transcript = str(segment.get("transcript") or "").strip()
            start = float(segment.get("start_time") or 0)
            end = float(segment.get("end_time") or 0)
            if not speaker_id or start < 0 or end <= start or end > duration + 0.25:
                raise RuntimeError(f"{config}: invalid segment metadata in {sample_id}")
            speakers_by_recording[recording_id].add(speaker_id)
            intervals.append((start, end))
            total_segments += 1
            if transcript:
                nonempty_segments += 1
            else:
                empty_segments += 1
        current_overlap = overlap_duration(intervals)
        overlap_seconds += current_overlap
        if current_overlap > 0:
            overlapped_samples += 1

    return {
        "rows": len(rows),
        "recordings": len(recording_rows),
        "speakers_scoped_to_recording": sum(len(value) for value in speakers_by_recording.values()),
        "conditions": dict(sorted(conditions.items())),
        "duration_hours": total_duration / 3600.0,
        "segments": total_segments,
        "nonempty_transcript_segments": nonempty_segments,
        "empty_transcript_segments": empty_segments,
        "samples_with_overlapping_segments": overlapped_samples,
        "annotated_overlap_hours": overlap_seconds / 3600.0,
        "max_samples_from_one_recording": max(recording_rows.values()),
        "audio_probe_passed": first_asset_ok,
    }


def main() -> int:
    metadata = request_json("https://huggingface.co/api/datasets/" + DATASET)
    if metadata.get("sha") != EXPECTED_REVISION:
        raise RuntimeError(
            f"Dataset revision changed: expected {EXPECTED_REVISION}, got {metadata.get('sha')}"
        )
    if metadata.get("private") or metadata.get("gated") or metadata.get("disabled"):
        raise RuntimeError("Indic DiarBench is not currently publicly accessible")

    split_query = urllib.parse.urlencode({"dataset": DATASET})
    split_info = request_json("https://datasets-server.huggingface.co/splits?" + split_query)
    available = {
        (item.get("config"), item.get("split"))
        for item in split_info.get("splits", [])
    }
    missing = [(config, "test") for config in EXPECTED_ROWS if (config, "test") not in available]
    if missing:
        raise RuntimeError(f"Missing expected test splits: {missing}")

    output = {
        "status": "completed",
        "task": "Indic DiarBench public multi-speaker ASR data preflight",
        "dataset": DATASET,
        "revision": EXPECTED_REVISION,
        "license": "CC-BY-4.0",
        "public": True,
        "gated": False,
        "split": "test",
        "configs": {},
        "limitations": [
            "This is metadata/audio-access preflight only; no ASR inference is run.",
            "Audio URLs are probed with a bounded 1 KiB range request; full audio is not downloaded in this preflight.",
            "The data card identifies audio as 16 kHz mono and annotations as human-corrected speaker-attributed segments.",
            "Multiple samples share recording_id; recording_id must be the bootstrap cluster and must not be split across train/evaluation.",
            "Overlapping speech means a flattened single-stream WER protocol needs to be stated explicitly; no cpWER or diarization score is implied by this preflight.",
        ],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    for config in EXPECTED_ROWS:
        output["configs"][config] = inspect_config(config)

    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
