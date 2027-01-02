#!/usr/bin/env python3
"""Stream the AI4Bharat rural Bhojpuri corpus into an itdb-ready local manifest.

Audio is downloaded only to the selected local output directory. No external
ASR API is called. The official Core fine-tuning toolkit handles transcript QA,
deduplication, speaker-group splits and attestation after this export.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

DATASET_ID = "ai4bharat/Rural_Women_ASR_v2"
DATASET_SPLIT = "Bhojpuri"
DEFAULT_TRANSCRIPT_FIELD = "verbatim"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory for manifest.jsonl and downloaded WAV files.")
    parser.add_argument("--transcript-field", choices=("verbatim", "normalized", "text"),
                        default=DEFAULT_TRANSCRIPT_FIELD)
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Bounded pilot export. Omit to stream the full Bhojpuri split.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Allow writing into an existing output directory.")
    parser.add_argument("--shuffle-buffer-size", type=int, default=5000,
                        help="Streaming shuffle buffer; improves geographic/speaker mixing.")
    parser.add_argument("--seed", type=int, default=20270102,
                        help="Fixed streaming shuffle seed for reproducibility.")
    return parser.parse_args()


def extract_audio_bytes(value: Any) -> bytes:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, dict):
        blob = value.get("bytes")
        if blob is not None:
            return bytes(blob)
        path_value = value.get("path")
        if path_value:
            path = Path(str(path_value)).expanduser()
            if path.is_file():
                return path.read_bytes()
    if isinstance(value, str):
        path = Path(value).expanduser()
        if path.is_file():
            return path.read_bytes()
    raise ValueError("audio_path contains neither embedded bytes nor a readable local path")


def convert_rows(
    rows: Iterable[dict[str, Any]],
    output_dir: Path,
    transcript_field: str = DEFAULT_TRANSCRIPT_FIELD,
    max_samples: int | None = None,
) -> dict[str, Any]:
    if transcript_field not in {"verbatim", "normalized", "text"}:
        raise ValueError("transcript_field must be verbatim, normalized or text")
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    rejects_path = output_dir / "rejects.csv"

    manifest_fields = ("id", "audio_filepath", "text", "lang", "speaker_id", "duration")
    reject_fields = ("row_number", "reason", "speaker_id")
    speakers: set[str] = set()
    districts: Counter[str] = Counter()
    scenarios: Counter[str] = Counter()
    accepted = 0
    rejected = 0
    seen_audio: set[str] = set()
    seen_ids: set[str] = set()
    duration_total = 0.0
    manifest_mode = "w"

    with manifest_path.open(manifest_mode, encoding="utf-8", newline="") as manifest_handle, \
         rejects_path.open("w", encoding="utf-8", newline="") as reject_handle:
        reject_writer = csv.DictWriter(reject_handle, fieldnames=reject_fields)
        reject_writer.writeheader()

        iterator = iter(rows)
        try:
            for row_number, row in enumerate(iterator, start=1):
                if max_samples is not None and accepted >= max_samples:
                    break
                speaker_id = str(row.get("speaker_id") or "").strip()
                transcript = str(row.get(transcript_field) or "").strip()
                try:
                    if not speaker_id:
                        raise ValueError("missing speaker_id; cannot guarantee speaker-disjoint splits")
                    if not transcript:
                        raise ValueError(f"empty {transcript_field} transcript")
                    audio_bytes = extract_audio_bytes(row.get("audio_path"))
                    audio_hash = hashlib.sha256(audio_bytes).hexdigest()
                    if audio_hash in seen_audio:
                        raise ValueError("duplicate audio bytes")
                    if not audio_bytes.startswith(b"RIFF"):
                        raise ValueError("audio is not a RIFF/WAV file")
                    sample_id = f"bhojpuri-{audio_hash[:20]}"
                    if sample_id in seen_ids:
                        raise ValueError("duplicate derived sample id")
    
                    filename = f"{sample_id}.wav"
                    target = audio_dir / filename
                    target.write_bytes(audio_bytes)
                    duration_value = row.get("audio_chunk_duration")
                    if duration_value in (None, ""):
                        duration_value = row.get("audio_raw_duration")
                    duration = float(duration_value) if duration_value not in (None, "") else 0.0
                    if duration <= 0:
                        raise ValueError("missing or invalid audio duration")
    
                    record = {
                        "id": sample_id,
                        "audio_filepath": f"audio/{filename}",
                        "text": transcript,
                        "lang": "bho",
                        "speaker_id": speaker_id,
                        "duration": duration,
                    }
                    manifest_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    manifest_handle.flush()
                    seen_audio.add(audio_hash)
                    seen_ids.add(sample_id)
                    speakers.add(speaker_id)
                    districts[str(row.get("district") or "unknown")] += 1
                    scenarios[str(row.get("scenario") or "unknown")] += 1
                    accepted += 1
                    duration_total += duration
                except Exception as exc:
                    rejected += 1
                    reject_writer.writerow({
                        "row_number": row_number,
                        "reason": f"{type(exc).__name__}: {exc}",
                        "speaker_id": speaker_id,
                    })
                    reject_handle.flush()
        finally:
            close_iterator = getattr(iterator, "close", None)
            if callable(close_iterator):
                close_iterator()

    inventory = {
        "dataset_id": DATASET_ID,
        "dataset_split": DATASET_SPLIT,
        "dataset_license": "CC-BY-4.0",
        "transcript_field": transcript_field,
        "target_language_code": "bho",
        "target_script": "native (as supplied; QA by itdb still required)",
        "accepted_rows": accepted,
        "rejected_rows": rejected,
        "unique_speakers": len(speakers),
        "total_audio_hours": round(duration_total / 3600, 4),
        "district_row_counts": dict(sorted(districts.items())),
        "scenario_row_counts": dict(sorted(scenarios.items())),
        "audio_sent_to_asr_api": False,
        "storage_note": "local export; any later artifact upload is governed separately",
        "split_policy": "speaker_id grouping; assignment by official itdb BackHalf",
    }
    (output_dir / "inventory.json").write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return inventory


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(
            f"{output_dir} is not empty. Choose a new path or pass --overwrite."
        )
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise SystemExit('Install first: python -m pip install "datasets[audio]"') from exc

    try:
        if args.shuffle_buffer_size < 1:
            raise ValueError("--shuffle-buffer-size must be positive")
        dataset = load_dataset(DATASET_ID, split=DATASET_SPLIT, streaming=True)
        dataset = dataset.cast_column("audio_path", Audio(decode=False))
        dataset = dataset.shuffle(seed=args.seed, buffer_size=args.shuffle_buffer_size)
        inventory = convert_rows(
            dataset,
            output_dir,
            transcript_field=args.transcript_field,
            max_samples=args.max_samples,
        )
        del dataset
    except Exception as exc:
        print(f"RURAL WOMEN EXPORT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(inventory, ensure_ascii=False, indent=2))
    print(f"itdb input manifest: {output_dir / 'manifest.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
