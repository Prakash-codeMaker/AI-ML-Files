#!/usr/bin/env python3
"""Export aligned short Bhojpuri speech chunks for AI4Bharat's itdb pipeline.

Important: Rural_Women_ASR_v2 has chunk-level text aligned to audio_path,
while verbatim and normalized may describe a much longer recording. The
default is therefore text. The exporter verifies WAV duration against
audio_chunk_duration and retains speaker IDs for leakage-safe grouping.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import wave
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

DATASET_ID = "ai4bharat/Rural_Women_ASR_v2"
DATASET_SPLIT = "Bhojpuri"
DEFAULT_TRANSCRIPT_FIELD = "text"
DURATION_GAP_SEC = 0.25
DURATION_GAP_FRACTION = 0.01


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="New directory for manifest.jsonl, metadata.jsonl and downloaded WAV files.")
    parser.add_argument("--transcript-field", choices=("text", "verbatim", "normalized"),
                        default=DEFAULT_TRANSCRIPT_FIELD,
                        help="Use text for chunk-aligned ASR targets. Full-recording fields are not chunk-aligned.")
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


def wav_info(audio_bytes: bytes) -> dict[str, Any]:
    """Read real duration/sample rate/channel count from the WAV container."""
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wav:
            frames = wav.getnframes()
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            if frames <= 0 or sample_rate <= 0:
                raise ValueError("empty or invalid WAV stream")
            return {
                "duration": frames / sample_rate,
                "sample_rate": sample_rate,
                "channels": channels,
                "sample_width_bytes": sample_width,
                "frames": frames,
            }
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"cannot parse PCM WAV header: {exc}") from exc


def convert_rows(
    rows: Iterable[dict[str, Any]],
    output_dir: Path,
    transcript_field: str = DEFAULT_TRANSCRIPT_FIELD,
    max_samples: int | None = None,
    shuffle_seed: int | None = None,
) -> dict[str, Any]:
    if transcript_field not in {"text", "verbatim", "normalized"}:
        raise ValueError("transcript_field must be text, verbatim or normalized")
    if max_samples is not None and max_samples < 1:
        raise ValueError("max_samples must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.jsonl"
    metadata_path = output_dir / "metadata.jsonl"
    rejects_path = output_dir / "rejects.csv"

    reject_fields = ("row_number", "reason", "speaker_id")
    speakers: set[str] = set()
    districts: Counter[str] = Counter()
    scenarios: Counter[str] = Counter()
    duration_bins: Counter[str] = Counter()
    sample_rates: Counter[str] = Counter()
    accepted = rejected = 0
    seen_audio: set[str] = set()
    seen_ids: set[str] = set()
    duration_total = 0.0
    duration_min = float("inf")
    duration_max = 0.0

    with manifest_path.open("w", encoding="utf-8", newline="") as manifest_handle, \
         metadata_path.open("w", encoding="utf-8", newline="") as metadata_handle, \
         rejects_path.open("w", encoding="utf-8", newline="") as reject_handle:
        reject_writer = csv.DictWriter(reject_handle, fieldnames=reject_fields)
        reject_writer.writeheader()

        iterator = iter(rows)
        try:
            for row_number, row in enumerate(iterator, start=1):
                if max_samples is not None and accepted >= max_samples:
                    break
                speaker_id = str(row.get("speaker_id") or "").strip()
                transcript_value = row.get(transcript_field)
                transcript = transcript_value.strip() if isinstance(transcript_value, str) else ""
                audio_path = None
                try:
                    if not speaker_id:
                        raise ValueError("missing speaker_id; cannot guarantee speaker-disjoint splits")
                    if not transcript:
                        raise ValueError(f"empty or non-string {transcript_field} chunk transcript")
                    if transcript_field != "text":
                        raise ValueError(
                            f"{transcript_field} is recording-level text in this dataset; "
                            "use the chunk-aligned text field for audio_path."
                        )

                    audio_bytes = extract_audio_bytes(row.get("audio_path"))
                    audio_hash = hashlib.sha256(audio_bytes).hexdigest()
                    if audio_hash in seen_audio:
                        raise ValueError("duplicate audio bytes")
                    if not audio_bytes.startswith(b"RIFF"):
                        raise ValueError("audio is not a RIFF/WAV file")
                    wav = wav_info(audio_bytes)
                    duration = float(wav["duration"])
                    if not 0.0 < duration <= 180.0:
                        raise ValueError(f"implausible audio chunk duration: {duration:.3f}s")
                    declared = row.get("audio_chunk_duration")
                    if declared not in (None, ""):
                        declared = float(declared)
                        gap = abs(duration - declared)
                        allowed = max(DURATION_GAP_SEC, DURATION_GAP_FRACTION * duration)
                        if gap > allowed:
                            raise ValueError(
                                f"audio_chunk_duration mismatch: WAV={duration:.4f}s "
                                f"metadata={declared:.4f}s tolerance={allowed:.4f}s"
                            )

                    sample_id = f"bhojpuri-{audio_hash[:20]}"
                    if sample_id in seen_ids:
                        raise ValueError("duplicate derived sample id")
                    filename = f"{sample_id}.wav"
                    audio_path = audio_dir / filename
                    audio_path.write_bytes(audio_bytes)

                    record = {
                        "id": sample_id,
                        "audio_filepath": f"audio/{filename}",
                        "text": transcript,
                        "lang": "bho",
                        "speaker_id": speaker_id,
                        "duration": duration,
                    }
                    source_metadata = {
                        "id": sample_id,
                        "speaker_id": speaker_id,
                        "district": str(row.get("district") or "unknown"),
                        "scenario": str(row.get("scenario") or "unknown"),
                        "task_name": str(row.get("task_name") or "unknown"),
                        "audio_chunk_duration_metadata": (
                            float(row["audio_chunk_duration"])
                            if row.get("audio_chunk_duration") not in (None, "") else None
                        ),
                        "audio_raw_duration_metadata": (
                            float(row["audio_raw_duration"])
                            if row.get("audio_raw_duration") not in (None, "") else None
                        ),
                        "audio_segmented_duration_metadata": (
                            float(row["audio_segmented_duration"])
                            if row.get("audio_segmented_duration") not in (None, "") else None
                        ),
                        "wav_duration_seconds": duration,
                        "sample_rate": wav["sample_rate"],
                        "channels": wav["channels"],
                        "source_transcript_field": transcript_field,
                        "source_verbatim_sha256": (
                            hashlib.sha256(str(row.get("verbatim") or "").encode("utf-8")).hexdigest()
                            if row.get("verbatim") else None
                        ),
                    }

                    manifest_handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    metadata_handle.write(json.dumps(source_metadata, ensure_ascii=False) + "\n")
                    manifest_handle.flush()
                    metadata_handle.flush()

                    seen_audio.add(audio_hash)
                    seen_ids.add(sample_id)
                    speakers.add(speaker_id)
                    districts[source_metadata["district"]] += 1
                    scenarios[source_metadata["scenario"]] += 1
                    sample_rates[str(wav["sample_rate"])] += 1
                    if duration < 1:
                        duration_bin = "<1s"
                    elif duration < 4:
                        duration_bin = "1-4s"
                    elif duration < 10:
                        duration_bin = "4-10s"
                    elif duration < 20:
                        duration_bin = "10-20s"
                    else:
                        duration_bin = ">=20s"
                    duration_bins[duration_bin] += 1
                    accepted += 1
                    duration_total += duration
                    duration_min = min(duration_min, duration)
                    duration_max = max(duration_max, duration)
                except Exception as exc:
                    rejected += 1
                    if audio_path and audio_path.exists():
                        audio_path.unlink()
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
        "dataset_schema_note": "text is audio-chunk-level; verbatim/normalized are recording-level fields",
        "transcript_field": transcript_field,
        "target_language_code": "bho",
        "target_script": "native (QA and tokenizer checks still required)",
        "accepted_rows": accepted,
        "rejected_rows": rejected,
        "unique_speakers": len(speakers),
        "total_audio_hours": round(duration_total / 3600, 4),
        "mean_chunk_seconds": round(duration_total / accepted, 4) if accepted else 0.0,
        "min_chunk_seconds": round(duration_min, 4) if accepted else None,
        "max_chunk_seconds": round(duration_max, 4) if accepted else None,
        "duration_bins": dict(sorted(duration_bins.items())),
        "sample_rate_counts": dict(sorted(sample_rates.items())),
        "district_row_counts": dict(sorted(districts.items())),
        "scenario_row_counts": dict(sorted(scenarios.items())),
        "shuffle_seed": shuffle_seed,
        "audio_sent_to_asr_api": False,
        "storage_note": "local export; public runner artifact only stores bounded public CC-BY-4.0 sample",
        "split_policy": "speaker_id grouping; official itdb BackHalf owns final assignment",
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
        raise SystemExit('Install first: python -m pip install "datasets==4.1.1"') from exc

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
            shuffle_seed=args.seed,
        )
        del dataset
    except Exception as exc:
        print(f"RURAL WOMEN EXPORT FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(inventory, ensure_ascii=False, indent=2))
    print(f"itdb input manifest: {output_dir / 'manifest.jsonl'}")
    print(f"itdb metadata sidecar: {output_dir / 'metadata.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
