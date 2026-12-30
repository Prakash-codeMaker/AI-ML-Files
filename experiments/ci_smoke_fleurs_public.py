#!/usr/bin/env python3
"""Bounded real-data FLEURS stream/decode smoke test; no training or uploads."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np

DATASET = "google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LANGUAGES = {
    "assamese": "as_in",
    "bengali": "bn_in",
    "hindi": "hi_in",
    "odia": "or_in",
}
ALLOWED_SPLITS = ("train", "validation")
SAMPLE_RATE = 16_000


def pcm16_wav(audio: Any) -> tuple[bytes, float]:
    if not isinstance(audio, dict):
        raise ValueError("audio field is not a decoded mapping")
    rate = int(audio.get("sampling_rate") or 0)
    if rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz, received {rate}")
    samples = np.asarray(audio.get("array"), dtype=np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=0 if samples.shape[0] <= 8 and samples.shape[1] > samples.shape[0] else 1)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("audio must be non-empty, finite and mono after conversion")
    samples = np.clip(samples, -1.0, 1.0)
    pcm = np.rint(samples * 32767.0).astype("<i2", copy=False).tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(SAMPLE_RATE)
        writer.writeframes(pcm)
    duration = len(samples) / SAMPLE_RATE
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("invalid audio duration")
    return buffer.getvalue(), duration


def run(max_train_rows: int, max_validation_rows: int) -> dict[str, Any]:
    from datasets import load_dataset

    if max_train_rows < 1 or max_validation_rows < 1:
        raise ValueError("row limits must be positive")
    report: dict[str, Any] = {
        "status": "passed",
        "dataset": DATASET,
        "revision": REVISION,
        "loaded_splits": list(ALLOWED_SPLITS),
        "test_split_requested": False,
        "languages": {},
        "audio_contract": {"sample_rate_hz": SAMPLE_RATE, "channels": 1, "encoding": "PCM_S16LE_WAV"},
        "training_started": False,
        "audio_or_transcripts_uploaded": False,
    }
    for language, config in LANGUAGES.items():
        report["languages"][language] = {}
        for split, limit in (("train", max_train_rows), ("validation", max_validation_rows)):
            if split not in ALLOWED_SPLITS:
                raise AssertionError("internal split allowlist violation")
            dataset = load_dataset(DATASET, name=config, split=split, revision=REVISION, streaming=True)
            count = 0
            seconds = 0.0
            hashes: set[str] = set()
            for index, row in enumerate(dataset):
                if index >= limit:
                    break
                transcript = " ".join(str(row.get("transcription") or "").split())
                if not transcript:
                    raise ValueError(f"{language}/{split}/{index}: empty transcription")
                wav_bytes, duration = pcm16_wav(row.get("audio"))
                with wave.open(io.BytesIO(wav_bytes), "rb") as check:
                    if (check.getnchannels(), check.getsampwidth(), check.getframerate()) != (1, 2, SAMPLE_RATE):
                        raise ValueError(f"{language}/{split}/{index}: bad PCM16 WAV header")
                digest = hashlib.sha256(wav_bytes).hexdigest()
                if digest in hashes:
                    raise ValueError(f"{language}/{split}: duplicate waveform in capped smoke sample")
                hashes.add(digest)
                count += 1
                seconds += duration
            if count != limit:
                raise ValueError(f"{language}/{split}: expected {limit} rows, received {count}")
            report["languages"][language][split] = {
                "rows_decoded": count,
                "audio_seconds": round(seconds, 3),
            }
    report["total_rows_decoded"] = sum(
        record[split]["rows_decoded"]
        for record in report["languages"].values()
        for split in ALLOWED_SPLITS
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-train-rows", type=int, default=2)
    parser.add_argument("--max-validation-rows", type=int, default=1)
    parser.add_argument("--summary-json", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.max_train_rows, args.max_validation_rows)
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
