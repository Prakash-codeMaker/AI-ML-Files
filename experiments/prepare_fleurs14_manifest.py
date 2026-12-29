#!/usr/bin/env python3
"""Materialize a bounded FLEURS 14-language train/validation subset for NeMo.

The tool deliberately cannot read the publisher test split. It writes local
WAV files plus NeMo-compatible JSONL manifests containing a language key for
the multilingual tokenizer. Full transcripts/audio are never logged or
uploaded by the companion smoke workflow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from fleurs14_manifest_contract import (
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_REVISION,
    FLEURS14_CONFIGS,
    language_key,
    validate_row,
    validate_split,
)


def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return cleaned[:100] or "sample"


def _audio_16k(audio: dict) -> np.ndarray:
    samples = np.asarray(audio["array"], dtype=np.float32)
    if samples.ndim == 2:
        if samples.shape[0] <= 8:
            samples = samples.mean(axis=0)
        else:
            samples = samples.mean(axis=1)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Decoded audio must be a non-empty mono waveform")
    source_rate = int(audio["sampling_rate"])
    if source_rate != 16000:
        import math
        divisor = math.gcd(source_rate, 16000)
        samples = resample_poly(samples, 16000 // divisor, source_rate // divisor).astype(np.float32)
    if not np.isfinite(samples).all():
        raise ValueError("Decoded audio contains non-finite samples")
    return np.clip(samples, -1.0, 1.0)


def materialize(
    *,
    split: str,
    max_examples_per_language: int,
    output_root: Path,
) -> dict:
    split = validate_split(split)
    if isinstance(max_examples_per_language, bool) or not 1 <= max_examples_per_language <= 10000:
        raise ValueError("max_examples_per_language must be in [1, 10000]")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install datasets before materializing FLEURS") from exc

    output_root = output_root.expanduser().resolve()
    audio_root = output_root / "audio" / split
    manifest_root = output_root / "manifests" / split
    audio_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)

    report = {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": DATASET_LICENSE,
        "split": split,
        "max_examples_per_language": max_examples_per_language,
        "publisher_test_split_accessed": False,
        "languages": {},
    }

    for config_name, lang in FLEURS14_CONFIGS.items():
        dataset = load_dataset(
            DATASET_ID,
            config_name,
            split=split,
            streaming=True,
            revision=DATASET_REVISION,
        )
        language_audio = audio_root / lang
        language_audio.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_root / f"{lang}.jsonl"
        count = 0
        seconds = 0.0
        seen_hashes: set[str] = set()

        with manifest_path.open("w", encoding="utf-8") as manifest:
            for row in dataset:
                checked = validate_row(row, config_name, split)
                waveform = _audio_16k(row["audio"])
                duration = len(waveform) / 16000.0
                if not (0.2 <= duration <= 30.0):
                    continue
                wav_path = language_audio / f"{_safe_id(checked['sample_id'])}.wav"
                sf.write(wav_path, waveform, 16000, subtype="PCM_16")
                audio_sha = hashlib.sha256(wav_path.read_bytes()).hexdigest()
                if audio_sha in seen_hashes:
                    wav_path.unlink(missing_ok=True)
                    continue
                seen_hashes.add(audio_sha)
                item = {
                    "audio_filepath": str(wav_path),
                    "duration": round(duration, 6),
                    "text": checked["text"],
                    "lang": lang,
                    "id": checked["sample_id"],
                    "audio_sha256": audio_sha,
                    "dataset": DATASET_ID,
                    "dataset_revision": DATASET_REVISION,
                    "source_split": split,
                    "license": DATASET_LICENSE,
                }
                manifest.write(json.dumps(item, ensure_ascii=False) + "\n")
                count += 1
                seconds += duration
                if count >= max_examples_per_language:
                    break

        if count == 0:
            raise RuntimeError(f"No valid FLEURS rows materialized for {config_name}")
        report["languages"][lang] = {
            "config": config_name,
            "examples": count,
            "audio_hours": round(seconds / 3600.0, 6),
            "manifest": str(manifest_path),
            "unique_audio_hashes": len(seen_hashes),
            "nemo_language_key": language_key(config_name),
        }

    report["total_examples"] = sum(x["examples"] for x in report["languages"].values())
    report["total_audio_hours"] = round(
        sum(x["audio_hours"] for x in report["languages"].values()), 6
    )
    report["nemo_manifest_contract"] = "audio_filepath,duration,text,lang"
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--max-examples-per-language", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    args = parser.parse_args()

    report = materialize(
        split=args.split,
        max_examples_per_language=args.max_examples_per_language,
        output_root=args.output_root,
    )
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "dataset": report["dataset"],
        "revision": report["revision"],
        "split": report["split"],
        "languages": {
            lang: {"examples": v["examples"], "audio_hours": v["audio_hours"]}
            for lang, v in report["languages"].items()
        },
        "total_examples": report["total_examples"],
        "total_audio_hours": report["total_audio_hours"],
        "publisher_test_split_accessed": False,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
