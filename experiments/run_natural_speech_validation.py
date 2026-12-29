#!/usr/bin/env python3
"""Descriptive CPU ASR pilot on eQOURSE spontaneous conversational Indic speech.

This is deliberately separate from FLEURS and does not claim speaker-disjoint
performance: the public pilot has one source recording per target language.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import run_fleurs_validation_four_language as fleurs
from sovereign_fast.transcribe import PRAVEGA_REV, load_pravega, transcribe_one

DATASET_ID = "eQOURSE/multilingual-speech"
DATASET_REVISION = "68de945ebf85bf150419a895a3ee9653d9372020"
DATASET_AUDIO_REVISION = "ce601c80f7061172080ebebe4713697c563cf2d1"
TARGET_LANGUAGES = ("assamese", "bengali", "hindi", "odia")
DISPLAY_TO_LANGUAGE = {
    "Assamese": "assamese",
    "Bengali": "bengali",
    "Hindi": "hindi",
    "Odia": "odia",
}
AUDIO_FILES = {language: f"audio/{display}.wav" for display, language in DISPLAY_TO_LANGUAGE.items()}
SAMPLE_RATE = 16_000
LATIN_WORD = re.compile(r"[A-Za-z]")


def _read_metadata(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON metadata at line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Metadata line {line_number} is not an object")
            rows.append(row)
    return rows


def _load_audio(path: Path):
    import numpy as np
    import soundfile as sf

    audio, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Audio is empty or non-finite: {path.name}")
    mono = audio.mean(axis=1).astype(np.float32, copy=False)
    file_digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            file_digest.update(chunk)
    return mono, int(sample_rate), file_digest.hexdigest(), int(audio.shape[1])


def _resample_16k(audio, sample_rate: int):
    import numpy as np
    from scipy.signal import resample_poly

    audio = np.asarray(audio, dtype=np.float32)
    if sample_rate <= 0:
        raise ValueError(f"Invalid sample rate: {sample_rate}")
    if sample_rate != SAMPLE_RATE:
        divisor = math.gcd(sample_rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // divisor, sample_rate // divisor)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Resampled segment is not finite mono audio")
    return audio


def prepare_segments(metadata_path: Path, audio_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Validate metadata, crop each target-language utterance, and standardize PCM."""
    rows = _read_metadata(metadata_path)
    audio_cache: dict[str, tuple[Any, int, str, int]] = {}
    samples: dict[str, list[dict[str, Any]]] = {language: [] for language in TARGET_LANGUAGES}
    counters = defaultdict(int)
    speaker_counts: dict[str, set[str]] = defaultdict(set)
    recording_counts: dict[str, set[str]] = defaultdict(set)
    duration_totals = defaultdict(float)
    codeswitch_counts = defaultdict(int)

    for row in rows:
        display_language = str(row.get("language", ""))
        language = DISPLAY_TO_LANGUAGE.get(display_language)
        if language is None:
            continue
        counters[f"{language}_metadata_rows"] += 1
        try:
            start = float(row["start_seconds"])
            end = float(row["end_seconds"])
            transcript = str(row["transcript"]).strip()
            audio_rel = str(row["audio_file"])
            segment_id = str(row["segment_id"])
            recording_id = str(row["recording_id"])
        except (KeyError, TypeError, ValueError):
            counters[f"{language}_invalid_rows"] += 1
            continue
        if not transcript or not segment_id or not recording_id or not (0 <= start < end):
            counters[f"{language}_invalid_rows"] += 1
            continue
        if audio_rel != AUDIO_FILES[language]:
            raise ValueError(f"Unexpected audio path for {language}: {audio_rel}")
        if audio_rel not in audio_cache:
            audio_cache[audio_rel] = _load_audio(audio_dir / Path(audio_rel))
        source, source_rate, file_sha256, channels = audio_cache[audio_rel]
        start_index = int(round(start * source_rate))
        end_index = int(round(end * source_rate))
        if start_index < 0 or end_index > len(source) or end_index <= start_index:
            counters[f"{language}_invalid_rows"] += 1
            continue
        if abs((end - start) - float(row.get("duration_seconds", end - start))) > 0.25:
            counters[f"{language}_duration_mismatch"] += 1
        pcm = _resample_16k(source[start_index:end_index], source_rate)
        audio_seconds = len(pcm) / SAMPLE_RATE
        segment_sha256 = hashlib.sha256(pcm.tobytes()).hexdigest()
        speaker_id = str(row.get("speaker_id") or "")
        speaker_counts[language].add(speaker_id) if speaker_id else None
        recording_counts[language].add(recording_id)
        duration_totals[language] += audio_seconds
        has_latin_script = bool(LATIN_WORD.search(transcript))
        if has_latin_script:
            codeswitch_counts[language] += 1
        samples[language].append({
            "segment_id": segment_id,
            "recording_id": recording_id,
            "speaker_id": speaker_id,  # in-memory only; never written to result artifacts
            "transcript": transcript,
            "audio": pcm,
            "audio_seconds": audio_seconds,
            "audio_sha256": segment_sha256,
            "source_audio_sha256": file_sha256,
            "source_sample_rate": source_rate,
            "source_channels": channels,
            "reference_has_latin_script": has_latin_script,
        })
        counters[f"{language}_valid_segments"] += 1

    missing = [language for language in TARGET_LANGUAGES if not samples[language]]
    if missing:
        raise ValueError(f"eQOURSE has no usable target segments for: {missing}")
    manifest = {
        "dataset_id": DATASET_ID,
        "metadata_revision": DATASET_REVISION,
        "audio_revision": DATASET_AUDIO_REVISION,
        "license": "CC-BY-4.0",
        "split": "public metadata.jsonl; no train/dev/test split is declared",
        "metadata_rows": len(rows),
        "target_language_stats": {
            language: {
                "segments": len(samples[language]),
                "speaker_groups_in_memory": len(speaker_counts[language]),
                "recording_groups": len(recording_counts[language]),
                "total_audio_seconds": duration_totals[language],
                "reference_segments_with_latin_script": codeswitch_counts[language],
                "invalid_rows_skipped": counters[f"{language}_invalid_rows"],
                "duration_mismatches": counters[f"{language}_duration_mismatch"],
                "source_audio_sha256": sorted({
                    row["source_audio_sha256"] for row in samples[language]
                }),
                "source_sample_rates": sorted({
                    row["source_sample_rate"] for row in samples[language]
                }),
                "source_channel_counts": sorted({
                    row["source_channels"] for row in samples[language]
                }),
            }
            for language in TARGET_LANGUAGES
        },
        "privacy_note": (
            "No speaker demographics, speaker IDs, source transcripts, or ASR hypotheses "
            "are written to benchmark artifacts."
        ),
        "uncertainty_note": (
            "One conversation recording per language in this release; descriptive results only. "
            "No speaker-cluster confidence intervals or speaker-disjoint claim."
        ),
    }
    return samples, manifest


def _prediction_row(model_name: str, language: str, sample: dict[str, Any], hypothesis: str,
                    elapsed: float) -> dict[str, Any]:
    counts = fleurs.score_pair(sample["transcript"], hypothesis)
    return {
        "model": model_name,
        "language": language,
        # Aggregator compatibility only; this remains a segment key, not a speaker cluster.
        "sentence_group_id": sample["segment_id"],
        "segment_id": sample["segment_id"],
        "recording_id": sample["recording_id"],
        "audio_sha256": sample["audio_sha256"],
        "source_audio_sha256": sample["source_audio_sha256"],
        "reference_has_latin_script": sample["reference_has_latin_script"],
        **counts,
        "latency_seconds": elapsed,
        "audio_seconds": sample["audio_seconds"],
    }


def _error_rates(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"segments": 0, "WER": None, "CER": None}
    wer_errors = sum(row["wer_errors"] for row in rows)
    wer_units = sum(row["wer_units"] for row in rows)
    cer_errors = sum(row["cer_errors"] for row in rows)
    cer_units = sum(row["cer_units"] for row in rows)
    return {
        "segments": len(rows),
        "WER": wer_errors / wer_units if wer_units else None,
        "CER": cer_errors / cer_units if cer_units else None,
    }


def aggregate_natural(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Descriptive aggregate; count segments, not speaker/sentence clusters."""
    result = fleurs.aggregate(rows)
    for stats in result["per_language"].values():
        stats["segments"] = stats.pop("sentence_groups")
    result["reference_script_slices"] = {
        "latin_script_present": _error_rates([
            row for row in rows if row["reference_has_latin_script"]
        ]),
        "no_latin_script_detected": _error_rates([
            row for row in rows if not row["reference_has_latin_script"]
        ]),
    }
    result["per_language_reference_script_slices"] = {}
    for language in sorted({row["language"] for row in rows}):
        language_rows = [row for row in rows if row["language"] == language]
        result["per_language_reference_script_slices"][language] = {
            "latin_script_present": _error_rates([
                row for row in language_rows if row["reference_has_latin_script"]
            ]),
            "no_latin_script_detected": _error_rates([
                row for row in language_rows if not row["reference_has_latin_script"]
            ]),
        }
    return result


def run_natural_pilot(samples_by_language: dict[str, list[dict[str, Any]]],
                      output_dir: Path, models: list[str], *, threads: int = 4,
                      offline: bool = False) -> dict[str, Any]:
    allowed = {
        "pravega_beam", "indicconformer_int8_ctc", "indicconformer_int8_rnnt",
        "sravaani15_gguf_q8",
    }
    if not models or len(set(models)) != len(models) or set(models) - allowed:
        raise ValueError(f"models must be a unique non-empty subset of {sorted(allowed)}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    scored: dict[str, list[dict[str, Any]]] = {name: [] for name in models}
    model_load_seconds: dict[str, Any] = {}
    prediction_path = output_dir / "prediction_metrics.jsonl"

    with prediction_path.open("w", encoding="utf-8") as handle:
        for name in models:
            if name == "pravega_beam":
                for language in TARGET_LANGUAGES:
                    started = time.perf_counter()
                    model, _ = load_pravega(language, "beam", threads, offline)
                    model_load_seconds.setdefault(name, {})[language] = time.perf_counter() - started
                    route = {"backend": "pravega", "decoder": "beam", "language": language}
                    try:
                        for sample in samples_by_language[language]:
                            hypothesis, elapsed, _ = transcribe_one(
                                model, route, sample["audio"], sample["audio_seconds"]
                            )
                            row = _prediction_row(name, language, sample, hypothesis, elapsed)
                            scored[name].append(row)
                            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    finally:
                        del model
                continue

            started = time.perf_counter()
            if name in {"indicconformer_int8_ctc", "indicconformer_int8_rnnt"}:
                model = fleurs._load_indicconformer_int8(offline)
                model_load_seconds[name] = {"all_languages": time.perf_counter() - started}
                decoding = "ctc" if name.endswith("_ctc") else "rnnt"
                try:
                    for language in TARGET_LANGUAGES:
                        for sample in samples_by_language[language]:
                            hypothesis, elapsed = fleurs._transcribe_indicconformer_int8(
                                model, sample["audio"], language, decoding
                            )
                            row = _prediction_row(name, language, sample, hypothesis, elapsed)
                            scored[name].append(row)
                            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                finally:
                    del model
                continue

            model_pack = fleurs._load_sravaani15_gguf(offline, threads)
            model_load_seconds[name] = {"all_languages": time.perf_counter() - started}
            try:
                for language in TARGET_LANGUAGES:
                    for sample in samples_by_language[language]:
                        hypothesis, elapsed = fleurs._transcribe_sravaani15_gguf(
                            model_pack, sample["audio"]
                        )
                        row = _prediction_row(name, language, sample, hypothesis, elapsed)
                        scored[name].append(row)
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            finally:
                model_pack["session"].close()
                model_pack["model"].close()

    summary = {
        "status": "completed",
        "protocol": "SOVEREIGN eQOURSE natural conversational speech descriptive CPU pilot",
        "dataset": {
            "id": DATASET_ID,
            "metadata_revision": DATASET_REVISION,
            "audio_revision": DATASET_AUDIO_REVISION,
            "license": "CC-BY-4.0",
            "languages": list(TARGET_LANGUAGES),
            "split": "no declared train/dev/test split",
        },
        "models": models,
        "model_revisions": {
            "pravega_beam": PRAVEGA_REV,
            "indicconformer_int8": fleurs.MODEL_INDICCONFORMER_REVISION,
            "sravaani15_gguf_q8": fleurs.MODEL_SRAVAANI15_GGUF_REVISION,
        },
        "metrics": {name: aggregate_natural(rows) for name, rows in scored.items()},
        "dataset_language_stats": {
            language: {
                "segments": len(samples_by_language[language]),
                "speakers_in_memory": len({
                    row["speaker_id"] for row in samples_by_language[language] if row["speaker_id"]
                }),
                "recordings": len({
                    row["recording_id"] for row in samples_by_language[language]
                }),
                "reference_segments_with_latin_script": sum(
                    row["reference_has_latin_script"] for row in samples_by_language[language]
                ),
            }
            for language in TARGET_LANGUAGES
        },
        "model_load_seconds": model_load_seconds,
        "limitations": [
            "This release contains a single source recording per target language.",
            "Results are descriptive; no speaker-cluster bootstrap confidence interval is reported.",
            "Latin-script presence is a coarse reference-text heuristic, not a verified token-level language-switch annotation; this is a small conversational smoke test, not a representative code-switch benchmark.",
            "Do not pool these numbers with FLEURS read-speech results.",
            "No model training or tuning is performed on these evaluation clips.",
        ],
        "artifact_policy": (
            "Prediction artifacts contain error counts and hashes only; no source transcripts, "
            "hypotheses, speaker demographics or raw audio."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--models", nargs="+",
        choices=("pravega_beam", "indicconformer_int8_ctc", "indicconformer_int8_rnnt", "sravaani15_gguf_q8"),
        default=("pravega_beam", "indicconformer_int8_rnnt", "sravaani15_gguf_q8"),
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.threads <= 64:
        raise SystemExit("--threads must be between 1 and 64")

    from huggingface_hub import hf_hub_download

    metadata_path = Path(hf_hub_download(
        repo_id=DATASET_ID, filename="metadata.jsonl",
        repo_type="dataset", revision=DATASET_REVISION,
        local_files_only=args.offline,
    ))
    audio_dir = args.out_dir / "_source_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for relative in AUDIO_FILES.values():
        hf_hub_download(
            repo_id=DATASET_ID, filename=relative,
            repo_type="dataset", revision=DATASET_AUDIO_REVISION,
            local_files_only=args.offline, local_dir=audio_dir,
        )
    samples, manifest = prepare_segments(metadata_path, audio_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    result = run_natural_pilot(
        samples, args.out_dir / "metrics", args.models,
        threads=args.threads, offline=args.offline,
    )
    print(json.dumps({
        "status": result["status"],
        "models": result["models"],
        "coverage": {
            language: len(samples[language]) for language in TARGET_LANGUAGES
        },
        "macro_WER": {
            name: value["macro_WER"] for name, value in result["metrics"].items()
        },
        "micro_WER": {
            name: value["micro_WER"] for name, value in result["metrics"].items()
        },
        "limitations": result["limitations"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
