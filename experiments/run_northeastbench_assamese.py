#!/usr/bin/env python3
"""Evaluate TinyASR on the public NortheastBench-Speech Assamese test config.

This is a frozen external test split from MWirelabs/NE-MultiSpeech. It is
Assamese-only; the source metadata does not expose speaker IDs for the Vaani
subset, so this script makes no speaker-disjoint claim.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import statistics
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from sovereign_fast.transcribe import load_pravega, transcribe_one
from tinyasr_runtime import load_tinyasr_pack, tinyasr_pack_for_language

DATASET_ID = "MWirelabs/northeastbench-speech"
DATASET_REVISION = "8cd644834210fe0ee822a284e7dfe6f81ac9b0f8"
DATASET_CONFIG = "Assamese"
DATASET_SPLIT = "test"
DATASET_LICENSE = "CC-BY-4.0"
DATASET_CITATION = (
    "Nyalang and Borah (2026), NE-MultiSpeech: A Multilingual Speech Corpus "
    "and ASR Benchmark for Northeast Indian Languages, EMNLP 2026, "
    "https://aclanthology.org/2026.emnlp-main.2471/"
)


def normalize_reference_text(value: str) -> str:
    """Apply NortheastBench's documented marker/punctuation normalization."""
    text = str(value or "").casefold()
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\{[^}]*\}", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = unicodedata.normalize("NFC", text)
    chars = []
    for char in text:
        category = unicodedata.category(char)
        chars.append(char if category[0] in {"L", "N", "M"} or char.isspace() else " ")
    return " ".join("".join(chars).split())


def edit_distance(left: list[str], right: list[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (a != b),
            ))
        previous = current
    return previous[-1]


def score_pair(reference: str, hypothesis: str) -> dict[str, int]:
    ref = normalize_reference_text(reference)
    hyp = normalize_reference_text(hypothesis)
    ref_words, hyp_words = ref.split(), hyp.split()
    return {
        "wer_errors": edit_distance(ref_words, hyp_words),
        "wer_units": len(ref_words),
        "cer_errors": edit_distance(list(ref), list(hyp)),
        "cer_units": len(ref),
    }


def _audio_array(audio_value: Any) -> tuple[np.ndarray, int]:
    """Decode a Datasets Audio feature across supported materialized forms."""
    if isinstance(audio_value, dict):
        sample_rate = int(audio_value.get("sampling_rate") or audio_value.get("sample_rate") or 0)
        if audio_value.get("array") is not None:
            array = np.asarray(audio_value["array"], dtype=np.float32)
        elif audio_value.get("bytes") is not None:
            array, sample_rate = sf.read(
                io.BytesIO(audio_value["bytes"]), dtype="float32", always_2d=False
            )
            array = np.asarray(array, dtype=np.float32)
        elif audio_value.get("path"):
            array, sample_rate = sf.read(
                str(audio_value["path"]), dtype="float32", always_2d=False
            )
            array = np.asarray(array, dtype=np.float32)
        else:
            raise ValueError("Audio feature has neither array, bytes nor path")
    else:
        raise TypeError(f"Unexpected audio feature value: {type(audio_value)!r}")

    if sample_rate <= 0:
        raise ValueError("Audio feature omitted its sample rate")
    if array.ndim == 2:
        # SoundFile can return [samples, channels]; Datasets audio arrays are normally 1-D.
        if array.shape[0] <= 8 and array.shape[1] > array.shape[0]:
            array = array.T
        array = array.mean(axis=1)
    if array.ndim != 1 or array.size == 0 or not np.isfinite(array).all():
        raise ValueError("Audio must be finite, non-empty mono-compatible PCM")

    if sample_rate != 16000:
        divisor = math.gcd(sample_rate, 16000)
        array = resample_poly(
            array, 16000 // divisor, sample_rate // divisor
        ).astype(np.float32, copy=False)
    return np.ascontiguousarray(array, dtype=np.float32), 16000


def _prepare_rows(dataset) -> tuple[list[dict[str, Any]], dict[str, int], str]:
    rows: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    fingerprint = hashlib.sha256()
    for index, item in enumerate(dataset):
        transcript = str(item.get("transcript") or "")
        audio, sample_rate = _audio_array(item["audio"])
        if not transcript.strip():
            raise ValueError(f"Empty Assamese reference at test row {index}")
        duration = len(audio) / sample_rate
        if not 0 < duration <= 1804:
            raise ValueError(f"Unreasonable audio duration at row {index}: {duration}")
        audio_hash = hashlib.sha256(audio.tobytes()).digest()
        reference_hash = hashlib.sha256(transcript.encode("utf-8")).digest()
        fingerprint.update(index.to_bytes(8, "little"))
        fingerprint.update(audio_hash)
        fingerprint.update(reference_hash)
        source = str(item.get("source") or "unspecified")
        source_counts[source] = source_counts.get(source, 0) + 1
        rows.append({
            "row_index": index,
            "audio": audio,
            "transcript": transcript,
            "duration_seconds": duration,
            "source": source,
            "audio_sha256": audio_hash.hex(),
        })
    return rows, source_counts, fingerprint.hexdigest()


def _load_dataset():
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install datasets before running NortheastBench: pip install 'datasets>=3,<5'"
        ) from exc
    dataset = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=DATASET_SPLIT,
        revision=DATASET_REVISION,
        token=False,
    )
    # Force a stable decoded audio representation; the dataset viewer publishes decode=false.
    dataset = dataset.cast_column("audio", Audio(decode=False))
    return dataset


def _run_pravega(rows, threads: int):
    started = time.perf_counter()
    model, model_path = load_pravega("assamese", "beam", threads, offline=False)
    load_seconds = time.perf_counter() - started
    route = {"backend": "pravega", "decoder": "beam", "language": "assamese"}
    scored = []
    try:
        for row in rows:
            hypothesis, elapsed, _ = transcribe_one(
                model, route, row["audio"], row["duration_seconds"]
            )
            scores = score_pair(row["transcript"], hypothesis)
            scored.append({
                **scores,
                "latency_seconds": elapsed,
                "rtf": elapsed / row["duration_seconds"],
            })
    finally:
        del model
    return scored, load_seconds, str(model_path)


def _run_tinyasr(rows, threads: int):
    route = tinyasr_pack_for_language("assamese")
    started = time.perf_counter()
    runner = load_tinyasr_pack(
        route["pack"], threads=threads, beam=4, offline=False
    )
    load_seconds = time.perf_counter() - started
    scored = []
    try:
        for row in rows:
            hypothesis, elapsed = runner.transcribe(row["audio"], route["language_code"])
            scores = score_pair(row["transcript"], hypothesis)
            scored.append({
                **scores,
                "latency_seconds": elapsed,
                "rtf": elapsed / row["duration_seconds"],
            })
        assets = dict(runner.asset_hashes)
    finally:
        runner.close()
    return scored, load_seconds, assets


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    wer_errors = sum(row["wer_errors"] for row in rows)
    wer_units = sum(row["wer_units"] for row in rows)
    cer_errors = sum(row["cer_errors"] for row in rows)
    cer_units = sum(row["cer_units"] for row in rows)
    return {
        "utterances": len(rows),
        "wer_errors": wer_errors,
        "wer_units": wer_units,
        "WER": wer_errors / wer_units if wer_units else None,
        "cer_errors": cer_errors,
        "cer_units": cer_units,
        "CER": cer_errors / cer_units if cer_units else None,
        "mean_latency_seconds": statistics.mean(row["latency_seconds"] for row in rows),
        "mean_RTF": statistics.mean(row["rtf"] for row in rows),
    }


def run_benchmark(out_dir: Path, threads: int = 4) -> dict[str, Any]:
    if not 1 <= int(threads) <= 64:
        raise ValueError("threads must be between 1 and 64")
    dataset = _load_dataset()
    rows, sources, fingerprint = _prepare_rows(dataset)
    if len(rows) != 1000:
        raise ValueError(
            f"Expected the pinned Assamese test config to contain 1000 utterances, got {len(rows)}"
        )

    pravega_rows, pravega_load_seconds, _ = _run_pravega(rows, threads)
    tiny_rows, tiny_load_seconds, tiny_assets = _run_tinyasr(rows, threads)
    pravega = aggregate(pravega_rows)
    tiny = aggregate(tiny_rows)

    summary = {
        "status": "completed",
        "task": "independent held-out Assamese speech test",
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "config": DATASET_CONFIG,
            "split": DATASET_SPLIT,
            "license": DATASET_LICENSE,
            "citation": DATASET_CITATION,
            "utterances": len(rows),
            "source_counts": sources,
            "dataset_audio_reference_fingerprint_sha256": fingerprint,
            "speaker_ids_available_in_test_metadata": False,
            "speaker_disjoint_claim": (
                "not independently verifiable from test metadata; dataset card says Vaani's native test split is used"
            ),
        },
        "models": ["pravega_beam", "tinyasr_int4"],
        "metrics": {
            "pravega_beam": pravega,
            "tinyasr_int4": tiny,
        },
        "comparison": {
            "micro_WER_gain_percentage_points": (pravega["WER"] - tiny["WER"]) * 100,
            "micro_CER_gain_percentage_points": (pravega["CER"] - tiny["CER"]) * 100,
            "mean_latency_speedup_ratio": (
                pravega["mean_latency_seconds"] / tiny["mean_latency_seconds"]
            ),
            "mean_RTF_speedup_ratio": pravega["mean_RTF"] / tiny["mean_RTF"],
        },
        "model_load_seconds": {
            "pravega_beam": pravega_load_seconds,
            "tinyasr_int4": tiny_load_seconds,
        },
        "model_runtime_assets": {"tinyasr_int4": tiny_assets},
        "protocol": {
            "device": "CPU",
            "threads": threads,
            "decoder": "Pravega full-context beam; TinyASR full-context second pass beam=4",
            "audio": "same dataset rows, decoded to mono-compatible float32 16 kHz",
            "normalization": "dataset-card noise/bracket marker removal, lowercasing, punctuation and whitespace normalization",
            "publisher_fleurs_test_accessed": False,
            "hypotheses_or_audio_uploaded": False,
        },
        "limitations": [
            "Only Assamese is tested here; this dataset has separate test configs for eight languages but only Assamese overlaps SOVEREIGN's TinyASR four-language evaluation subset.",
            "This is an evaluation-only test split; no optimizer updates or fine-tuning are performed.",
            "Test metadata has no speaker IDs. The dataset card says the Vaani native test split is used, but speaker separation cannot be independently verified from the exposed test rows.",
            "Vaani test utterances are an independent source/domain from FLEURS but are not conversational turn-taking recordings.",
            "Do not pool with FLEURS metrics because dataset sources, text style and normalization differ.",
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    summary = run_benchmark(args.out_dir, threads=args.threads)
    print(json.dumps({
        "status": summary["status"],
        "utterances": summary["dataset"]["utterances"],
        "source_counts": summary["dataset"]["source_counts"],
        "micro_WER_gain_percentage_points": summary["comparison"]["micro_WER_gain_percentage_points"],
        "micro_CER_gain_percentage_points": summary["comparison"]["micro_CER_gain_percentage_points"],
        "mean_latency_speedup_ratio": summary["comparison"]["mean_latency_speedup_ratio"],
        "speaker_disjoint_claim": summary["dataset"]["speaker_disjoint_claim"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
