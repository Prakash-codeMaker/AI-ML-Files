#!/usr/bin/env python3
"""Matched SOVEREIGN vs Pravega CPU benchmark on the untouched FLEURS test split.

The official FLEURS protocol states that train speakers differ from dev/test
speakers. This script reads only the test split, never train or validation.
Only aggregate metrics are written. No audio, transcript, hypothesis, path,
sample identifier or speaker identifier is exported.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import psutil

DATASET_ID = "google/fleurs"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LANGUAGES = {
    "as": ("assamese", "as_in"),
    "bn": ("bengali", "bn_in"),
    "or": ("odia", "or_in"),
}
MODEL_ID = "dheeyantra/pravega-streaming-asr-v1"
MODEL_REVISION = "5c3ef886ca037b9b5d0df62348796ce2dcdca69c"
TINYASR_RUNTIME_COMMIT = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
TINYASR_MODEL_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
THREADS = 2
BEAM = 4
SAMPLE_RATE = 16_000


def normalize_text(value: str) -> str:
    text = unicodedata.normalize("NFC", str(value or "")).casefold()
    chars = []
    for char in text:
        category = unicodedata.category(char)
        chars.append(char if category[0] in {"L", "N", "M"} or char.isspace() else " ")
    return " ".join("".join(chars).split())


def edit_distance(left: list[Any], right: list[Any]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, x in enumerate(left, 1):
        current = [i]
        for j, y in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (x != y),
            ))
        previous = current
    return previous[-1]


class PeakRSS:
    def __init__(self) -> None:
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop_event.wait(0.05):
            try:
                self.peak = max(self.peak, self.process.memory_info().rss)
            except psutil.Error:
                return

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=1)
        try:
            self.peak = max(self.peak, self.process.memory_info().rss)
        except psutil.Error:
            pass


def percentile(values: list[float], quantile: float) -> float:
    return float(np.quantile(np.asarray(values, dtype=np.float64), quantile))


def host_cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def load_test_samples(max_examples_per_language: int = 0) -> dict[str, list[dict[str, Any]]]:
    """Load only publisher TEST. Zero means consume the complete split."""
    from datasets import load_dataset

    if max_examples_per_language < 0:
        raise ValueError("--max-examples-per-language cannot be negative")
    samples: dict[str, list[dict[str, Any]]] = {}
    for code, (language_name, config) in LANGUAGES.items():
        dataset = load_dataset(
            DATASET_ID,
            name=config,
            split="test",
            revision=DATASET_REVISION,
            streaming=True,
        )
        rows: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        for row in dataset:
            audio = row.get("audio")
            if not isinstance(audio, dict):
                raise ValueError(f"{config}: missing decoded audio mapping")
            source_rate = int(audio.get("sampling_rate") or 0)
            if source_rate != SAMPLE_RATE:
                raise ValueError(f"{config}: expected {SAMPLE_RATE} Hz, received {source_rate}")
            waveform = np.asarray(audio.get("array"), dtype=np.float32)
            if waveform.ndim == 2:
                waveform = waveform.mean(axis=0 if waveform.shape[0] <= 8 and waveform.shape[1] > waveform.shape[0] else 1)
            if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
                raise ValueError(f"{config}: invalid waveform")
            waveform = np.ascontiguousarray(np.clip(waveform, -1.0, 1.0), dtype=np.float32)
            reference = " ".join(str(row.get("transcription") or "").split())
            if not reference:
                raise ValueError(f"{config}: empty reference transcription")
            audio_hash = hashlib.sha256(waveform.tobytes()).hexdigest()
            if audio_hash in seen_hashes:
                raise ValueError(f"{config}: duplicate audio hash in FLEURS test split")
            seen_hashes.add(audio_hash)
            speaker_id = row.get("speaker_id")
            rows.append({
                "audio": waveform,
                "reference": reference,
                "duration": float(waveform.size / SAMPLE_RATE),
                "audio_sha256": audio_hash,
                "speaker_id": str(speaker_id) if speaker_id is not None else None,
            })
            if max_examples_per_language and len(rows) >= max_examples_per_language:
                break
        if not rows:
            raise RuntimeError(f"{config}: no rows were returned from publisher TEST")
        if max_examples_per_language and len(rows) != max_examples_per_language:
            raise RuntimeError(
                f"{config}: requested {max_examples_per_language} TEST clips but only {len(rows)} were available"
            )
        samples[code] = rows
        print(f"Loaded {len(rows)} held-out {language_name} clips; audio remains in runner memory.", flush=True)
    return samples


def reference_counts(reference: str, hypothesis: str) -> dict[str, int]:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    ref_words = ref.split()
    hyp_words = hyp.split()
    return {
        "word_errors": edit_distance(ref_words, hyp_words),
        "reference_words": len(ref_words),
        "char_errors": edit_distance(list(ref), list(hyp)),
        "reference_characters": len(ref),
    }


def summarize_language(
    rows: list[dict[str, Any]],
    scores: list[dict[str, int]],
    latencies: list[float],
    rtf: list[float],
) -> dict[str, Any]:
    if len(rows) != len(scores):
        raise ValueError("score rows do not align with test samples")
    word_errors = sum(x["word_errors"] for x in scores)
    reference_words = sum(x["reference_words"] for x in scores)
    char_errors = sum(x["char_errors"] for x in scores)
    reference_characters = sum(x["reference_characters"] for x in scores)
    return {
        "examples": len(rows),
        "audio_seconds": round(sum(x["duration"] for x in rows), 3),
        "wer": word_errors / max(1, reference_words),
        "cer": char_errors / max(1, reference_characters),
        "median_latency_seconds_excluding_warmup": statistics.median(latencies) if latencies else None,
        "p90_latency_seconds_excluding_warmup": percentile(latencies, 0.90) if latencies else None,
        "mean_latency_seconds_excluding_warmup": statistics.mean(latencies) if latencies else None,
        "mean_real_time_factor_excluding_warmup": statistics.mean(rtf) if rtf else None,
        "speaker_id_field_present": all(x.get("speaker_id") is not None for x in rows),
        "unique_speaker_ids_in_test_if_exposed": (
            len({x["speaker_id"] for x in rows if x.get("speaker_id") is not None})
        ),
    }


def aggregate_metrics(samples: dict[str, list[dict[str, Any]]], results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    per_language = results
    wer = [per_language[lang]["wer"] for lang in LANGUAGES]
    cer = [per_language[lang]["cer"] for lang in LANGUAGES]
    total_word_errors = 0
    total_reference_words = 0
    total_char_errors = 0
    total_reference_characters = 0
    total_clips = 0
    total_audio_seconds = 0.0
    for language in LANGUAGES:
        for row in per_language[language]["_scores"]:
            total_word_errors += row["word_errors"]
            total_reference_words += row["reference_words"]
            total_char_errors += row["char_errors"]
            total_reference_characters += row["reference_characters"]
        total_clips += per_language[language]["examples"]
        total_audio_seconds += per_language[language]["audio_seconds"]
    return {
        "languages_completed": len(LANGUAGES),
        "clips_scored": total_clips,
        "audio_seconds": round(total_audio_seconds, 3),
        "macro_wer": statistics.mean(wer),
        "macro_cer": statistics.mean(cer),
        "micro_wer": total_word_errors / max(1, total_reference_words),
        "micro_cer": total_char_errors / max(1, total_reference_characters),
        "languages": {
            language: {k: v for k, v in metrics.items() if k != "_scores"}
            for language, metrics in per_language.items()
        },
    }


def paired_bootstrap(
    samples: dict[str, list[dict[str, Any]]],
    baseline_scores: dict[str, list[dict[str, int]]],
    candidate_scores: dict[str, list[dict[str, int]]],
    *,
    replicates: int = 2000,
    seed: int = 20270102,
) -> dict[str, Any]:
    """Paired, language-stratified utterance bootstrap; FLEURS card doesn't expose speaker IDs on every release."""
    rng = np.random.default_rng(seed)
    wer_delta: list[float] = []
    cer_delta: list[float] = []
    for _ in range(replicates):
        base_wer_by_language = []
        cand_wer_by_language = []
        base_cer_by_language = []
        cand_cer_by_language = []
        for language in LANGUAGES:
            size = len(samples[language])
            indices = rng.integers(0, size, size=size)
            base = [baseline_scores[language][int(i)] for i in indices]
            cand = [candidate_scores[language][int(i)] for i in indices]
            def rates(items: list[dict[str, int]]) -> tuple[float, float]:
                we = sum(x["word_errors"] for x in items)
                rw = sum(x["reference_words"] for x in items)
                ce = sum(x["char_errors"] for x in items)
                rc = sum(x["reference_characters"] for x in items)
                return we / max(1, rw), ce / max(1, rc)
            bwer, bcer = rates(base)
            cwer, ccer = rates(cand)
            base_wer_by_language.append(bwer)
            cand_wer_by_language.append(cwer)
            base_cer_by_language.append(bcer)
            cand_cer_by_language.append(ccer)
        wer_delta.append(100 * (statistics.mean(base_wer_by_language) - statistics.mean(cand_wer_by_language)))
        cer_delta.append(100 * (statistics.mean(base_cer_by_language) - statistics.mean(cand_cer_by_language)))

    def bounds(values: list[float]) -> dict[str, float]:
        values = sorted(values)
        return {
            "mean": statistics.mean(values),
            "lower_95": values[int(0.025 * (len(values) - 1))],
            "upper_95": values[int(0.975 * (len(values) - 1))],
        }
    return {
        "metric": "SOVEREIGN minus Pravega; positive values favour Pravega",
        "bootstrap_unit": "utterance, stratified by language, paired on identical FLEURS test clips",
        "replicates": replicates,
        "seed": seed,
        "macro_wer_improvement_pp": bounds(wer_delta),
        "macro_cer_improvement_pp": bounds(cer_delta),
    }


def run_sov(
    samples: dict[str, list[dict[str, Any]]],
    bundle: Path,
    *,
    threads: int,
) -> tuple[dict[str, Any], dict[str, list[dict[str, int]]], float, int]:
    sys.path.insert(0, str(bundle))
    from sovereign_fast.tinyasr_capi import TinyASRPack

    models = bundle / "models"
    model_compressed = models / "gu-bn-pa-si-or-as.tzf.gz"
    vad_compressed = models / "silero_vad.onnx.gz"
    model_path = models / "gu-bn-pa-si-or-as-benchmark.tzf"
    vad_path = models / "silero_vad-benchmark.onnx"
    for source, target in ((model_compressed, model_path), (vad_compressed, vad_path)):
        if not source.is_file():
            raise FileNotFoundError(source)
        if not target.is_file():
            with gzip.open(source, "rb") as inp, target.open("wb") as out:
                while chunk := inp.read(1024 * 1024):
                    out.write(chunk)
    library = bundle / "lib" / "libsovereign_tinyasr.so"
    output: dict[str, Any] = {}
    score_map: dict[str, list[dict[str, int]]] = {}
    load_started = time.perf_counter()
    with TinyASRPack(library, model_path, vad_path, threads=threads) as model:
        model_load = time.perf_counter() - load_started
        available = {str(x).lower() for x in model.languages}
        if not set(LANGUAGES).issubset(available):
            raise RuntimeError(f"SOVEREIGN pack does not load all target languages: {available}")
        with PeakRSS() as rss:
            for lang in LANGUAGES:
                rows = samples[lang]
                scores = []
                latencies = []
                rtfs = []
                for index, row in enumerate(rows):
                    started = time.perf_counter()
                    hypothesis = model.transcribe(row["audio"], lang, beam=4, chunk_samples=80_000)
                    elapsed = time.perf_counter() - started
                    if not isinstance(hypothesis, str):
                        raise RuntimeError("SOVEREIGN returned a non-text hypothesis")
                    scores.append(reference_counts(row["reference"], hypothesis))
                    if index > 0:
                        latencies.append(elapsed)
                        rtfs.append(elapsed / max(row["duration"], 1e-9))
                metrics = summarize_language(rows, scores, latencies, rtfs)
                metrics["_scores"] = scores
                output[lang] = metrics
                score_map[lang] = scores
        peak = rss.peak
    return aggregate_metrics(samples, output), score_map, model_load, peak


def run_pravega(
    samples: dict[str, list[dict[str, Any]]],
    model_root: Path,
    *,
    threads: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, list[dict[str, int]]], float, int, dict[str, Any]]:
    import torch

    torch.set_num_threads(threads)
    sys.path.insert(0, str(model_root))
    from pravega_asr import Recognizer

    output: dict[str, dict[str, Any]] = {}
    score_map: dict[str, list[dict[str, int]]] = {}
    load_started = time.perf_counter()
    recognizer = Recognizer(str(model_root), decoding="beam")
    model_load = time.perf_counter() - load_started

    with PeakRSS() as rss:
        for lang, (name, _) in LANGUAGES.items():
            rows = samples[lang]
            per_mode: dict[str, dict[str, Any]] = {}
            for mode in ("greedy", "beam"):
                scores = []
                latencies = []
                rtfs = []
                for index, row in enumerate(rows):
                    started = time.perf_counter()
                    hypothesis = recognizer.transcribe(
                        row["audio"],
                        lang,
                        decoding=mode,
                    )
                    elapsed = time.perf_counter() - started
                    if not isinstance(hypothesis, str):
                        raise RuntimeError(f"Pravega returned a non-text result for {lang}/{mode}")
                    scores.append(reference_counts(row["reference"], hypothesis))
                    if index > 0:
                        latencies.append(elapsed)
                        rtfs.append(elapsed / max(row["duration"], 1e-9))
                metrics = summarize_language(rows, scores, latencies, rtfs)
                metrics.pop("speaker_id_field_present", None)
                metrics.pop("unique_speaker_ids_in_test_if_exposed", None)
                per_mode[mode] = metrics
                if mode == "beam":
                    score_map[lang] = scores
            output[lang] = per_mode
        peak = rss.peak
    metadata = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "parameter_count": "298M inference parameters (publisher card)",
        "weights_and_language_model_license": "CC-BY-4.0",
        "inference_code_license": "Apache-2.0",
        "device": "CPU",
        "threads": threads,
        "input": "16 kHz mono float32",
        "language_id": "explicit language code",
        "modes": {
            "greedy": "full-context transducer greedy decoding",
            "beam": "full-context beam search with per-language n-gram LM",
        },
    }
    return output, score_map, model_load, peak, metadata


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.threads < 1 or args.threads > 32:
        raise ValueError("--threads must be in [1, 32]")
    if args.bootstrap_replicates < 100:
        raise ValueError("--bootstrap-replicates must be >=100")
    samples = load_test_samples(args.max_examples_per_language)
    bundle = args.native_bundle.resolve()
    model_root = args.pravega_model.resolve()

    sov_metrics, sov_scores, sov_load, sov_peak = run_sov(samples, bundle, threads=args.threads)
    del sov_metrics  # report summary is rebuilt after competitor evaluation
    pravega_metrics, pravega_scores, pravega_load, pravega_peak, pravega_meta = run_pravega(
        samples, model_root, threads=args.threads
    )
    bootstrap = paired_bootstrap(
        samples, sov_scores, pravega_scores, replicates=args.bootstrap_replicates
    )

    all_samples = [row for lang in LANGUAGES for row in samples[lang]]
    output = {
        "status": "passed",
        "benchmark": "SOVEREIGN vs Pravega on FLEURS held-out test",
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "license": "CC-BY-4.0",
            "split": "test",
            "languages": list(LANGUAGES),
            "test_split_accessed": True,
            "train_split_accessed": False,
            "validation_split_accessed": False,
            "speaker_protocol": (
                "FLEURS dataset card states train speakers differ from dev/test speakers. "
                "The benchmark uses publisher TEST only. The current HF feature schema does not "
                "guarantee an exposed speaker_id column, so uncertainty intervals resample paired utterances."
            ),
            "official_card": "https://huggingface.co/datasets/google/fleurs",
            "paper": "https://arxiv.org/abs/2205.12446",
        },
        "method": {
            "threads": args.threads,
            "warmup": "first clip per language excluded from latency summaries",
            "normalization": "Unicode NFC + casefold; retain letters, numbers and combining marks; remove punctuation/symbols; collapse whitespace",
            "wer_unit": "whitespace token",
            "cer_unit": "Unicode codepoint",
            "bootstrap": bootstrap,
            "no_training": True,
            "paid_api_used": False,
            "audio_or_transcripts_uploaded": False,
            "raw_audio_or_transcript_artifacts": False,
            "per_utterance_hypotheses_persisted": False,
            "promotion_eligible": False,
        },
        "host": {
            "os": platform.platform(),
            "architecture": platform.machine(),
            "cpu_model": host_cpu_model(),
            "logical_cpus": os.cpu_count(),
            "total_ram_bytes": psutil.virtual_memory().total,
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "systems": {
            "sovereign": {
                "model": "Upstream TinyASR INT4 packs currently used by SOVEREIGN runtime",
                "runtime_commit": TINYASR_RUNTIME_COMMIT,
                "model_revision": TINYASR_MODEL_REVISION,
                "decoder": "native CPU C API, beam=4",
                "model_load_seconds": round(sov_load, 3),
                "peak_process_rss_bytes": sov_peak,
                "metrics": sov_metrics,
            },
            "pravega": {
                "metadata": pravega_meta,
                "model_load_seconds": round(pravega_load, 3),
                "peak_process_rss_bytes": pravega_peak,
                "metrics": pravega_metrics,
            },
        },
        "aggregate": {
            "total_clips": len(all_samples),
            "languages": len(LANGUAGES),
            "audio_seconds": round(sum(x["duration"] for x in all_samples), 3),
            "sovereign_macro_wer": statistics.mean(sov_metrics["languages"][x]["wer"] for x in LANGUAGES),
            "sovereign_macro_cer": statistics.mean(sov_metrics["languages"][x]["cer"] for x in LANGUAGES),
            "pravega_beam_macro_wer": statistics.mean(pravega_metrics[x]["beam"]["wer"] for x in LANGUAGES),
            "pravega_beam_macro_cer": statistics.mean(pravega_metrics[x]["beam"]["cer"] for x in LANGUAGES),
            "pravega_greedy_macro_wer": statistics.mean(pravega_metrics[x]["greedy"]["wer"] for x in LANGUAGES),
            "pravega_greedy_macro_cer": statistics.mean(pravega_metrics[x]["greedy"]["cer"] for x in LANGUAGES),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-bundle", type=Path, required=True)
    parser.add_argument("--pravega-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-examples-per-language", type=int, default=0,
                        help="0 consumes the complete publisher TEST split")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps({
        "status": result["status"],
        "aggregate": result["aggregate"],
        "host": result["host"],
        "systems": {
            name: {
                "model_load_seconds": data.get("model_load_seconds"),
                "peak_process_rss_bytes": data.get("peak_process_rss_bytes"),
                "metrics": {
                    lang: data["metrics"][lang]
                    for lang in data["metrics"]
                },
            }
            for name, data in result["systems"].items()
        },
        "test_split_accessed": result["dataset"]["test_split_accessed"],
        "promotion_eligible": result["method"]["promotion_eligible"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
