#!/usr/bin/env python3
"""Free, bounded SOVEREIGN CPU benchmark on public FLEURS validation audio.

Only aggregate metrics and host metadata are written. No hypotheses, references,
audio, or transcripts are saved as CI artifacts.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
from datasets import load_dataset

DATASET = "google/fleurs"
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LANGUAGES = {
    "as": ("assamese", "as_in", "gu-bn-pa-si-or-as"),
    "bn": ("bengali", "bn_in", "gu-bn-pa-si-or-as"),
    "gu": ("gujarati", "gu_in", "gu-bn-pa-si-or-as"),
    "hi": ("hindi", "hi_in", "hi-mr-ur"),
    "mr": ("marathi", "mr_in", "hi-mr-ur"),
    "or": ("odia", "or_in", "gu-bn-pa-si-or-as"),
    "pa": ("punjabi", "pa_in", "gu-bn-pa-si-or-as"),
}
SAMPLE_RATE = 16_000
SAMPLES_PER_LANGUAGE = 5
THREADS = 2
BEAM = 4


def normalize(value: str) -> str:
    import unicodedata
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


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def ensure_model_files(root: Path) -> None:
    models = root / "models"
    for stem, suffix in (
        ("gu-bn-pa-si-or-as", ".tzf"),
        ("hi-mr-ur", ".tzf"),
        ("silero_vad", ".onnx"),
    ):
        src = models / (stem + suffix + ".gz")
        dst = models / (stem + suffix)
        if not src.is_file():
            raise FileNotFoundError(f"Missing bundled model asset: {src.name}")
        if not dst.is_file():
            with gzip.open(src, "rb") as inp, dst.open("wb") as out:
                while chunk := inp.read(1024 * 1024):
                    out.write(chunk)


def load_public_sample(config: str, count: int) -> list[dict[str, Any]]:
    dataset = load_dataset(
        DATASET,
        name=config,
        split="validation",
        revision=REVISION,
        streaming=True,
    )
    rows: list[dict[str, Any]] = []
    for row in dataset:
        if len(rows) >= count:
            break
        audio = row.get("audio")
        if not isinstance(audio, dict):
            raise ValueError(f"{config}: missing decoded public audio")
        rate = int(audio.get("sampling_rate") or 0)
        if rate != SAMPLE_RATE:
            raise ValueError(f"{config}: expected 16 kHz, got {rate}")
        samples = np.asarray(audio.get("array"), dtype=np.float32)
        if samples.ndim == 2:
            samples = samples.mean(axis=0 if samples.shape[0] <= 8 and samples.shape[1] > samples.shape[0] else 1)
        if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
            raise ValueError(f"{config}: invalid audio array")
        text = " ".join(str(row.get("transcription") or "").split())
        if not text:
            raise ValueError(f"{config}: empty reference text")
        samples = np.ascontiguousarray(np.clip(samples, -1.0, 1.0), dtype=np.float32)
        rows.append({
            "audio": samples,
            "reference": text,
            "duration": float(samples.size / SAMPLE_RATE),
            "audio_sha256": hashlib.sha256(samples.tobytes()).hexdigest(),
        })
    if len(rows) != count:
        raise RuntimeError(f"{config}: expected {count} validation clips, got {len(rows)}")
    return rows


def score_language(rows: list[dict[str, Any]], hypotheses: list[str]) -> dict[str, Any]:
    word_errors = word_count = char_errors = char_count = 0
    for row, hypothesis in zip(rows, hypotheses, strict=True):
        reference = normalize(row["reference"])
        predicted = normalize(hypothesis)
        ref_words, hyp_words = reference.split(), predicted.split()
        word_errors += edit_distance(ref_words, hyp_words)
        word_count += len(ref_words)
        char_errors += edit_distance(list(reference), list(predicted))
        char_count += len(reference)
    return {
        "examples": len(rows),
        "wer": word_errors / max(1, word_count),
        "cer": char_errors / max(1, char_count),
    }


def run(bundle: Path, output: Path) -> dict[str, Any]:
    ensure_model_files(bundle)
    sys.path.insert(0, str(bundle))
    from sovereign_fast.tinyasr_capi import TinyASRPack

    report: dict[str, Any] = {
        "status": "running",
        "benchmark": "SOVEREIGN hosted CPU portability benchmark",
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "split": "validation",
        "test_split_accessed": False,
        "training_started": False,
        "paid_apis_used": False,
        "audio_or_transcripts_in_artifact": False,
        "method": {
            "languages": list(LANGUAGES),
            "clips_per_language": SAMPLES_PER_LANGUAGE,
            "total_clips": SAMPLES_PER_LANGUAGE * len(LANGUAGES),
            "threads": THREADS,
            "beam": BEAM,
            "first_clip_per_language": "warm-up; excluded from latency percentiles",
            "accuracy_caveat": "Five validation clips per language are exploratory only; not a publishable accuracy ranking.",
        },
        "host": {
            "os": platform.platform(),
            "architecture": platform.machine(),
            "cpu_model": cpu_model(),
            "logical_cpus": os.cpu_count(),
            "total_ram_bytes": psutil.virtual_memory().total,
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "languages": {},
    }

    samples: dict[str, list[dict[str, Any]]] = {}
    for code, (_, config, _) in LANGUAGES.items():
        samples[code] = load_public_sample(config, SAMPLES_PER_LANGUAGE)

    model_load_seconds: dict[str, float] = {}
    latency_values: list[float] = []
    rtf_values: list[float] = []
    peak_rss = 0
    total_examples = 0
    macro_wers = []
    macro_cers = []

    for pack_name in ("gu-bn-pa-si-or-as", "hi-mr-ur"):
        model_path = bundle / "models" / (pack_name + ".tzf")
        vad_path = bundle / "models" / "silero_vad.onnx"
        library = bundle / "lib" / "libsovereign_tinyasr.so"
        load_started = time.perf_counter()
        with TinyASRPack(library, model_path, vad_path, threads=THREADS) as pack:
            model_load_seconds[pack_name] = time.perf_counter() - load_started
            pack_languages = {str(language).lower() for language in pack.languages}
            expected = {code for code, (_, _, candidate_pack) in LANGUAGES.items() if candidate_pack == pack_name}
            if not expected.issubset(pack_languages):
                raise RuntimeError(f"{pack_name} is missing language routes: {sorted(expected - pack_languages)}")
            for code, (name, _, candidate_pack) in LANGUAGES.items():
                if candidate_pack != pack_name:
                    continue
                rows = samples[code]
                hypotheses = []
                per_clip_latency = []
                per_clip_rtf = []
                with PeakRSS() as rss:
                    for index, row in enumerate(rows):
                        started = time.perf_counter()
                        hypothesis = pack.transcribe(row["audio"], code, beam=BEAM, chunk_samples=80_000)
                        elapsed = time.perf_counter() - started
                        hypotheses.append(hypothesis if isinstance(hypothesis, str) else str(hypothesis))
                        if index > 0:
                            per_clip_latency.append(elapsed)
                            per_clip_rtf.append(elapsed / max(row["duration"], 1e-9))
                peak_rss = max(peak_rss, rss.peak)
                metrics = score_language(rows, hypotheses)
                metrics.update({
                    "language_name": name,
                    "model_pack": pack_name,
                    "mean_latency_seconds_excluding_warmup": statistics.mean(per_clip_latency),
                    "median_latency_seconds_excluding_warmup": statistics.median(per_clip_latency),
                    "p90_latency_seconds_excluding_warmup": float(np.quantile(per_clip_latency, 0.90)),
                    "mean_real_time_factor_excluding_warmup": statistics.mean(per_clip_rtf),
                })
                report["languages"][code] = metrics
                macro_wers.append(metrics["wer"])
                macro_cers.append(metrics["cer"])
                latency_values.extend(per_clip_latency)
                rtf_values.extend(per_clip_rtf)
                total_examples += metrics["examples"]

    report["model_load_seconds"] = model_load_seconds
    report["aggregate"] = {
        "languages_completed": len(report["languages"]),
        "examples_scored": total_examples,
        "macro_wer": statistics.mean(macro_wers),
        "macro_cer": statistics.mean(macro_cers),
        "median_latency_seconds_excluding_warmup": statistics.median(latency_values),
        "p90_latency_seconds_excluding_warmup": float(np.quantile(latency_values, 0.90)),
        "mean_real_time_factor_excluding_warmup": statistics.mean(rtf_values),
        "peak_process_rss_bytes": peak_rss,
        "host_total_ram_bytes": psutil.virtual_memory().total,
    }
    report["status"] = "passed"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("sovereign-hosted-cpu-report.json"))
    args = parser.parse_args()
    run(args.bundle.resolve(), args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
