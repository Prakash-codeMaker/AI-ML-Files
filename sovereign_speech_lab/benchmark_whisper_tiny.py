#!/usr/bin/env python3
"""Compare quantized Whisper Tiny with Pravega on matched FLEURS validation clips."""
from __future__ import annotations
import argparse, gc, hashlib, io, json, random, statistics, sys, time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sovereign_speech_lab"))
from run_cpu_pilot import FLEURS_REV, LANGS, PRAVEGA, PRAVEGA_REV, error_counts

TARGETS = ("Assamese", "Gujarati", "Urdu")
WHISPER_REPO = "Systran/faster-whisper-tiny"
WHISPER_REV = "d90ca5fe260221311c53c58e660288d3deb8d356"
WHISPER_LANG = {"Assamese": "as", "Gujarati": "gu", "Urdu": "ur"}
CACHE, OUT = ROOT / ".model-cache", ROOT / "reports"

def sample_language(name, count, seed):
    config, code = LANGS[name]
    ds = load_dataset("google/fleurs", name=config, split="validation", revision=FLEURS_REV, streaming=True)
    try:
        ds = ds.cast_column("audio", Audio(sampling_rate=16000, decode=False))
    except Exception:
        pass
    salt = int(hashlib.sha256(config.encode()).hexdigest()[:8], 16)
    rng = random.Random(seed + salt)
    reservoir, eligible = [], 0
    for idx, row in enumerate(ds):
        ref = row.get("transcription") or row.get("raw_transcription") or ""
        if not ref:
            continue
        item = {"row_index": idx, "audio_payload": row.get("audio"), "reference": str(ref)}
        if len(reservoir) < count:
            reservoir.append(item)
        else:
            j = rng.randrange(eligible + 1)
            if j < count:
                reservoir[j] = item
        eligible += 1
    if eligible < count:
        raise RuntimeError(f"{name}: only {eligible} eligible rows for {count} requested")
    rows = []
    for item in sorted(reservoir, key=lambda x: x["row_index"]):
        a = item["audio_payload"]
        if not isinstance(a, dict):
            raise RuntimeError(f"Unexpected audio payload for {name}: {type(a)}")
        if a.get("array") is not None:
            audio, sr = np.asarray(a["array"], dtype=np.float32), int(a.get("sampling_rate", 16000))
        elif a.get("bytes") is not None:
            audio, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=False)
        elif a.get("path"):
            audio, sr = sf.read(a["path"], dtype="float32", always_2d=False)
        else:
            raise RuntimeError(f"Missing audio bytes/path for {name} row {item['row_index']}")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != 16000:
            raise RuntimeError(f"Expected 16 kHz audio, got {sr}")
        audio = np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)
        rows.append({
            "language": name, "code": code, "row_index": item["row_index"],
            "audio": audio, "duration": len(audio) / 16000.0,
            "audio_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
            "reference": item["reference"],
        })
    return rows, eligible

def summarise(rows, predictions, latencies):
    per = {}
    for language in TARGETS:
        indices = [i for i, row in enumerate(rows) if row["language"] == language]
        counts = [error_counts(rows[i]["reference"], predictions[i]) for i in indices]
        rw = sum(x["reference_words"] for x in counts)
        rc = sum(x["reference_chars"] for x in counts)
        per[language] = {
            "clips": len(indices),
            "WER_percent": 100 * sum(x["word_edits"] for x in counts) / max(rw, 1),
            "CER_percent": 100 * sum(x["char_edits"] for x in counts) / max(rc, 1),
            "median_latency_seconds": statistics.median(latencies[i] for i in indices),
            "median_RTF": statistics.median(latencies[i] / max(rows[i]["duration"], 1e-9) for i in indices),
        }
    counts = [error_counts(row["reference"], pred) for row, pred in zip(rows, predictions)]
    total_words = sum(x["reference_words"] for x in counts)
    total_chars = sum(x["reference_chars"] for x in counts)
    return {
        "clips": len(rows),
        "micro_WER_percent": 100 * sum(x["word_edits"] for x in counts) / max(total_words, 1),
        "micro_CER_percent": 100 * sum(x["char_edits"] for x in counts) / max(total_chars, 1),
        "macro_WER_percent": statistics.mean(x["WER_percent"] for x in per.values()),
        "macro_CER_percent": statistics.mean(x["CER_percent"] for x in per.values()),
        "median_latency_seconds": statistics.median(latencies),
        "median_RTF": statistics.median(latencies[i] / max(rows[i]["duration"], 1e-9) for i in range(len(rows))),
        "by_language": per,
    }

def paired_delta(rows, p_texts, w_texts, seed, n_boot=2000):
    p = [error_counts(r["reference"], t) for r, t in zip(rows, p_texts)]
    w = [error_counts(r["reference"], t) for r, t in zip(rows, w_texts)]
    groups = {lang: [i for i, r in enumerate(rows) if r["language"] == lang] for lang in TARGETS}
    def calc(indices_by_language):
        pwe = wwe = rw = pce = wce = rc = 0
        for group in indices_by_language:
            for i in group:
                pwe += p[i]["word_edits"]; wwe += w[i]["word_edits"]; rw += p[i]["reference_words"]
                pce += p[i]["char_edits"]; wce += w[i]["char_edits"]; rc += p[i]["reference_chars"]
        return {"micro_WER_pp": 100 * (wwe - pwe) / max(rw, 1),
                "micro_CER_pp": 100 * (wce - pce) / max(rc, 1)}
    point = calc([groups[x] for x in TARGETS])
    rng = np.random.default_rng(seed)
    draws = {k: np.empty(n_boot) for k in point}
    for b in range(n_boot):
        chosen = [rng.choice(groups[lang], size=len(groups[lang]), replace=True).tolist() for lang in TARGETS]
        values = calc(chosen)
        for key in draws:
            draws[key][b] = values[key]
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}
    return {
        "definition": "Whisper Tiny INT8 minus Pravega greedy; negative favours Whisper",
        "point_estimate_percentage_points": point,
        "bootstrap_95_ci": ci,
        "bootstrap_method": "2,000 paired clip bootstrap replicates, resampled within language",
        "ci_excludes_zero": {k: bool(v[0] > 0 or v[1] < 0) for k, v in ci.items()},
    }

def load_pravega_greedy(threads):
    torch.set_num_threads(threads)
    directory = Path(snapshot_download(
        repo_id=PRAVEGA, revision=PRAVEGA_REV, local_dir=str(CACHE / "pravega"),
        allow_patterns=["config.json", "model.safetensors", "bpe.model", "tokens.txt", "pravega_asr/**"],
    ))
    sys.path.insert(0, str(directory))
    from pravega_asr import Recognizer
    start = time.perf_counter()
    model = Recognizer(str(directory), device="cpu", decoding="greedy")
    return model, time.perf_counter() - start

def run_pravega(model, rows):
    texts, times = [], []
    for i, row in enumerate(rows, 1):
        start = time.perf_counter()
        with torch.inference_mode():
            text = str(model.transcribe(row["audio"], row["code"], mode="full", decoding="greedy"))
        times.append(time.perf_counter() - start); texts.append(text)
        if i % 15 == 0 or i == len(rows):
            print(f"[Pravega greedy] {i}/{len(rows)}", flush=True)
    return texts, times

def load_whisper(threads):
    from faster_whisper import WhisperModel
    directory = snapshot_download(
        repo_id=WHISPER_REPO, revision=WHISPER_REV, local_dir=str(CACHE / "whisper-tiny"),
        allow_patterns=["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"],
    )
    start = time.perf_counter()
    model = WhisperModel(str(directory), device="cpu", compute_type="int8", cpu_threads=threads, num_workers=1)
    return model, time.perf_counter() - start

def run_whisper(model, rows):
    texts, times = [], []
    for i, row in enumerate(rows, 1):
        start = time.perf_counter()
        segments, _ = model.transcribe(
            row["audio"], language=WHISPER_LANG[row["language"]], task="transcribe",
            beam_size=1, best_of=1, temperature=0.0, condition_on_previous_text=False,
            vad_filter=False, without_timestamps=True,
        )
        text = "".join(segment.text for segment in segments).strip()
        times.append(time.perf_counter() - start); texts.append(text)
        if i % 15 == 0 or i == len(rows):
            print(f"[Whisper tiny INT8] {i}/{len(rows)}", flush=True)
    return texts, times

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips-per-language", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 5 <= args.clips_per_language <= 30:
        raise SystemExit("--clips-per-language must be 5..30")
    if not 1 <= args.threads <= 16:
        raise SystemExit("--threads must be 1..16")
    OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    rows, populations = [], {}
    for language in TARGETS:
        sampled, total = sample_language(language, args.clips_per_language, args.seed)
        rows.extend(sampled); populations[language] = total
        print(f"[data] {language}: {len(sampled)}/{total} validation clips", flush=True)
    if len({r["audio_sha256"] for r in rows}) != len(rows):
        raise RuntimeError("Duplicate waveform hashes in sampled candidate clips")

    print("[model] load Whisper Tiny INT8", flush=True)
    whisper, whisper_load = load_whisper(args.threads)
    whisper_texts, whisper_times = run_whisper(whisper, rows)
    del whisper; gc.collect()

    print("[model] load Pravega greedy baseline", flush=True)
    pravega, pravega_load = load_pravega_greedy(args.threads)
    pravega_texts, pravega_times = run_pravega(pravega, rows)
    del pravega; gc.collect()

    metrics = {
        "status": "completed", "dataset": "google/fleurs",
        "dataset_revision": FLEURS_REV, "split": "validation only",
        "test_split_accessed": False,
        "sample": {"method": "seeded uniform reservoir over entire validation stream",
                   "clips_per_language": args.clips_per_language,
                   "eligible_validation_rows": populations, "languages": list(TARGETS), "seed": args.seed},
        "candidate": {"repo": WHISPER_REPO, "revision": WHISPER_REV, "license": "MIT",
                      "model_file_size_bytes": 75538270, "model_file_size_mb": 75.54,
                      "declared_language_codes": ["as", "gu", "ur"],
                      "runtime": "faster-whisper / CTranslate2 CPU INT8",
                      "package": "faster-whisper==1.2.1", "load_seconds": whisper_load},
        "baseline": {"repo": PRAVEGA, "revision": PRAVEGA_REV, "parameters": "297.6M",
                     "decoder": "full-context greedy CPU", "load_seconds": pravega_load},
        "whisper_tiny_int8": summarise(rows, whisper_texts, whisper_times),
        "pravega_greedy": summarise(rows, pravega_texts, pravega_times),
        "paired_comparison": paired_delta(rows, pravega_texts, whisper_texts, args.seed + 13),
        "per_clip_provenance": [{"language": r["language"], "dataset_row_index": r["row_index"],
                                 "audio_sha256": r["audio_sha256"], "duration_seconds": r["duration"]}
                                for r in rows],
        "cautions": [
            "Small development sample from FLEURS validation, not a final estimate.",
            "Whisper Tiny declares Assamese, Gujarati and Urdu; it does not declare Odia support.",
            "Both systems receive the same waveforms and references.",
            "CTranslate2 INT8 and beam_size=1 are used for the candidate; latency depends on CPU hardware.",
            "Pravega validation results remain development evidence; FLEURS test was not accessed.",
        ],
    }
    output = OUT / "whisper_tiny_candidate.json"
    output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[done] candidate benchmark written", flush=True)
    print(json.dumps({"whisper_tiny_int8": metrics["whisper_tiny_int8"],
                      "pravega_greedy": metrics["pravega_greedy"],
                      "paired_comparison": metrics["paired_comparison"]}, indent=2), flush=True)

if __name__ == "__main__":
    main()
