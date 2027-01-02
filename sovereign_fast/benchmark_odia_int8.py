#!/usr/bin/env python3
"""Benchmark Odia-specific INT8 IndicConformer ONNX against Pravega on matched FLEURS audio.

Feature extraction and CTC greedy collapse are adapted from Sachin1724/Vaani
engine/indic_asr.py (MIT). Model asset: sachinmallick/openflow-odia-asr-int8
(CC-BY-4.0; AI4Bharat model, sulabhkatiyar ONNX export, sachinmallick INT8).
"""
from __future__ import annotations
import argparse, hashlib, io, json, random, statistics, sys, time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from datasets import Audio, load_dataset
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sovereign_speech_lab"))
from run_cpu_pilot import FLEURS_REV, LANGS, PRAVEGA, PRAVEGA_REV, error_counts

MODEL_REPO = "sachinmallick/openflow-odia-asr-int8"
MODEL_REV = "eee9033d4c4b4b3a7548b1ac70671ce5126707b0"
MODEL_SHA = "c6a4a6cae413ca50f679b325fafd7cbb9347952505230f4f0d8b6ea3c5adcc2e"
MODEL_BYTES = 206_569_472  # 197 MiB model.onnx; vocab adds about 68.7 kB
CACHE, OUT = ROOT / ".model-cache", ROOT / "reports"
SR, N_FFT, HOP, WIN, N_MELS = 16000, 512, 160, 400, 80


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hz_to_mel(f):
    f = np.asarray(f, dtype=np.float64)
    linear = f / (200.0 / 3)
    log = f >= 1000.0
    return np.where(log, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / (np.log(6.4) / 27.0), linear)


def mel_to_hz(m):
    m = np.asarray(m, dtype=np.float64)
    linear = m * (200.0 / 3)
    log = m >= 15.0
    return np.where(log, 1000.0 * np.exp((np.log(6.4) / 27.0) * (m - 15.0)), linear)


def mel_filters():
    hz = mel_to_hz(np.linspace(hz_to_mel(0.0), hz_to_mel(8000.0), N_MELS + 2))
    ramps = hz[:, None] - np.linspace(0, SR / 2, 1 + N_FFT // 2)[None, :]
    diff = np.diff(hz)
    lower, upper = -ramps[:-2] / diff[:-1, None], ramps[2:] / diff[1:, None]
    return (np.maximum(0, np.minimum(lower, upper)) * (2.0 / (hz[2:] - hz[:-2]))[:, None]).astype(np.float32)


FILTERS = mel_filters()
WINDOW = np.zeros(N_FFT, dtype=np.float32)
WINDOW[(N_FFT - WIN) // 2:(N_FFT - WIN) // 2 + WIN] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)


def extract_features(audio):
    y = audio.astype(np.float32, copy=False)
    y = np.append(y[:1], y[1:] - 0.97 * y[:-1])
    y = np.pad(y, N_FFT // 2)
    n = 1 + (len(y) - N_FFT) // HOP
    frames = y[np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]] * WINDOW
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    logmel = np.log(FILTERS @ power.T + 2 ** -24)
    return ((logmel - logmel.mean(1, keepdims=True)) / (logmel.std(1, ddof=1, keepdims=True) + 1e-5)).astype(np.float32)


def ctc_greedy(ids, vocab):
    blank, out, previous = len(vocab), [], -1
    for item in ids:
        token = int(item)
        if token != previous and token < blank:
            out.append(vocab[token])
        previous = token
    return "".join(out).replace("▁", " ").strip()


def sample_odia(count, seed):
    config, code = LANGS["Odia"]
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
        item = {"row_index": idx, "payload": row.get("audio"), "reference": str(ref)}
        if len(reservoir) < count:
            reservoir.append(item)
        else:
            j = rng.randrange(eligible + 1)
            if j < count:
                reservoir[j] = item
        eligible += 1
    if eligible < count:
        raise RuntimeError(f"Only {eligible} eligible Odia validation clips for requested {count}")
    rows = []
    for item in sorted(reservoir, key=lambda x: x["row_index"]):
        a = item["payload"]
        if not isinstance(a, dict):
            raise RuntimeError(f"Unexpected audio payload at Odia row {item['row_index']}")
        if a.get("array") is not None:
            audio, sr = np.asarray(a["array"], dtype=np.float32), int(a.get("sampling_rate", 16000))
        elif a.get("bytes") is not None:
            audio, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=False)
        elif a.get("path"):
            audio, sr = sf.read(a["path"], dtype="float32", always_2d=False)
        else:
            raise RuntimeError(f"Missing audio bytes/path at row {item['row_index']}")
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != 16000:
            raise RuntimeError(f"Expected 16 kHz FLEURS audio, got {sr}")
        audio = np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)
        rows.append({
            "language": "Odia", "code": code, "row_index": item["row_index"],
            "audio": audio, "duration": len(audio) / SR,
            "audio_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
            "reference": item["reference"],
        })
    return rows, eligible


def load_odia(threads):
    import onnxruntime as ort
    directory = Path(snapshot_download(
        repo_id=MODEL_REPO, revision=MODEL_REV, local_dir=str(CACHE / "openflow-odia-int8"),
        allow_patterns=["or/model.onnx", "or/vocab.json"],
    ))
    model_file, vocab_file = directory / "or/model.onnx", directory / "or/vocab.json"
    actual = sha256(model_file)
    if actual != MODEL_SHA:
        raise RuntimeError(f"Odia ONNX SHA-256 mismatch: expected {MODEL_SHA}, got {actual}")
    vocab = json.loads(vocab_file.read_text(encoding="utf-8"))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    started = time.perf_counter()
    session = ort.InferenceSession(str(model_file), sess_options=opts, providers=["CPUExecutionProvider"])
    return session, vocab, time.perf_counter() - started, sha256(vocab_file)


def run_odia(session, vocab, rows):
    allowed = [
        all(ch == "▁" or 0x0B00 <= ord(ch) <= 0x0B7F for ch in piece) and piece != "<unk>"
        for piece in vocab
    ] + [True]  # Keep blank; suppress other scripts in the shared Indic vocabulary.
    mask = np.where(allowed, 0.0, -np.inf).astype(np.float32)
    texts, latencies = [], []
    for i, row in enumerate(rows, 1):
        started = time.perf_counter()
        feats = extract_features(row["audio"])[None]
        result = session.run(None, {
            "audio_signal": feats,
            "length": np.asarray([feats.shape[2]], dtype=np.int64),
        })
        logits = np.asarray(result[0])[0] + mask
        texts.append(ctc_greedy(logits.argmax(-1), vocab))
        latencies.append(time.perf_counter() - started)
        if i % 10 == 0 or i == len(rows):
            print(f"[Odia IndicConformer INT8] {i}/{len(rows)}", flush=True)
    return texts, latencies


def load_pravega(threads):
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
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
        texts.append(text)
        times.append(time.perf_counter() - start)
        if i % 10 == 0 or i == len(rows):
            print(f"[Pravega greedy] {i}/{len(rows)}", flush=True)
    return texts, times


def summarise(rows, texts, times):
    counts = [error_counts(r["reference"], t) for r, t in zip(rows, texts)]
    rw = sum(x["reference_words"] for x in counts)
    rc = sum(x["reference_chars"] for x in counts)
    return {
        "clips": len(rows),
        "micro_WER_percent": 100 * sum(x["word_edits"] for x in counts) / max(rw, 1),
        "micro_CER_percent": 100 * sum(x["char_edits"] for x in counts) / max(rc, 1),
        "median_latency_seconds": statistics.median(times),
        "median_RTF": statistics.median(t / max(r["duration"], 1e-9) for r, t in zip(rows, times)),
    }


def paired_delta(rows, baseline, candidate, seed, n_boot=5000):
    a = [error_counts(r["reference"], t) for r, t in zip(rows, baseline)]
    b = [error_counts(r["reference"], t) for r, t in zip(rows, candidate)]

    def calc(indices):
        rw = sum(a[i]["reference_words"] for i in indices)
        rc = sum(a[i]["reference_chars"] for i in indices)
        return {
            "micro_WER_pp": 100 * sum(b[i]["word_edits"] - a[i]["word_edits"] for i in indices) / max(rw, 1),
            "micro_CER_pp": 100 * sum(b[i]["char_edits"] - a[i]["char_edits"] for i in indices) / max(rc, 1),
        }

    point = calc(list(range(len(rows))))
    rng = np.random.default_rng(seed)
    draws = {key: np.empty(n_boot) for key in point}
    for k in range(n_boot):
        sample = rng.integers(0, len(rows), size=len(rows)).tolist()
        values = calc(sample)
        for key in draws:
            draws[key][k] = values[key]
    ci = {key: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for key, v in draws.items()}
    return {
        "definition": "Odia INT8 ONNX minus Pravega greedy; negative favours Odia INT8",
        "point_estimate_percentage_points": point,
        "bootstrap_95_ci": ci,
        "bootstrap_method": f"{n_boot:,} paired clip bootstrap replicates",
        "ci_excludes_zero": {key: bool(value[0] > 0 or value[1] < 0) for key, value in ci.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 5 <= args.clips <= 30 or not 1 <= args.threads <= 16:
        raise SystemExit("--clips must be 5..30 and --threads must be 1..16")

    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, eligible = sample_odia(args.clips, args.seed)
    if len({r["audio_sha256"] for r in rows}) != len(rows):
        raise RuntimeError("Duplicate exact waveform SHA-256 in Odia sample")

    print("[model] loading Odia INT8 ONNX", flush=True)
    session, vocab, odia_load, vocab_sha = load_odia(args.threads)
    odia_texts, odia_times = run_odia(session, vocab, rows)
    del session

    print("[model] loading Pravega greedy baseline", flush=True)
    pravega, pravega_load = load_pravega(args.threads)
    pravega_texts, pravega_times = run_pravega(pravega, rows)
    del pravega

    # Both models must cover the same exact recordings with identical references.
    if len(odia_texts) != len(pravega_texts) or len(rows) != args.clips:
        raise RuntimeError("Odia/Pravega prediction count mismatch")
    delta = paired_delta(rows, pravega_texts, odia_texts, args.seed + 19)
    report = {
        "status": "completed",
        "dataset": "google/fleurs",
        "dataset_revision": FLEURS_REV,
        "split": "validation only",
        "test_split_accessed": False,
        "sample": {
            "method": "seeded uniform reservoir over entire Odia validation stream",
            "clips": len(rows), "eligible_validation_rows": eligible,
            "seed": args.seed, "language": "Odia",
        },
        "candidate": {
            "repo": MODEL_REPO, "revision": MODEL_REV, "license": "CC-BY-4.0",
            "architecture": "AI4Bharat IndicConformer CTC (~120M parameters)",
            "quantization": "dynamic INT8 on MatMul/Gemm; convolutions remain FP32",
            "model_file_bytes": MODEL_BYTES, "model_file_mb": 197.0,
            "model_sha256": MODEL_SHA, "vocab_sha256": vocab_sha,
            "runtime": "ONNX Runtime CPUExecutionProvider", "threads": args.threads,
            "load_seconds": odia_load,
        },
        "baseline": {
            "repo": PRAVEGA, "revision": PRAVEGA_REV,
            "decoder": "full-context greedy CPU", "threads": args.threads,
            "load_seconds": pravega_load,
        },
        "odia_int8": summarise(rows, odia_texts, odia_times),
        "pravega_greedy": summarise(rows, pravega_texts, pravega_times),
        "paired_comparison": delta,
        "per_clip": [
            {
                "dataset_row_index": r["row_index"], "audio_sha256": r["audio_sha256"],
                "duration_seconds": r["duration"], "reference": r["reference"],
                "odia_int8_hypothesis": odia_texts[i], "pravega_hypothesis": pravega_texts[i],
            }
            for i, r in enumerate(rows)
        ],
        "cautions": [
            "Small validation development sample; not a final independent test estimate.",
            "Publisher-reported FLEURS dev score is for the first 30 clips; this experiment uses seeded reservoir sampling across the full validation stream.",
            "Both systems receive the same recordings and references; no original audio is uploaded.",
            "FLEURS test split remains sealed.",
        ],
        "attribution": {
            "training": "AI4Bharat IndicConformer",
            "onnx_export": "sulabhkatiyar/indicconformer-120m-onnx",
            "int8_conversion": MODEL_REPO,
            "feature_and_ctc_reference": "Sachin1724/Vaani engine/indic_asr.py",
            "license": "CC-BY-4.0 model; MIT source implementation",
        },
    }
    output = OUT / "odia_int8_candidate.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[done] Odia candidate benchmark written", flush=True)
    print(json.dumps({
        "odia_int8": report["odia_int8"],
        "pravega_greedy": report["pravega_greedy"],
        "paired_comparison": delta,
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
