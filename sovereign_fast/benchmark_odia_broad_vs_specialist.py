#!/usr/bin/env python3
"""Compare broad and Odia-specialist INT8 CTC models on identical FLEURS audio."""
from __future__ import annotations
import gc, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sovereign_fast"))
import sherpa_onnx
from huggingface_hub import snapshot_download
from sovereign_speech_lab import run_cpu_pilot as pilot
import benchmark_odia_int8 as specialist

BROAD_REPO = "parismitaglobalsolutions/indicconformer-sherpa-onnx"
BROAD_REV = "9721eb71eea141fae0982cfcdb9dd2e3d4953c4a"
THREADS = 4
OUT = ROOT / "reports"
CACHE = ROOT / ".model-cache"

def run_broad(rows):
    directory = Path(snapshot_download(
        repo_id=BROAD_REPO, revision=BROAD_REV,
        local_dir=str(CACHE / "indicconformer-sherpa-onnx-int8"),
        allow_patterns=["tokens.txt", "or/model.int8.onnx"],
    ))
    model_file, tokens_file = directory / "or/model.int8.onnx", directory / "tokens.txt"
    files = {
        "or/model.int8.onnx": {"bytes": model_file.stat().st_size, "sha256": pilot.sha(model_file)},
        "tokens.txt": {"bytes": tokens_file.stat().st_size, "sha256": pilot.sha(tokens_file)},
    }
    started = time.perf_counter()
    recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(model_file), tokens=str(tokens_file),
        num_threads=THREADS, decoding_method="greedy_search",
    )
    load_seconds = time.perf_counter() - started
    texts, times = [], []
    for index, row in enumerate(rows, 1):
        start = time.perf_counter()
        stream = recognizer.create_stream()
        stream.accept_waveform(16000, row["audio"])
        recognizer.decode_stream(stream)
        texts.append(str(stream.result.text))
        times.append(time.perf_counter() - start)
        if index % 10 == 0 or index == len(rows):
            print(f"[broad IndicConformer Odia] {index}/{len(rows)}", flush=True)
    del recognizer
    gc.collect()
    return texts, times, load_seconds, files

def as_prediction_rows(rows, texts, times, model_name):
    result = []
    for row, text, elapsed in zip(rows, texts, times):
        result.append(
            {key: value for key, value in row.items() if key != "audio"}
            | {"model": model_name, "hypothesis": text,
               "latency_seconds": elapsed, "rtf": elapsed / max(row["duration"], 1e-9)}
            | pilot.error_counts(row["reference"], text)
        )
    return result

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    rows, eligible = specialist.sample_odia(30, 20261228)
    if len({row["audio_sha256"] for row in rows}) != len(rows):
        raise RuntimeError("Duplicate FLEURS waveform hash in Odia sample")

    print("[Pravega] loading exact-language greedy + beam baseline", flush=True)
    original_langs = pilot.LANGS
    try:
        pilot.LANGS = {"Odia": original_langs["Odia"]}
        pravega, pravega_load, pravega_sha, lm_sha = pilot.load_pravega()
        pravega_greedy = pilot.run_pravega(pravega, rows, decoding="greedy")
        pravega_beam = pilot.run_pravega(pravega, rows, decoding="beam")
    finally:
        pilot.LANGS = original_langs

    print("[specialist] loading Odia-specific INT8 ONNX", flush=True)
    spec_session, spec_vocab, spec_load, spec_vocab_sha = specialist.load_odia(THREADS)
    spec_texts, spec_times = specialist.run_odia(spec_session, spec_vocab, rows)
    del spec_session
    gc.collect()
    spec_rows = as_prediction_rows(rows, spec_texts, spec_times, "Odia-specialist-IndicConformer-INT8")

    print("[broad] loading shared 22-language IndicConformer INT8", flush=True)
    broad_texts, broad_times, broad_load, broad_files = run_broad(rows)
    broad_rows = as_prediction_rows(rows, broad_texts, broad_times, "Broad-IndicConformer-INT8")

    comparisons = {
        "broad_minus_Pravega_greedy": pilot.paired_model_delta(
            pravega_greedy, broad_rows, seed=20261239,
            model_a="Pravega greedy", model_b="Broad IndicConformer INT8"),
        "broad_minus_Pravega_beam_LM": pilot.paired_model_delta(
            pravega_beam, broad_rows, seed=20261241,
            model_a="Pravega beam+LM", model_b="Broad IndicConformer INT8"),
        "specialist_minus_Pravega_greedy": pilot.paired_model_delta(
            pravega_greedy, spec_rows, seed=20261243,
            model_a="Pravega greedy", model_b="Odia specialist INT8"),
        "specialist_minus_broad": pilot.paired_model_delta(
            broad_rows, spec_rows, seed=20261247,
            model_a="Broad IndicConformer INT8", model_b="Odia specialist INT8"),
    }
    summaries = {
        "pravega_greedy": pilot.summarize(pravega_greedy),
        "pravega_beam_LM": pilot.summarize(pravega_beam),
        "broad_indicconformer_int8": pilot.summarize(broad_rows),
        "odia_specialist_int8": pilot.summarize(spec_rows),
    }
    predictions_path = OUT / "odia_broad_vs_specialist_predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for prediction in pravega_greedy + pravega_beam + broad_rows + spec_rows:
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")

    metrics = {
        "status": "completed", "dataset": "google/fleurs",
        "dataset_revision": pilot.FLEURS_REV, "split": "validation only",
        "test_split_accessed": False,
        "sample": {"language": "Odia", "clips": len(rows),
                   "eligible_validation_rows": eligible, "seed": 20261228,
                   "method": "seeded uniform reservoir over entire validation stream",
                   "paired_exact_waveform_hashes": True, "speaker_ids_available": False},
        "broad_candidate": {"repo": BROAD_REPO, "revision": BROAD_REV,
            "license": "Apache-2.0 repository; AI4Bharat upstream model MIT",
            "model_api": "sherpa-onnx OfflineRecognizer.from_nemo_ctc",
            "thread_count": THREADS, "load_seconds": broad_load, "files": broad_files},
        "specialist_candidate": {"repo": specialist.MODEL_REPO, "revision": specialist.MODEL_REV,
            "license": "CC-BY-4.0", "model_file_bytes": specialist.MODEL_BYTES,
            "model_sha256": specialist.MODEL_SHA, "vocab_sha256": spec_vocab_sha,
            "load_seconds": spec_load,
            "runtime": "ONNX Runtime CPUExecutionProvider with pinned feature extraction"},
        "pravega": {"repo": pilot.PRAVEGA, "revision": pilot.PRAVEGA_REV,
            "load_seconds": pravega_load, "weights_sha256": pravega_sha,
            "beam_lm_sha256": lm_sha},
        "summaries": summaries, "paired_comparisons": comparisons,
        "notes": [
            "All four systems use the same 30 FLEURS Odia validation recordings and references.",
            "Clip-level paired bootstrap; pinned FLEURS revision has no speaker IDs.",
            "Development validation evidence only; FLEURS test remains sealed.",
            "Do not change default CLI routing from this small sample alone.",
            "No source audio or model weights are committed or uploaded.",
        ],
    }
    (OUT / "odia_broad_vs_specialist.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"summaries": summaries, "paired_comparisons": comparisons},
                     ensure_ascii=False, indent=2), flush=True)
    print("[done] Odia broad-vs-specialist comparison", flush=True)

if __name__ == "__main__":
    main()
