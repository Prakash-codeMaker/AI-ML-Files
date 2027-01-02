#!/usr/bin/env python3
"""Benchmark INT8 IndicConformer ONNX on Assamese, Gujarati and Urdu."""
from __future__ import annotations
import gc, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from huggingface_hub import snapshot_download
import sherpa_onnx
from sovereign_speech_lab import run_cpu_pilot as pilot

REPO = "parismitaglobalsolutions/indicconformer-sherpa-onnx"
REVISION = "9721eb71eea141fae0982cfcdb9dd2e3d4953c4a"
LANGUAGES = ("Assamese", "Gujarati", "Urdu")
CODES = {"Assamese": "as", "Gujarati": "gu", "Urdu": "ur"}
CACHE = ROOT / ".model-cache"
OUT = ROOT / "reports"
OUTPUT_JSON = OUT / "remaining_indic_int8_candidate.json"
THREADS = 4

def sample_validation(clips=30, seed=20261228):
    original = pilot.LANGS
    try:
        pilot.LANGS = {name: original[name] for name in LANGUAGES}
        return pilot.load_fleurs(clips, seed)
    finally:
        pilot.LANGS = original

def load_assets():
    patterns = ["tokens.txt"] + [f"{code}/model.int8.onnx" for code in CODES.values()]
    path = Path(snapshot_download(
        repo_id=REPO, revision=REVISION,
        local_dir=str(CACHE / "indicconformer-sherpa-onnx-int8"),
        allow_patterns=patterns,
    ))
    files = {}
    for relative in patterns:
        asset = path / relative
        if not asset.is_file():
            raise RuntimeError(f"Missing pinned INT8 model asset: {relative}")
        files[relative] = {
            "size_bytes": asset.stat().st_size,
            "sha256": pilot.sha(asset),
        }
    return path, files

def infer_language(model_dir, lang, rows):
    model = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
        model=str(model_dir / CODES[lang] / "model.int8.onnx"),
        tokens=str(model_dir / "tokens.txt"),
        num_threads=THREADS,
        decoding_method="greedy_search",
    )
    predictions = []
    subset = [row for row in rows if row["language"] == lang]
    for i, row in enumerate(subset, 1):
        started = time.perf_counter()
        stream = model.create_stream()
        stream.accept_waveform(16000, row["audio"])
        model.decode_stream(stream)
        text = str(stream.result.text)
        elapsed = time.perf_counter() - started
        predictions.append(
            {k: v for k, v in row.items() if k != "audio"}
            | {"model": "IndicConformer-CTC-INT8-sherpa-onnx",
               "hypothesis": text, "latency_seconds": elapsed,
               "rtf": elapsed / max(row["duration"], 1e-9)}
            | pilot.waveform_quality_features(row["audio"])
            | pilot.error_counts(row["reference"], text)
        )
        if i % 10 == 0 or i == len(subset):
            print(f"[IndicConformer {lang}] {i}/{len(subset)}", flush=True)
    del model
    gc.collect()
    return predictions

def pair_summary(left, right, label_left, label_right):
    return pilot.paired_model_delta(
        left, right, seed=20261247,
        model_a=label_left, model_b=label_right, n_boot=5000,
    )

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = sample_validation()
    print(f"[data] {len(rows)} exact validation clips; {len(LANGUAGES)} languages", flush=True)

    # Load only the relevant three language-model assets for this baseline.
    original = pilot.LANGS
    try:
        pilot.LANGS = {name: original[name] for name in LANGUAGES}
        print("[Pravega] loading matching greedy/beam baselines", flush=True)
        pravega, load_seconds, weight_sha, lm_hashes = pilot.load_pravega()
        greedy = pilot.run_pravega(pravega, rows, decoding="greedy")
        beam = pilot.run_pravega(pravega, rows, decoding="beam")
    finally:
        pilot.LANGS = original

    model_dir, files = load_assets()
    candidate = []
    for language in LANGUAGES:
        candidate.extend(infer_language(model_dir, language, rows))

    candidate_summary = pilot.summarize(candidate)
    greedy_summary = pilot.summarize(greedy)
    beam_summary = pilot.summarize(beam)
    paired_greedy = pair_summary(greedy, candidate, "Pravega greedy", "IndicConformer INT8")
    paired_beam = pair_summary(beam, candidate, "Pravega beam+LM", "IndicConformer INT8")

    predictions_path = OUT / "remaining_indic_int8_predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for row in greedy + beam + candidate:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = {
        "status": "completed",
        "dataset": "google/fleurs",
        "dataset_revision": pilot.FLEURS_REV,
        "split": "validation only",
        "test_split_accessed": False,
        "sampling": "seeded uniform reservoir over entire validation stream",
        "clips_per_language": 30,
        "languages": list(LANGUAGES),
        "speaker_ids_available": any(r.get("speaker_id") is not None for r in rows),
        "candidate": {
            "repo": REPO, "revision": REVISION,
            "repository_license": "Apache-2.0",
            "upstream_model": "AI4Bharat IndicConformer CTC",
            "upstream_license": "MIT",
            "architecture": "120M-parameter CTC-only Conformer export",
            "quantization": "dynamic MatMul-only INT8",
            "reported_size_per_language": "~190 MB plus shared tokenizer",
            "runtime": "sherpa-onnx OfflineRecognizer.from_nemo_ctc",
            "files": files,
            "metrics": candidate_summary,
        },
        "pravega": {
            "repo": pilot.PRAVEGA, "revision": pilot.PRAVEGA_REV,
            "load_seconds": load_seconds, "weights_sha256": weight_sha,
            "lm_sha256": lm_hashes, "greedy": greedy_summary, "beam_LM": beam_summary,
        },
        "paired_comparisons": {
            "IndicConformer_minus_Pravega_greedy": paired_greedy,
            "IndicConformer_minus_Pravega_beam_LM": paired_beam,
        },
        "notes": [
            "The 3-language model is experimental and not yet used in CLI routing.",
            "All three systems use the same 30 validation recordings per language; paired by exact waveform SHA-256 and identical references.",
            "The pinned FLEURS revision provides no speaker IDs; intervals are clip-bootstrap stratified by language.",
            "Validation development evidence only; FLEURS test remains sealed.",
            "No source audio or model weights are uploaded.",
        ],
    }
    OUTPUT_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "candidate": candidate_summary,
        "pravega_greedy": greedy_summary,
        "pravega_beam_LM": beam_summary,
        "paired_candidate_minus_greedy": paired_greedy,
        "paired_candidate_minus_beam": paired_beam,
    }, ensure_ascii=False, indent=2), flush=True)
    print(f"[done] wrote {OUTPUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
