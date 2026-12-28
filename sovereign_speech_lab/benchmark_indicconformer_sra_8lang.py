#!/usr/bin/env python3
"""Compare broad IndicConformer INT8, SraVaani INT8 and Pravega on the same 8-language FLEURS sample."""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from huggingface_hub import snapshot_download
import sherpa_onnx
from sovereign_speech_lab import run_cpu_pilot as pilot

REPO = "parismitaglobalsolutions/indicconformer-sherpa-onnx"
REVISION = "9721eb71eea141fae0982cfcdb9dd2e3d4953c4a"
LANGUAGES = ("Bengali", "Hindi", "Kannada", "Malayalam",
             "Marathi", "Punjabi", "Tamil", "Telugu")
THREADS = 4
SAMPLES_PER_LANGUAGE = 30
OUT = ROOT / "reports_indicconformer_8lang"
CACHE = ROOT / ".model-cache"


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_broad_models(rows):
    assets = ["tokens.txt"] + [
        f"{pilot.LANGS[language][1]}/model.int8.onnx" for language in LANGUAGES
    ]
    directory = Path(snapshot_download(
        repo_id=REPO, revision=REVISION,
        local_dir=str(CACHE / "indicconformer-sherpa-onnx-int8"),
        allow_patterns=assets,
    ))
    hashes = {}
    for filename in assets:
        path = directory / filename
        if not path.is_file():
            raise RuntimeError(f"Missing pinned IndicConformer file: {filename}")
        hashes[filename] = {
            "bytes": path.stat().st_size,
            "sha256": pilot.sha(path),
        }

    predictions = []
    for language in LANGUAGES:
        code = pilot.LANGS[language][1]
        model_file = directory / code / "model.int8.onnx"
        model = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(model_file),
            tokens=str(directory / "tokens.txt"),
            num_threads=THREADS,
            decoding_method="greedy_search",
        )
        subset = [row for row in rows if row["language"] == language]
        for index, row in enumerate(subset, 1):
            start = time.perf_counter()
            stream = model.create_stream()
            stream.accept_waveform(16000, row["audio"])
            model.decode_stream(stream)
            text = str(stream.result.text)
            elapsed = time.perf_counter() - start
            predictions.append(
                {key: value for key, value in row.items() if key != "audio"}
                | {"model": "IndicConformer-INT8-CTC", "hypothesis": text,
                   "latency_seconds": elapsed, "rtf": elapsed / max(row["duration"], 1e-9)}
                | pilot.waveform_quality_features(row["audio"])
                | pilot.error_counts(row["reference"], text)
            )
            if index % 10 == 0 or index == len(subset):
                print(f"[IndicConformer INT8 {language}] {index}/{len(subset)}", flush=True)
        del model
        gc.collect()
    return predictions, hashes


def compact_summary(summary):
    return {
        "clips": summary["clips"],
        "micro_WER": summary["micro_WER"],
        "micro_CER": summary["micro_CER"],
        "macro_WER": summary["macro_WER"],
        "macro_CER": summary["macro_CER"],
        "median_latency_seconds": summary["median_latency_seconds"],
        "median_RTF": summary["median_RTF"],
        "by_language": summary["by_language"],
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    original_langs = pilot.LANGS
    try:
        pilot.LANGS = {language: original_langs[language] for language in LANGUAGES}
        rows = pilot.load_fleurs(SAMPLES_PER_LANGUAGE, seed=20261229)

        print("[Pravega] loading greedy and beam+LM comparison baselines", flush=True)
        pravega, p_load, p_sha, p_lm_sha = pilot.load_pravega()
        p_greedy = pilot.run_pravega(pravega, rows, decoding="greedy")
        p_beam = pilot.run_pravega(pravega, rows, decoding="beam")
        del pravega
        gc.collect()

        print("[SraVaani] loading pinned INT8 transducer", flush=True)
        sravaani, s_load = pilot.load_sravaani()
        s_pred = pilot.run_sravaani(sravaani, rows)
        del sravaani
        gc.collect()

        print("[IndicConformer] loading shared multilingual INT8 CTC models", flush=True)
        i_pred, i_assets = load_broad_models(rows)
    finally:
        pilot.LANGS = original_langs

    expected = SAMPLES_PER_LANGUAGE * len(LANGUAGES)
    for name, predictions in [
        ("Pravega greedy", p_greedy), ("Pravega beam+LM", p_beam),
        ("SraVaani INT8", s_pred), ("IndicConformer INT8", i_pred),
    ]:
        if len(predictions) != expected:
            raise RuntimeError(f"{name} returned {len(predictions)}/{expected} predictions")
    if not (len({r["audio_sha256"] for r in p_greedy}) == len(p_greedy)
            == len({r["audio_sha256"] for r in p_beam})
            == len({r["audio_sha256"] for r in s_pred})
            == len({r["audio_sha256"] for r in i_pred})):
        raise RuntimeError("Duplicate waveform hash in a model prediction set")

    summaries = {
        "Pravega_greedy": compact_summary(pilot.summarize(p_greedy)),
        "Pravega_beam_LM": compact_summary(pilot.summarize(p_beam)),
        "SraVaani_INT8": compact_summary(pilot.summarize(s_pred)),
        "IndicConformer_INT8_CTC": compact_summary(pilot.summarize(i_pred)),
    }
    comparisons = {
        "IndicConformer_minus_Pravega_greedy": pilot.paired_model_delta(
            p_greedy, i_pred, seed=20261251, model_a="Pravega greedy",
            model_b="IndicConformer INT8"),
        "IndicConformer_minus_Pravega_beam_LM": pilot.paired_model_delta(
            p_beam, i_pred, seed=20261253, model_a="Pravega beam+LM",
            model_b="IndicConformer INT8"),
        "SraVaani_minus_Pravega_greedy": pilot.paired_model_delta(
            p_greedy, s_pred, seed=20261255, model_a="Pravega greedy",
            model_b="SraVaani INT8"),
        "SraVaani_minus_Pravega_beam_LM": pilot.paired_model_delta(
            p_beam, s_pred, seed=20261257, model_a="Pravega beam+LM",
            model_b="SraVaani INT8"),
        "IndicConformer_minus_SraVaani": pilot.paired_model_delta(
            s_pred, i_pred, seed=20261259, model_a="SraVaani INT8",
            model_b="IndicConformer INT8"),
    }

    write_jsonl(OUT / "predictions.jsonl", p_greedy + p_beam + s_pred + i_pred)
    metrics = {
        "status": "completed",
        "dataset": "google/fleurs",
        "dataset_revision": pilot.FLEURS_REV,
        "split": "validation only",
        "test_split_accessed": False,
        "sample": {
            "method": "seeded uniform reservoir over each entire validation stream",
            "seed": 20261229,
            "clips_per_language": SAMPLES_PER_LANGUAGE,
            "total_clips": expected,
            "languages": list(LANGUAGES),
            "speaker_ids_available": any(r.get("speaker_id") is not None for r in rows),
            "exact_waveform_pairing": True,
        },
        "models": {
            "pravega": {
                "repo": pilot.PRAVEGA, "revision": pilot.PRAVEGA_REV,
                "load_seconds": p_load, "weights_sha256": p_sha,
                "beam_lm_asset_sha256": p_lm_sha,
            },
            "sravaani": {
                "repo": pilot.SRAVAANI, "revision": pilot.SRAVAANI_REV,
                "license": "MIT third-party Sherpa conversion",
                "load_seconds": s_load, "asset_sha256": pilot.EXPECTED,
            },
            "indicconformer": {
                "repo": REPO, "revision": REVISION,
                "license": "Apache-2.0 repository; AI4Bharat upstream model MIT",
                "inference": "Sherpa-ONNX OfflineRecognizer.from_nemo_ctc",
                "threads": THREADS, "assets": i_assets,
            },
        },
        "summaries": summaries,
        "paired_comparisons": comparisons,
        "notes": [
            "All systems evaluated on the exact same 240 FLEURS validation clips and references.",
            "Exact audio identity is enforced by unique waveform SHA-256 sets.",
            "Pinned FLEURS revision exposes no speaker IDs; bootstrap intervals are clip-level, stratified within language.",
            "FLEURS validation is development evidence; FLEURS test remains sealed.",
            "The benchmark does not establish quality on spontaneous, noisy or code-switched speech.",
            "No source audio or model weights are uploaded as artifacts.",
        ],
    }
    (OUT / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    labels = ["Pravega greedy", "Pravega beam+LM", "SraVaani INT8", "IndicConformer INT8"]
    lines = [
        "# SOVEREIGN IndicConformer vs SraVaani — eight-language CPU pilot", "",
        "FLEURS validation only; 30 seeded reservoir-sampled clips per language.", "",
        "| Model | Micro WER | Micro CER | Macro WER | Macro CER | Median latency | Median RTF |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label in labels:
        s = summaries[label.replace(" ", "_").replace("+", "_").replace("-", "_")] if False else None
    for label, key in [
        ("Pravega greedy", "Pravega_greedy"),
        ("Pravega beam+LM", "Pravega_beam_LM"),
        ("SraVaani INT8", "SraVaani_INT8"),
        ("IndicConformer INT8", "IndicConformer_INT8_CTC"),
    ]:
        s = summaries[key]
        lines.append(
            f"| {label} | {s['micro_WER']:.2f}% | {s['micro_CER']:.2f}% | "
            f"{s['macro_WER']:.2f}% | {s['macro_CER']:.2f}% | "
            f"{s['median_latency_seconds']:.3f}s | {s['median_RTF']:.4f} |"
        )
    for label, key in [
        ("IndicConformer minus Pravega greedy", "IndicConformer_minus_Pravega_greedy"),
        ("IndicConformer minus Pravega beam+LM", "IndicConformer_minus_Pravega_beam_LM"),
        ("IndicConformer minus SraVaani", "IndicConformer_minus_SraVaani"),
    ]:
        c = comparisons[key]
        lines += ["", f"## {label}", "", "| Metric | Delta (pp) | 95% CI |", "|---|---:|---:|"]
        for metric, title in [
            ("micro_WER_pp", "Micro WER"), ("micro_CER_pp", "Micro CER"),
            ("macro_WER_pp", "Macro WER"), ("macro_CER_pp", "Macro CER"),
        ]:
            ci = c["bootstrap_95_ci"][metric]
            lines.append(
                f"| {title} | {c['point_estimate'][metric]:.2f} | "
                f"[{ci[0]:.2f}, {ci[1]:.2f}] |"
            )
    lines += [
        "", "## Per-language results", "",
        "| Language | IndicConformer WER | IndicConformer CER | SraVaani WER | SraVaani CER | Pravega beam WER | Pravega beam CER |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for language in LANGUAGES:
        i = summaries["IndicConformer_INT8_CTC"]["by_language"][language]
        s = summaries["SraVaani_INT8"]["by_language"][language]
        p = summaries["Pravega_beam_LM"]["by_language"][language]
        lines.append(
            f"| {language} | {i['WER']:.2f}% | {i['CER']:.2f}% | "
            f"{s['WER']:.2f}% | {s['CER']:.2f}% | {p['WER']:.2f}% | {p['CER']:.2f}% |"
        )
    lines += [
        "", "This is validation-set development evidence, not a final independent estimate. Do not promote a new default route without reviewing the paired intervals and testing on an independent speaker-disjoint set.", ""
    ]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"summaries": summaries, "paired_comparisons": comparisons},
                     ensure_ascii=False, indent=2), flush=True)
    print("[done] wrote 8-language matched INT8 comparison", flush=True)


if __name__ == "__main__":
    main()
