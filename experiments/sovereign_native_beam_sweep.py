#!/usr/bin/env python3
"""Language-specific SOVEREIGN native beam sweep with disjoint tuning/test slices.

The first 30 clips per language are the historical held-out benchmark manifest.
The next 30 clips per language are used only to select a beam size from a
predeclared candidate set. The selected per-language beams are evaluated on
the original 90-clip manifest. Outputs contain aggregates and audio hashes only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import soundfile as sf

from benchmark_indic_competitors import (
    LANGUAGES,
    bootstrap_delta,
    read_audio,
    score_rows,
    sha256_manifest,
)
from sovereign_fast.tinyasr_capi import TinyASRPack

EXPECTED_TEST_MANIFEST = (
    "f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d"
)
CANDIDATE_BEAMS = (1, 2, 4, 6, 8)
LANGUAGE_NAMES = {"as": "assamese", "bn": "bengali", "or": "odia"}


def load_disjoint_slices(validation_dir: Path, summary_path: Path):
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("publisher_test_split_accessed") is not False:
        raise RuntimeError("FLEURS materializer did not confirm publisher TEST exclusion")
    if summary.get("total_examples") != 180:
        raise RuntimeError(f"Expected exactly 180 clips; got {summary.get('total_examples')}")

    test_samples, tune_samples = {}, {}
    for language in LANGUAGES:
        manifest = validation_dir / "manifests" / "validation" / f"{language}.jsonl"
        rows = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            audio = Path(row["audio_filepath"]).resolve()
            if not audio.is_file():
                raise FileNotFoundError(audio)
            info = sf.info(audio)
            if info.samplerate != 16000 or info.channels != 1:
                raise ValueError(f"Expected mono 16 kHz WAV: {audio}")
            rows.append({
                "audio_path": audio,
                "text": str(row["text"]),
                "duration": float(row["duration"]),
                "audio_sha256": str(row["audio_sha256"]).lower(),
            })
        if len(rows) != 60:
            raise RuntimeError(f"Expected 60 rows for {language}; got {len(rows)}")
        test_samples[language] = rows[:30]
        tune_samples[language] = rows[30:]

    test_hashes = {
        row["audio_sha256"] for language in LANGUAGES for row in test_samples[language]
    }
    tune_hashes = {
        row["audio_sha256"] for language in LANGUAGES for row in tune_samples[language]
    }
    if len(test_hashes) != 90 or len(tune_hashes) != 90:
        raise RuntimeError("Expected 90 unique test hashes and 90 unique tuning hashes")
    if test_hashes.intersection(tune_hashes):
        raise RuntimeError("Tuning clips overlap the historical benchmark clips")

    test_manifest_hash = sha256_manifest(test_samples)
    if test_manifest_hash != EXPECTED_TEST_MANIFEST:
        raise RuntimeError(
            "Historical held-out manifest changed: "
            f"expected {EXPECTED_TEST_MANIFEST}, got {test_manifest_hash}"
        )
    tune_manifest_hash = sha256_manifest(tune_samples)
    return test_samples, tune_samples, test_manifest_hash, tune_manifest_hash


def transcribe_rows(pack, samples, beams):
    rows = []
    for language in LANGUAGES:
        beam = int(beams[language])
        for item in samples[language]:
            audio = read_audio(item["audio_path"])
            started = time.perf_counter()
            hypothesis = pack.transcribe(
                audio,
                language,
                beam=beam,
                chunk_samples=80000,
            )
            latency = time.perf_counter() - started
            rows.append({
                "language": language,
                "reference": item["text"],
                "hypothesis": str(hypothesis or ""),
                "duration": item["duration"],
                "latency_seconds": latency,
                "audio_sha256": item["audio_sha256"],
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--validation-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    test_samples, tune_samples, test_manifest, tune_manifest = load_disjoint_slices(
        args.validation_dir.resolve(), args.validation_summary.resolve()
    )
    native_root = args.native_root.resolve()
    import sys
    sys.path.insert(0, str(native_root))
    # The module path is resolved from the native bundle added by the workflow.
    from sovereign_fast.tinyasr_capi import TinyASRPack as _Pack
    pack_lib = native_root / "lib" / "libsovereign_tinyasr.so"
    models = native_root / "models"
    import gzip
    model_gz = models / "gu-bn-pa-si-or-as.tzf.gz"
    vad_gz = models / "silero_vad.onnx.gz"
    model_path = models / "gu-bn-pa-si-or-as-beam-sweep.tzf"
    vad_path = models / "silero_vad-beam-sweep.onnx"
    for source, destination in ((model_gz, model_path), (vad_gz, vad_path)):
        if not destination.exists():
            with gzip.open(source, "rb") as inp, destination.open("wb") as out:
                while True:
                    block = inp.read(1024 * 1024)
                    if not block:
                        break
                    out.write(block)

    tune_results = {}
    selected = {}
    with _Pack(pack_lib, model_path, vad_path, threads=2) as pack:
        available = {language.lower() for language in pack.languages}
        if not set(LANGUAGES).issubset(available):
            raise RuntimeError(f"Native pack missing target languages: {available}")

        # Beam sizes are selected only on the disjoint 90-clip tuning slice.
        for beam in CANDIDATE_BEAMS:
            result_rows = transcribe_rows(pack, tune_samples, {
                language: beam for language in LANGUAGES
            })
            metrics, _ = score_rows(result_rows)
            tune_results[str(beam)] = {
                "macro_wer": metrics["macro_wer"],
                "macro_cer": metrics["macro_cer"],
                "mean_latency_seconds": metrics["mean_latency_seconds"],
                "real_time_factor": metrics["real_time_factor"],
                "languages": {
                    language: {
                        "wer": metrics["languages"][language]["wer"],
                        "cer": metrics["languages"][language]["cer"],
                        "mean_latency_seconds": metrics["languages"][language]["mean_latency_seconds"],
                    }
                    for language in LANGUAGES
                },
            }

        for language in LANGUAGES:
            choices = []
            for beam in CANDIDATE_BEAMS:
                cell = tune_results[str(beam)]["languages"][language]
                choices.append((cell["wer"], cell["mean_latency_seconds"], beam))
            # WER is primary; latency breaks exact/near-exact WER ties only.
            selected[language] = int(min(choices, key=lambda x: (round(x[0], 8), x[1]))[2])

        # Evaluate the fixed beam-4 baseline and the per-language-selected candidate
        # on the original 90-clip manifest, which was not used for tuning.
        baseline_rows = transcribe_rows(pack, test_samples, {
            language: 4 for language in LANGUAGES
        })
        candidate_rows = transcribe_rows(pack, test_samples, selected)

    baseline_metrics, baseline_scored = score_rows(baseline_rows)
    candidate_metrics, candidate_scored = score_rows(candidate_rows)
    paired = bootstrap_delta(baseline_scored, candidate_scored, iterations=2000)

    comparison_by_language = {}
    for language in LANGUAGES:
        base = baseline_metrics["languages"][language]
        cand = candidate_metrics["languages"][language]
        comparison_by_language[language] = {
            "baseline_beam": 4,
            "selected_beam": selected[language],
            "baseline_wer": base["wer"],
            "candidate_wer": cand["wer"],
            "wer_delta_pp": 100.0 * (cand["wer"] - base["wer"]),
            "baseline_cer": base["cer"],
            "candidate_cer": cand["cer"],
            "cer_delta_pp": 100.0 * (cand["cer"] - base["cer"]),
            "baseline_mean_latency_seconds": base["mean_latency_seconds"],
            "candidate_mean_latency_seconds": cand["mean_latency_seconds"],
        }

    report = {
        "status": "completed",
        "experiment": "SOVEREIGN per-language native beam sweep",
        "native_runtime": "pinned TinyASR C API, INT4, 2 CPU threads, chunk_samples=80000",
        "candidate_beams": list(CANDIDATE_BEAMS),
        "selection_rule": "Choose the lowest per-language WER on the disjoint 30-clip tuning slice; latency breaks exact WER ties.",
        "test_examples": 90,
        "tuning_examples": 90,
        "clips_per_language_per_slice": 30,
        "test_manifest_sha256": test_manifest,
        "tuning_manifest_sha256": tune_manifest,
        "test_hashes_overlap_tuning_hashes": False,
        "publisher_test_split_accessed": False,
        "tuning_results": tune_results,
        "selected_beam_by_language": selected,
        "heldout_test": {
            "baseline_beam4": baseline_metrics,
            "selected_language_beams": candidate_metrics,
            "paired_delta_vs_beam4": paired,
            "per_language_comparison": comparison_by_language,
        },
        "privacy": "Only aggregate metrics and audio hashes are written; no raw audio, transcripts or per-utterance hypotheses are persisted.",
        "promotion_eligible": False,
        "interpretation": "A small decoder-selection experiment. A positive held-out result is a research signal only; larger speaker-disjoint natural-speech validation is still required.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"],
        "test_manifest_sha256": test_manifest,
        "tuning_manifest_sha256": tune_manifest,
        "selected_beam_by_language": selected,
        "baseline_macro_wer_pct": round(100 * baseline_metrics["macro_wer"], 3),
        "candidate_macro_wer_pct": round(100 * candidate_metrics["macro_wer"], 3),
        "candidate_minus_baseline_wer_delta_pp": round(
            paired["candidate_minus_sovereign_macro_wer_delta"] * 100, 3
        ),
        "wer_ci_pp": [round(x * 100, 3) for x in paired["macro_wer_delta_95pct_ci"]],
    }), flush=True)


if __name__ == "__main__":
    main()
