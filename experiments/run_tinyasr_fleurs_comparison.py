#!/usr/bin/env python3
"""Matched, CPU-only TinyASR comparison on the pinned four-language FLEURS DEV."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

from run_fleurs_validation_four_language import (  # noqa: E402
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_REVISION,
    DATASET_SPLIT,
    LANGUAGES,
    aggregate,
    audio_to_array,
    load_fleurs_samples,
    normalize_text,
    paired_sentence_bootstrap,
    score_pair,
    source_audio_sha256,
    _load_indicconformer_int8,
    _transcribe_indicconformer_int8,
)
from sovereign_fast.transcribe import (  # noqa: E402
    INDICCONFORMER_REV,
    PRAVEGA_REV,
    load_pravega,
    transcribe_one,
)
from sovereign_fast.tinyasr_capi import TinyASRPack  # noqa: E402
from tinyasr_unicode_diagnostics import (  # noqa: E402
    aggregate_unicode_profiles,
    unicode_error_profile,
)

TINYASR_RUNTIME_COMMIT = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
TINYASR_WEIGHTS_REPO = "TelegramMessenger/TinyASR"
TINYASR_WEIGHTS_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
TINYASR_API_VERSION = 10

LANGUAGE_CODES = {
    "assamese": "as",
    "bengali": "bn",
    "hindi": "hi",
    "odia": "or",
}

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_pack_paths(models_dir: Path) -> tuple[Path, Path, Path]:
    paths = (
        models_dir / "gu-bn-pa-si-or-as.tzf",
        models_dir / "hi-mr-ur.tzf",
        models_dir / "silero_vad.onnx",
    )
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing uncompressed TinyASR model assets: {missing}")
    return paths


def load_asset_checksum_manifest(models_dir: Path, paths: tuple[Path, Path, Path]) -> dict:
    manifest_path = models_dir / "asset_checksums.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing checksum manifest created by the pinned download step: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("repository") != TINYASR_WEIGHTS_REPO:
        raise ValueError("TinyASR asset checksum manifest has an unexpected repository")
    if manifest.get("revision") != TINYASR_WEIGHTS_REVISION:
        raise ValueError("TinyASR asset checksum manifest has an unexpected model revision")
    entries = manifest.get("assets")
    if not isinstance(entries, dict):
        raise ValueError("TinyASR asset checksum manifest lacks an assets object")
    for path in paths:
        record = entries.get(path.name)
        if not isinstance(record, dict):
            raise ValueError(f"TinyASR checksum manifest is missing {path.name}")
        actual = sha256_file(path)
        if record.get("sha256") != actual or record.get("bytes") != path.stat().st_size:
            raise ValueError(f"TinyASR asset changed after checksum capture: {path.name}")
    return manifest


def _audio_samples(samples_by_language, soundfile):
    selected = {}
    for language_info in LANGUAGES.values():
        language = language_info["name"]
        if language not in samples_by_language:
            raise ValueError(f"FLEURS sample loader did not return {language}")
        rows = []
        seen = set()
        for row in samples_by_language[language]:
            audio_hash = source_audio_sha256(row["audio"])
            if audio_hash in seen:
                raise ValueError(f"Duplicate FLEURS validation audio in {language}")
            seen.add(audio_hash)
            audio = np.ascontiguousarray(
                audio_to_array(row["audio"], soundfile), dtype=np.float32
            )
            duration = float(audio.size) / 16_000.0
            if duration <= 0:
                raise ValueError(f"Empty FLEURS clip in {language}")
            rows.append({
                "language": language,
                "sentence_group_id": str(row["id"]),
                "audio_sha256": audio_hash,
                "reference": str(row["transcription"]),
                "audio": audio,
                "audio_seconds": duration,
            })
        selected[language] = rows
    return selected


def _record(scored, model_name, item, hypothesis, latency):
    counts = score_pair(item["reference"], hypothesis)
    # Diagnostics use the same normalized text as the shared evaluator. Only
    # grapheme-category counts are retained; reference/hypothesis strings are
    # never added to the result rows or uploaded.
    profile = unicode_error_profile(
        normalize_text(item["reference"]),
        normalize_text(hypothesis),
    )
    scored[model_name].append({
        **counts,
        "language": item["language"],
        "sentence_group_id": item["sentence_group_id"],
        "audio_sha256": item["audio_sha256"],
        "latency_seconds": float(latency),
        "audio_seconds": float(item["audio_seconds"]),
        "unicode_error_profile": profile,
    })


def run_smoke(library_path: Path, models_dir: Path, threads: int) -> dict:
    group_1, group_2, vad = require_pack_paths(models_dir)
    asset_manifest = load_asset_checksum_manifest(models_dir, (group_1, group_2, vad))
    results = {}
    for pack_name, pack_path, requested in (
        ("indic-1", group_1, ("as", "bn", "or")),
        ("indic-2", group_2, ("hi",)),
    ):
        started = time.perf_counter()
        with TinyASRPack(
            library_path, pack_path, vad, threads=threads
        ) as model:
            if int(model.lib.sovereign_tinyasr_version()) != TINYASR_API_VERSION:
                raise RuntimeError("TinyASR C API version mismatch")
            available = {code.lower() for code in model.languages}
            missing = sorted(set(requested) - available)
            if missing:
                raise RuntimeError(f"{pack_name} lacks expected language codes: {missing}")
            # Silence is a plumbing check only; it must not be treated as an
            # accuracy example or saved in benchmark outputs.
            for code in requested:
                text = model.transcribe(
                    np.zeros(16_000, dtype=np.float32), code, beam=4
                )
                if not isinstance(text, str):
                    raise RuntimeError("TinyASR returned a non-string smoke result")
            results[pack_name] = {
                "requested_languages": list(requested),
                "model_languages": list(model.languages),
                "load_and_smoke_seconds": round(time.perf_counter() - started, 3),
                "model_sha256": sha256_file(pack_path),
            }
    return {
        "status": "passed",
        "tinyasr_c_api_version": TINYASR_API_VERSION,
        "packs": results,
        "vad_sha256": sha256_file(vad),
        "synthetic_audio_used_for_smoke_only": True,
        "synthetic_audio_in_benchmark": False,
    }


def run_benchmark(
    *,
    library_path: Path,
    models_dir: Path,
    output_dir: Path,
    sample_count: int,
    seed: int,
    threads: int,
    bootstrap_replicates: int,
) -> dict:
    if sample_count < 10 or sample_count > 100:
        raise ValueError("sample_count must be between 10 and 100")
    if not 1 <= threads <= 16:
        raise ValueError("threads must be between 1 and 16")
    if bootstrap_replicates < 100:
        raise ValueError("bootstrap_replicates must be at least 100")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output_dir}")

    group_1, group_2, vad = require_pack_paths(models_dir)
    asset_manifest = load_asset_checksum_manifest(models_dir, (group_1, group_2, vad))
    import soundfile

    # This is the same deterministic reservoir and seed convention used by
    # the established SOVEREIGN FLEURS benchmark. Only publisher VALIDATION
    # is opened. No publisher TEST examples are loaded or enumerated.
    samples_by_language, publisher_rows_seen = load_fleurs_samples(sample_count, seed)
    selected = _audio_samples(samples_by_language, soundfile)

    scored = {
        "pravega_beam": [],
        "indicconformer_int8_ctc": [],
        "tinyasr_int4": [],
    }
    model_load_seconds = {
        "pravega_beam": {},
        "indicconformer_int8_ctc": None,
        "tinyasr_int4": {},
    }

    # Baseline: the same pinned SOVEREIGN Pravega full-context beam+LM route.
    for language, rows in selected.items():
        start_load = time.perf_counter()
        model, _ = load_pravega(language, "beam", threads, offline=False)
        model_load_seconds["pravega_beam"][language] = time.perf_counter() - start_load
        route = {"backend": "pravega", "decoder": "beam", "language": language}
        try:
            for item in rows:
                hypothesis, elapsed, _ = transcribe_one(
                    model, route, item["audio"], item["audio_seconds"]
                )
                _record(scored, "pravega_beam", item, hypothesis, elapsed)
        finally:
            del model

    # Current SOVEREIGN IndicConformer challenger, evaluated on exactly the
    # same in-memory waveforms and references as TinyASR and Pravega.
    start_load = time.perf_counter()
    indicconformer = _load_indicconformer_int8(offline=False)
    model_load_seconds["indicconformer_int8_ctc"] = time.perf_counter() - start_load
    try:
        for language, rows in selected.items():
            for item in rows:
                hypothesis, elapsed = _transcribe_indicconformer_int8(
                    indicconformer, item["audio"], language, "ctc"
                )
                _record(scored, "indicconformer_int8_ctc", item, hypothesis, elapsed)
    finally:
        del indicconformer

    # TinyASR native full-context file API, beam width 4. Packs are loaded
    # one at a time; the Hindi pack is separate from the Assamese/Bengali/Odia
    # pack. No language-detection model is required because the benchmark
    # supplies the known language from the FLEURS config.
    for pack_name, pack_path, languages in (
        ("gu-bn-pa-si-or-as.tzf", group_1, ("assamese", "bengali", "odia")),
        ("hi-mr-ur.tzf", group_2, ("hindi",)),
    ):
        start_load = time.perf_counter()
        with TinyASRPack(
            library_path, pack_path, vad, threads=threads
        ) as tinyasr:
            elapsed_load = time.perf_counter() - start_load
            model_load_seconds["tinyasr_int4"][pack_name] = elapsed_load
            available = {code.lower() for code in tinyasr.languages}
            for language in languages:
                code = LANGUAGE_CODES[language]
                if code.lower() not in available:
                    raise RuntimeError(
                        f"TinyASR pack {pack_name} does not include {language} ({code})"
                    )
                for item in selected[language]:
                    started = time.perf_counter()
                    hypothesis = tinyasr.transcribe(
                        item["audio"], code, beam=4
                    )
                    inference_seconds = time.perf_counter() - started
                    _record(
                        scored, "tinyasr_int4", item,
                        hypothesis, inference_seconds
                    )

    metrics = {name: aggregate(rows) for name, rows in scored.items()}
    unicode_diagnostics = {
        name: aggregate_unicode_profiles(rows)
        for name, rows in scored.items()
    }
    paired_vs_pravega = paired_sentence_bootstrap(
        scored, baseline="pravega_beam",
        replicates=bootstrap_replicates, seed=seed + 991,
    )
    paired_vs_indicconformer = paired_sentence_bootstrap(
        scored, baseline="indicconformer_int8_ctc",
        replicates=bootstrap_replicates, seed=seed + 1991,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "completed",
        "protocol": "SOVEREIGN matched-audio TinyASR FLEURS validation comparison",
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "split": DATASET_SPLIT,
            "license": DATASET_LICENSE,
            "sample_count_per_language": sample_count,
            "seed": seed,
            "publisher_rows_seen": publisher_rows_seen,
            "language_configs": {
                info["name"]: config for config, info in LANGUAGES.items()
            },
            "speaker_ids_available": False,
        },
        "models": [
            "pravega_beam",
            "indicconformer_int8_ctc",
            "tinyasr_int4",
        ],
        "model_revisions": {
            "pravega_beam": PRAVEGA_REV,
            "indicconformer_int8_ctc": INDICCONFORMER_REV,
            "tinyasr_runtime_commit": TINYASR_RUNTIME_COMMIT,
            "tinyasr_weights_repository": TINYASR_WEIGHTS_REPO,
            "tinyasr_weights_revision": TINYASR_WEIGHTS_REVISION,
            "tinyasr_api_version": TINYASR_API_VERSION,
        },
        "tinyasr_license": {
            "runtime": "Apache-2.0",
            "weights_model_card": "Apache-2.0",
            "training_data_attribution": "YODAS v3, CC-BY-3.0 as declared by upstream model card",
            "upstream_license_snapshot": "https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/LICENSE",
            "weight_pack_attribution": "https://huggingface.co/TelegramMessenger/TinyASR",
            "license_review_note": "Pin is after the upstream Apache-2.0 license change; redistributing modified runtime/weights requires preserving applicable Apache notices and dataset attribution.",
        },
        "tinyasr_inference": {
            "format": "quantized INT4 TZF",
            "api": "official C API via a minimal local ctypes bridge",
            "mode": "full-context file recognition",
            "beam_width": 4,
            "sample_rate_hz": 16000,
            "threads": threads,
            "language_codes": LANGUAGE_CODES,
            "pack_files": [group_1.name, group_2.name],
            "silero_vad_file": vad.name,
            "asset_checksum_manifest": asset_manifest,
            "pack_sha256_uncompressed": {
                group_1.name: sha256_file(group_1),
                group_2.name: sha256_file(group_2),
                vad.name: sha256_file(vad),
            },
            "pack_bytes": {
                group_1.name: group_1.stat().st_size,
                group_2.name: group_2.stat().st_size,
                vad.name: vad.stat().st_size,
            },
        },
        "model_load_seconds": model_load_seconds,
        "metrics": metrics,
        "unicode_error_diagnostics": unicode_diagnostics,
        "paired_sentence_group_bootstrap_vs_pravega": paired_vs_pravega,
        "paired_sentence_group_bootstrap_vs_indicconformer_ctc": paired_vs_indicconformer,
        "test_accessed": False,
        "speaker_disjoint": False,
        "uncertainty_unit": "FLEURS sentence-group IDs; these are not speakers",
        "audio_uploaded": False,
        "reference_transcripts_uploaded": False,
        "hypotheses_uploaded": False,
        "per_clip_predictions_uploaded": False,
        "limitations": [
            "FLEURS validation is read speech, not spontaneous or conversational speech.",
            "FLEURS rows do not provide reliable speaker IDs; uncertainty is sentence-group, not speaker-cluster.",
            "This is a development comparison and cannot replace speaker-safe natural-speech evaluation.",
            "TinyASR language selection is explicit; automatic language identification is not part of this comparison.",
            "TinyASR is evaluated with its full-context file API and beam width 4; live streaming latency is not measured.",
            "Only four of the roughly 75 TinyASR language/script variants are evaluated here.",
            "No model is promoted and no default runtime route is changed by this experiment.",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-count-per-language", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()

    try:
        if args.smoke_only:
            result = run_smoke(args.library, args.models_dir, args.threads)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        report = run_benchmark(
            library_path=args.library,
            models_dir=args.models_dir,
            output_dir=args.out_dir,
            sample_count=args.sample_count_per_language,
            seed=args.seed,
            threads=args.threads,
            bootstrap_replicates=args.bootstrap_replicates,
        )
        print(json.dumps({
            "status": report["status"],
            "models": report["models"],
            "macro_WER_percent": {
                name: 100.0 * value["macro_WER"]
                for name, value in report["metrics"].items()
            },
            "macro_CER_percent": {
                name: 100.0 * value["macro_CER"]
                for name, value in report["metrics"].items()
            },
            "test_accessed": report["test_accessed"],
            "speaker_disjoint": report["speaker_disjoint"],
            "output": str(args.out_dir / "summary.json"),
        }, ensure_ascii=False, indent=2))
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f"tinyasr-benchmark: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
