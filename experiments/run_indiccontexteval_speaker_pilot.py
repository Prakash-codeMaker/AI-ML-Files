#!/usr/bin/env python3
"""Speaker-grouped CPU ASR pilot on IndicContextEval Bengali, Hindi and Odia."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import run_fleurs_validation_four_language as fleurs
from experiments import tinyasr_runtime
from sovereign_fast.transcribe import PRAVEGA_REV, load_pravega, transcribe_one

DATASET_ID = "ai4bharat/IndicContextEval"
DATASET_REVISION = "d9c03758652771b6ac9dc98d06a5ba6e15c6bd5a"
GITHUB_README_REVISION = "fe8f683740d6b3d814d8f671d9786ddc37da47c5"
TARGET_LANGUAGES = ("bengali", "hindi", "odia")
LANGUAGE_SPLITS = {"bengali": "Bengali", "hindi": "Hindi", "odia": "Odia"}
LANGUAGE_CODES = {"bengali": "bn", "hindi": "hi", "odia": "or"}
SEED = 20261229
BOOTSTRAP_REPLICATES = 2000
SAMPLE_STRATA = ("Read", "Extempore")


def _stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _segment_key(row: dict[str, Any], language: str) -> str:
    raw = row.get("file_name") or row.get("audio_path")
    if not raw:
        raise ValueError(f"{language}: row has neither file_name nor audio_path")
    return _stable_hash(f"{language}|{raw}")


def _speaker_stratum(row: dict[str, Any]) -> tuple[bool, str]:
    code_mixing = row.get("code_mixing")
    if not isinstance(code_mixing, bool):
        raise ValueError("code_mixing must be a boolean")
    speech_style = str(row.get("speech_style") or "").strip()
    if speech_style not in SAMPLE_STRATA:
        raise ValueError(f"Unexpected speech_style: {speech_style!r}")
    return code_mixing, speech_style


def _select_speaker_balanced_rows(*, max_speakers_per_language: int, seed: int,
                                  offline: bool = False) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Stream target-language splits and retain one deterministic row per speaker/stratum."""
    from datasets import Audio, load_dataset

    all_rows: dict[str, dict[tuple[str, bool, str], dict[str, Any]]] = {}
    speaker_priority: dict[str, dict[str, str]] = {}
    source_counts: dict[str, dict[str, Any]] = {}

    for language in TARGET_LANGUAGES:
        split_name = LANGUAGE_SPLITS[language]
        stream = load_dataset(
            DATASET_ID,
            split=split_name,
            streaming=True,
            revision=DATASET_REVISION,
        )
        stream = stream.cast_column("audio", Audio(decode=False))
        winners: dict[tuple[str, bool, str], dict[str, Any]] = {}
        priorities: dict[str, str] = {}
        rows_seen = 0

        for row in stream:
            rows_seen += 1
            speaker_id = str(row.get("speaker_id") or "").strip()
            if not speaker_id:
                continue
            if not row.get("reference_text_no_tags") or not row.get("reference_text_no_brackets"):
                continue
            code_mixing, speech_style = _speaker_stratum(row)
            segment_key = _segment_key(row, language)
            priority = _stable_hash(f"{seed}|{language}|{speaker_id}")
            priorities[speaker_id] = priority
            stratum_key = (speaker_id, code_mixing, speech_style)
            candidate_priority = _stable_hash(f"{seed}|{language}|{speaker_id}|{code_mixing}|{speech_style}|{segment_key}")
            existing = winners.get(stratum_key)
            if existing is None or candidate_priority < existing["_selection_priority"]:
                kept = dict(row)
                kept["_segment_key"] = segment_key
                kept["_speaker_id"] = speaker_id
                kept["_code_mixing"] = code_mixing
                kept["_speech_style"] = speech_style
                kept["_selection_priority"] = candidate_priority
                winners[stratum_key] = kept

        if not priorities:
            raise ValueError(f"No rows with usable speaker IDs were found for {language}")
        chosen_speakers = {
            speaker for speaker, _code_mixing, _style in winners
        }
        chosen = sorted(
            chosen_speakers,
            key=lambda speaker: priorities[speaker],
        )[:max_speakers_per_language]
        chosen_set = set(chosen)
        selected = [
            row for (speaker, _code_mixing, _style), row in winners.items()
            if speaker in chosen_set
        ]
        selected.sort(key=lambda row: row["_segment_key"])
        if len(chosen_set) < 10:
            raise ValueError(f"{language}: only {len(chosen_set)} speakers selected; need at least 10")
        if not selected:
            raise ValueError(f"{language}: no usable rows selected")

        code_mix_counts = defaultdict(int)
        style_counts = defaultdict(int)
        for row in selected:
            code_mix_counts[str(row["_code_mixing"]).lower()] += 1
            style_counts[row["_speech_style"]] += 1
        all_rows[language] = {
            (row["_segment_key"], row["_code_mixing"], row["_speech_style"]): row
            for row in selected
        }
        speaker_priority[language] = {speaker: priorities[speaker] for speaker in chosen_set}
        source_counts[language] = {
            "split": split_name,
            "rows_streamed": rows_seen,
            "speakers_available": len(priorities),
            "speakers_selected": len(chosen_set),
            "segments_selected": len(selected),
            "code_mixing_true_segments": code_mix_counts["true"],
            "code_mixing_false_segments": code_mix_counts["false"],
            "speech_style_counts": dict(style_counts),
        }

    samples: dict[str, list[dict[str, Any]]] = {}
    for language, rows_by_key in all_rows.items():
        samples[language] = []
        for row in rows_by_key.values():
            audio_obj = row["audio"]
            if not isinstance(audio_obj, dict) or not (audio_obj.get("bytes") or audio_obj.get("path")):
                raise ValueError(f"{language}: selected audio row has no bytes/path")
            audio, sample_rate = _decode_audio(audio_obj)
            pcm = _resample_16k(audio, sample_rate)
            raw_audio = audio_obj.get("bytes")
            if raw_audio is None and audio_obj.get("path"):
                with open(audio_obj["path"], "rb") as handle:
                    raw_audio = handle.read()
            audio_sha = hashlib.sha256(raw_audio).hexdigest() if raw_audio else hashlib.sha256(pcm.tobytes()).hexdigest()
            sample = {
                "segment_id": row["_segment_key"],
                "speaker_id": row["_speaker_id"],
                "audio": pcm,
                "audio_seconds": len(pcm) / 16000,
                "audio_sha256": audio_sha,
                "reference_no_tags": str(row["reference_text_no_tags"]),
                "reference_no_brackets": str(row["reference_text_no_brackets"]),
                "code_mixing": row["_code_mixing"],
                "speech_style": row["_speech_style"],
                "domain": str(row.get("domain_name") or "unspecified"),
            }
            samples[language].append(sample)

    manifest = {
        "dataset_id": DATASET_ID,
        "revision": DATASET_REVISION,
        "github_readme_revision": GITHUB_README_REVISION,
        "license": "CC-BY-4.0",
        "split_policy": "language-named public benchmark splits; no train/dev/test split used",
        "target_languages": list(TARGET_LANGUAGES),
        "sample_seed": seed,
        "max_speakers_per_language": max_speakers_per_language,
        "target_language_stats": source_counts,
        "privacy_note": "Speaker IDs are used in memory for stratification/bootstrap only and are never written to artifacts.",
        "uncertainty_note": "Speaker-cluster bootstrap resamples selected speakers within each language.",
    }
    return samples, manifest


def _decode_audio(audio_obj: dict[str, Any]):
    import numpy as np
    import soundfile as sf

    if audio_obj.get("bytes"):
        source = io.BytesIO(audio_obj["bytes"])
    else:
        source = audio_obj["path"]
    audio, sample_rate = sf.read(source, dtype="float32", always_2d=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError("Selected IndicContextEval audio is empty or non-finite")
    return audio.mean(axis=1).astype(np.float32, copy=False), int(sample_rate)


def _resample_16k(audio, sample_rate: int):
    import numpy as np
    from scipy.signal import resample_poly

    if sample_rate <= 0:
        raise ValueError(f"Invalid audio sample rate: {sample_rate}")
    audio = np.asarray(audio, dtype=np.float32)
    if sample_rate != 16000:
        from math import gcd
        divisor = gcd(sample_rate, 16000)
        audio = resample_poly(audio, 16000 // divisor, sample_rate // divisor)
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise ValueError("Audio resampling produced invalid mono PCM")
    return audio


def _score_prediction(sample: dict[str, Any], hypothesis: str) -> dict[str, Any]:
    native = fleurs.score_pair(sample["reference_no_tags"], hypothesis)
    surface = fleurs.score_pair(sample["reference_no_brackets"], hypothesis)
    clamped_native_errors = min(native["wer_errors"], 2 * native["wer_units"])
    return {
        "native_wer_errors": native["wer_errors"],
        "native_wer_errors_clamped_2x": clamped_native_errors,
        "native_wer_units": native["wer_units"],
        "native_cer_errors": native["cer_errors"],
        "native_cer_units": native["cer_units"],
        "surface_wer_errors": surface["wer_errors"],
        "surface_wer_units": surface["wer_units"],
        "surface_cer_errors": surface["cer_errors"],
        "surface_cer_units": surface["cer_units"],
    }


def _aggregate_rows(rows: list[dict[str, Any]], *, error_key: str, unit_key: str) -> dict[str, Any]:
    errors = sum(row[error_key] for row in rows)
    units = sum(row[unit_key] for row in rows)
    return {"segments": len(rows), "WER": errors / units if units else None}


def _aggregate_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    native = _aggregate_rows(rows, error_key="native_wer_errors_clamped_2x", unit_key="native_wer_units")
    native_raw = _aggregate_rows(rows, error_key="native_wer_errors", unit_key="native_wer_units")
    surface = _aggregate_rows(rows, error_key="surface_wer_errors", unit_key="surface_wer_units")
    native_units = sum(row["native_cer_units"] for row in rows)
    native_cer = sum(row["native_cer_errors"] for row in rows) / native_units if native_units else None
    surface_units = sum(row["surface_cer_units"] for row in rows)
    surface_cer = sum(row["surface_cer_errors"] for row in rows) / surface_units if surface_units else None
    by_language = {}
    for language in TARGET_LANGUAGES:
        subset = [row for row in rows if row["language"] == language]
        if not subset:
            continue
        by_language[language] = {
            "segments": len(subset),
            "speakers": len({row["_speaker_id"] for row in subset}),
            "native_wer_clamped_2x": _aggregate_rows(subset, error_key="native_wer_errors_clamped_2x", unit_key="native_wer_units")["WER"],
            "native_wer_raw": _aggregate_rows(subset, error_key="native_wer_errors", unit_key="native_wer_units")["WER"],
            "native_cer": (
                sum(row["native_cer_errors"] for row in subset) /
                max(1, sum(row["native_cer_units"] for row in subset))
            ),
            "surface_wer": _aggregate_rows(subset, error_key="surface_wer_errors", unit_key="surface_wer_units")["WER"],
            "surface_cer": (
                sum(row["surface_cer_errors"] for row in subset) /
                max(1, sum(row["surface_cer_units"] for row in subset))
            ),
            "latency_seconds_mean": statistics.mean(row["latency_seconds"] for row in subset),
            "RTF_mean": statistics.mean(row["latency_seconds"] / row["audio_seconds"] for row in subset),
        }
    def _slice(slice_rows):
        if not slice_rows:
            return {"segments": 0, "native_wer_clamped_2x": None, "surface_wer": None}
        return {
            "segments": len(slice_rows),
            "native_wer_clamped_2x": _aggregate_rows(slice_rows, error_key="native_wer_errors_clamped_2x", unit_key="native_wer_units")["WER"],
            "surface_wer": _aggregate_rows(slice_rows, error_key="surface_wer_errors", unit_key="surface_wer_units")["WER"],
        }
    return {
        "segments": len(rows),
        "native_wer_clamped_2x_micro": native["WER"],
        "native_wer_raw_micro": native_raw["WER"],
        "native_cer_micro": native_cer,
        "surface_wer_micro": surface["WER"],
        "surface_cer_micro": surface_cer,
        "native_wer_clamped_2x_macro": statistics.mean(
            value["native_wer_clamped_2x"] for value in by_language.values()
        ),
        "native_wer_raw_macro": statistics.mean(
            value["native_wer_raw"] for value in by_language.values()
        ),
        "native_cer_macro": statistics.mean(
            value["native_cer"] for value in by_language.values()
        ),
        "surface_wer_macro": statistics.mean(
            value["surface_wer"] for value in by_language.values()
        ),
        "surface_cer_macro": statistics.mean(
            value["surface_cer"] for value in by_language.values()
        ),
        "by_language": by_language,
        "by_code_mixing": {
            "true": _slice([row for row in rows if row["code_mixing"]]),
            "false": _slice([row for row in rows if not row["code_mixing"]]),
        },
        "by_speech_style": {
            style: _slice([row for row in rows if row["speech_style"] == style])
            for style in SAMPLE_STRATA
        },
        "latency_seconds_mean": statistics.mean(row["latency_seconds"] for row in rows) if rows else None,
        "latency_seconds_p50": statistics.median(row["latency_seconds"] for row in rows) if rows else None,
        "RTF_mean": statistics.mean(row["latency_seconds"] / row["audio_seconds"] for row in rows) if rows else None,
    }


def _speaker_cluster_bootstrap(scored: dict[str, list[dict[str, Any]]], baseline: str,
                               replicates: int, seed: int) -> dict[str, Any]:
    """Paired speaker-cluster bootstrap of clamped native-reference WER improvement."""
    rng = random.Random(seed)
    output = {}
    for candidate, candidate_rows in scored.items():
        if candidate == baseline:
            continue
        language_results = {}
        macro_samples = [[] for _ in range(replicates)]
        for language in TARGET_LANGUAGES:
            base_rows = [row for row in scored[baseline] if row["language"] == language]
            cand_rows = [row for row in candidate_rows if row["language"] == language]
            base_by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
            cand_by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in base_rows:
                base_by_speaker[row["_speaker_id"]].append(row)
            for row in cand_rows:
                cand_by_speaker[row["_speaker_id"]].append(row)
            speakers = sorted(set(base_by_speaker) & set(cand_by_speaker))
            if len(speakers) < 10:
                language_results[language] = {"speakers": len(speakers), "ci": None}
                continue
            deltas = []
            for replicate in range(replicates):
                sampled = [rng.choice(speakers) for _ in speakers]
                base_errors = base_units = cand_errors = cand_units = 0
                for speaker in sampled:
                    for row in base_by_speaker[speaker]:
                        base_errors += row["native_wer_errors_clamped_2x"]
                        base_units += row["native_wer_units"]
                    for row in cand_by_speaker[speaker]:
                        cand_errors += row["native_wer_errors_clamped_2x"]
                        cand_units += row["native_wer_units"]
                base_wer = base_errors / max(1, base_units)
                cand_wer = cand_errors / max(1, cand_units)
                improvement = (base_wer - cand_wer) * 100.0
                deltas.append(improvement)
                macro_samples[replicate].append(improvement)
            deltas.sort()
            language_results[language] = {
                "speakers": len(speakers),
                "mean_improvement_pp": statistics.mean(deltas),
                "ci_95_pp": [
                    deltas[int(0.025 * (len(deltas) - 1))],
                    deltas[int(0.975 * (len(deltas) - 1))],
                ],
            }
        macro = []
        for values in macro_samples:
            if len(values) == len(TARGET_LANGUAGES):
                macro.append(statistics.mean(values))
        macro.sort()
        output[candidate] = {
            "baseline": baseline,
            "metric": "positive values indicate candidate improvement in speaker-resampled clamped native WER",
            "replicates": replicates,
            "per_language": language_results,
            "macro_improvement_pp": statistics.mean(macro) if macro else None,
            "macro_ci_95_pp": (
                [macro[int(0.025 * (len(macro) - 1))], macro[int(0.975 * (len(macro) - 1))]]
                if macro else None
            ),
        }
    return output


def _record_repeatability(
    summary: dict[str, dict[str, dict[str, int]]],
    model_name: str,
    language: str,
    first_hypothesis: str,
    repeated_hypothesis: str,
) -> None:
    """Record equality counts only; never persist either transcript."""
    row = summary.setdefault(model_name, {}).setdefault(
        language, {"tested": 0, "exact_matches": 0, "mismatches": 0}
    )
    row["tested"] += 1
    if first_hypothesis == repeated_hypothesis:
        row["exact_matches"] += 1
    else:
        row["mismatches"] += 1


def run_benchmark(samples_by_language: dict[str, list[dict[str, Any]]], output_dir: Path,
                  models: list[str], *, threads: int, bootstrap_replicates: int,
                  seed: int, offline: bool) -> dict[str, Any]:
    allowed = {"pravega_beam", "indicconformer_int8_ctc", "indicconformer_int8_rnnt", "sravaani15_gguf_q8", "tinyasr_int4"}
    if not models or set(models) - allowed or len(set(models)) != len(models):
        raise ValueError(f"models must be a unique non-empty subset of {sorted(allowed)}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    scored: dict[str, list[dict[str, Any]]] = {model: [] for model in models}
    model_load_seconds = {}
    repeatability: dict[str, dict[str, dict[str, int]]] = {}
    repeatability_samples_per_language = 10
    prediction_path = output_dir / "prediction_metrics.jsonl"
    with prediction_path.open("w", encoding="utf-8") as handle:
        for name in models:
            if name == "pravega_beam":
                for language in TARGET_LANGUAGES:
                    start = time.perf_counter()
                    model, _ = load_pravega(language, "beam", threads, offline)
                    model_load_seconds.setdefault(name, {})[language] = time.perf_counter() - start
                    route = {"backend": "pravega", "decoder": "beam", "language": language}
                    try:
                        for sample_index, sample in enumerate(samples_by_language[language]):
                            hypothesis, elapsed, _ = transcribe_one(
                                model, route, sample["audio"], sample["audio_seconds"]
                            )
                            if sample_index < repeatability_samples_per_language:
                                repeated, _, _ = transcribe_one(
                                    model, route, sample["audio"], sample["audio_seconds"]
                                )
                                _record_repeatability(repeatability, name, language, hypothesis, repeated)
                            counts = _score_prediction(sample, hypothesis)
                            row = {
                                **counts,
                                "language": language,
                                "segment_id": sample["segment_id"],
                                "audio_sha256": sample["audio_sha256"],
                                "code_mixing": sample["code_mixing"],
                                "speech_style": sample["speech_style"],
                                "domain": sample["domain"],
                                "latency_seconds": elapsed,
                                "audio_seconds": sample["audio_seconds"],
                                "_speaker_id": sample["speaker_id"],
                            }
                            scored[name].append(row)
                            handle.write(json.dumps({key: value for key, value in row.items() if not key.startswith("_")}) + "\n")
                    finally:
                        del model
                continue


            if name == "tinyasr_int4":
                runners = {}
                try:
                    for language in TARGET_LANGUAGES:
                        pack_info = tinyasr_runtime.tinyasr_pack_for_language(language)
                        pack_filename = pack_info["pack"]
                        if pack_filename not in runners:
                            load_started = time.perf_counter()
                            runners[pack_filename] = tinyasr_runtime.load_tinyasr_pack(
                                pack_filename,
                                threads=threads,
                                beam=4,
                                offline=offline,
                            )
                            model_load_seconds.setdefault(name, {})[pack_filename] = (
                                time.perf_counter() - load_started
                            )
                        runner = runners[pack_filename]
                        for sample_index, sample in enumerate(samples_by_language[language]):
                            hypothesis, elapsed = runner.transcribe(
                                sample["audio"], pack_info["language_code"]
                            )
                            if sample_index < repeatability_samples_per_language:
                                repeated, _ = runner.transcribe(
                                    sample["audio"], pack_info["language_code"]
                                )
                                _record_repeatability(
                                    repeatability, name, language, hypothesis, repeated
                                )
                            counts = _score_prediction(sample, hypothesis)
                            row = {
                                **counts,
                                "language": language,
                                "segment_id": sample["segment_id"],
                                "audio_sha256": sample["audio_sha256"],
                                "code_mixing": sample["code_mixing"],
                                "speech_style": sample["speech_style"],
                                "domain": sample["domain"],
                                "latency_seconds": elapsed,
                                "audio_seconds": sample["audio_seconds"],
                                "_speaker_id": sample["speaker_id"],
                            }
                            scored[name].append(row)
                            handle.write(
                                json.dumps({
                                    key: value for key, value in row.items()
                                    if not key.startswith("_")
                                }) + "\n"
                            )
                finally:
                    for runner in runners.values():
                        runner.close()
                continue

            start = time.perf_counter()
            if name in {"indicconformer_int8_ctc", "indicconformer_int8_rnnt"}:
                model = fleurs._load_indicconformer_int8(offline, threads)
                model_load_seconds[name] = {"all_languages": time.perf_counter() - start}
                decoder = "ctc" if name.endswith("_ctc") else "rnnt"
                try:
                    for language in TARGET_LANGUAGES:
                        for sample_index, sample in enumerate(samples_by_language[language]):
                            hypothesis, elapsed = fleurs._transcribe_indicconformer_int8(
                                model, sample["audio"], language, decoder
                            )
                            if sample_index < repeatability_samples_per_language:
                                repeated, _ = fleurs._transcribe_indicconformer_int8(
                                    model, sample["audio"], language, decoder
                                )
                                _record_repeatability(repeatability, name, language, hypothesis, repeated)
                            counts = _score_prediction(sample, hypothesis)
                            row = {
                                **counts,
                                "language": language,
                                "segment_id": sample["segment_id"],
                                "audio_sha256": sample["audio_sha256"],
                                "code_mixing": sample["code_mixing"],
                                "speech_style": sample["speech_style"],
                                "domain": sample["domain"],
                                "latency_seconds": elapsed,
                                "audio_seconds": sample["audio_seconds"],
                                "_speaker_id": sample["speaker_id"],
                            }
                            scored[name].append(row)
                            handle.write(json.dumps({key: value for key, value in row.items() if not key.startswith("_")}) + "\n")
                finally:
                    del model
                continue

            model_pack = fleurs._load_sravaani15_gguf(offline, threads)
            model_load_seconds[name] = {"all_languages": time.perf_counter() - start}
            try:
                for language in TARGET_LANGUAGES:
                    for sample_index, sample in enumerate(samples_by_language[language]):
                        hypothesis, elapsed = fleurs._transcribe_sravaani15_gguf(
                            model_pack, sample["audio"]
                        )
                        if sample_index < repeatability_samples_per_language:
                            repeated, _ = fleurs._transcribe_sravaani15_gguf(
                                model_pack, sample["audio"]
                            )
                            _record_repeatability(repeatability, name, language, hypothesis, repeated)
                        counts = _score_prediction(sample, hypothesis)
                        row = {
                            **counts,
                            "language": language,
                            "segment_id": sample["segment_id"],
                            "audio_sha256": sample["audio_sha256"],
                            "code_mixing": sample["code_mixing"],
                            "speech_style": sample["speech_style"],
                            "domain": sample["domain"],
                            "latency_seconds": elapsed,
                            "audio_seconds": sample["audio_seconds"],
                            "_speaker_id": sample["speaker_id"],
                        }
                        scored[name].append(row)
                        handle.write(json.dumps({key: value for key, value in row.items() if not key.startswith("_")}) + "\n")
            finally:
                model_pack["session"].close()
                model_pack["model"].close()

    metrics = {name: _aggregate_model(rows) for name, rows in scored.items()}
    bootstrap = _speaker_cluster_bootstrap(
        scored, "pravega_beam", bootstrap_replicates, seed + 7331
    ) if "pravega_beam" in scored else {}

    summary = {
        "status": "completed",
        "protocol": "SOVEREIGN IndicContextEval speaker-grouped code-mixing CPU pilot",
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "github_readme_revision": GITHUB_README_REVISION,
            "license": "CC-BY-4.0",
            "languages": list(TARGET_LANGUAGES),
            "split_policy": "language-named evaluation splits; no training or tuning",
            "sample_seed": seed,
            "reference_policy": {
                "primary": "reference_text_no_tags with per-segment 2x WER error cap",
                "surface": "reference_text_no_brackets, separate sensitivity score",
                "normalization": "SOVEREIGN NFC/casefold/punctuation normalization; not a claim of exact Indic NLP Library parity",
            },
        },
        "models": models,
        "model_revisions": {
            "pravega_beam": PRAVEGA_REV,
            "indicconformer": fleurs.MODEL_INDICCONFORMER_REVISION,
            "sravaani15_gguf_q8": fleurs.MODEL_SRAVAANI15_GGUF_REVISION,\n            "tinyasr_int4": f"{tinyasr_runtime.TINYASR_REPO}@{tinyasr_runtime.TINYASR_REVISION}; runtime {tinyasr_runtime.TINYASR_LIBRARY_REVISION}",
        },
        "metrics": metrics,
        "paired_speaker_cluster_bootstrap": bootstrap,
        "same_process_repeatability": {
            "samples_per_language_cap": repeatability_samples_per_language,
            "method": "First N selected clips per language are transcribed twice through the same loaded model session; exact string equality counts only. Transcripts are not written to artifacts.",
            "models": repeatability,
        },
        "model_load_seconds": model_load_seconds,
        "limitations": [
            "The benchmark contains Bengali, Hindi and Odia only; Assamese is not included.",
            "Only a deterministic speaker-balanced subset with at most one clip per available code_mixing x speech_style stratum per speaker is evaluated.",
            "The dataset is evaluation-only; no tuning or training is performed on its rows.",
            "This context benchmark is kept separate from FLEURS and eQOURSE results.",
            "SraVaani Q8_0 uses automatic language detection; Pravega, IndicConformer and TinyASR receive known-language routing.",\n            "TinyASR is evaluated as a separate research-only backend; its model-weight license declarations conflict and require publisher clarification.",
            "Only the native no-tags and surface no-brackets references are scored; the entity-tag reference is retained by dataset but not scored in this pilot.",
        ],
        "licensing": {"tinyasr_weights": tinyasr_runtime.TINYASR_MODEL_LICENSE_STATUS, "tinyasr_runtime": tinyasr_runtime.TINYASR_RUNTIME_LICENSE},\n        "artifact_policy": "No speaker IDs, demographics, raw audio, reference text or model hypotheses are written to artifacts.",
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary



def _console_summary(result: dict[str, Any], samples: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Build a stable console summary using the actual aggregate metric schema."""
    metrics = result.get("metrics", {})
    return {
        "status": result.get("status"),
        "models": result.get("models", []),
        "coverage": {
            lang: {
                "speakers": len({row["speaker_id"] for row in samples.get(lang, [])}),
                "segments": len(samples.get(lang, [])),
                "code_mixing_true": sum(bool(row["code_mixing"]) for row in samples.get(lang, [])),
                "extempore": sum(row["speech_style"] == "Extempore" for row in samples.get(lang, [])),
            }
            for lang in TARGET_LANGUAGES
        },
        "native_WER_macro": {
            name: value.get("native_wer_clamped_2x_macro")
            for name, value in metrics.items()
        },
        "native_WER_micro": {
            name: value.get("native_wer_clamped_2x_micro")
            for name, value in metrics.items()
        },
        "surface_WER_macro": {
            name: value.get("surface_wer_macro")
            for name, value in metrics.items()
        },
        "speaker_cluster_bootstrap": result.get("paired_speaker_cluster_bootstrap", {}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=[
        "pravega_beam", "indicconformer_int8_ctc", "indicconformer_int8_rnnt", "sravaani15_gguf_q8", "tinyasr_int4"
    ])
    parser.add_argument("--max-speakers-per-language", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    if not 1 <= args.threads <= 64:
        raise SystemExit("--threads must be between 1 and 64")
    if args.max_speakers_per_language < 10:
        raise SystemExit("--max-speakers-per-language must be at least 10")
    samples, manifest = _select_speaker_balanced_rows(
        max_speakers_per_language=args.max_speakers_per_language,
        seed=args.seed,
        offline=args.offline,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    result = run_benchmark(
        samples,
        args.out_dir / "metrics",
        args.models,
        threads=args.threads,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        offline=args.offline,
    )
    print(json.dumps(_console_summary(result, samples), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
