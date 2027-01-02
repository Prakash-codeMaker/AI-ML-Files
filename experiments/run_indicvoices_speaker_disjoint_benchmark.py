#!/usr/bin/env python3
"""Speaker-clustered natural-speech comparison: SOVEREIGN vs local Indic ASR.

SraVaani 1.5 is a local CPU baseline. Saaras v4 is an optional, separately
paid comparison that is disabled unless explicitly authorized.

Input manifests and audio are private runner-local files. Only aggregate JSON and
audio hashes are emitted; transcripts, hypotheses, speaker IDs and audio are not.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchmark_indic_competitors import (
    native_sovereign,
    run_indicconformer_600m,
    run_sarvam,
    run_sravaani,
    score_rows,
)

LANGUAGES = ("as", "bn", "hi", "or")


class NaturalBenchmarkError(RuntimeError):
    pass


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no}: expected JSON object")
                rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_pack(
    manifest_rows: list[dict[str, Any]],
    train_rows: list[dict[str, Any]],
    audio_root: Path,
    *,
    expected_speakers_per_language: int,
    expected_clips_per_speaker: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if not manifest_rows or not train_rows:
        raise NaturalBenchmarkError("DEV manifest and TRAIN speaker manifest must be non-empty")
    root = audio_root.resolve(strict=True)
    if not root.is_dir():
        raise NaturalBenchmarkError("audio root must be a directory")

    train_speakers: dict[str, set[str]] = defaultdict(set)
    train_speakers_global: set[str] = set()
    for index, row in enumerate(train_rows, 1):
        if row.get("split") != "train":
            raise NaturalBenchmarkError(f"TRAIN speaker row {index} must have split='train'")
        language = row.get("language")
        speaker = str(row.get("speaker_hmac") or "").lower()
        if language not in LANGUAGES or len(speaker) != 64:
            raise NaturalBenchmarkError(f"TRAIN speaker row {index} has invalid language or HMAC")
        train_speakers[language].add(speaker)
        train_speakers_global.add(speaker)

    samples: dict[str, list[dict[str, Any]]] = {language: [] for language in LANGUAGES}
    speakers: dict[str, set[str]] = {language: set() for language in LANGUAGES}
    seen_audio: set[str] = set()
    for index, raw in enumerate(manifest_rows, 1):
        language = raw.get("language")
        if language not in LANGUAGES:
            raise NaturalBenchmarkError(f"DEV row {index} has unsupported language")
        if raw.get("split") != "dev" or raw.get("source_split") != "valid":
            raise NaturalBenchmarkError(f"DEV row {index} must be sourced from publisher VALID")
        if raw.get("dataset_id") != "ai4bharat/IndicVoices":
            raise NaturalBenchmarkError(f"DEV row {index} has unexpected dataset ID")
        revision = str(raw.get("dataset_revision") or "")
        if revision != "c96f9088f138cf89d419da7e8e643e1f05c00a87":
            raise NaturalBenchmarkError(f"DEV row {index} does not use the pinned IndicVoices revision")
        if raw.get("license") != "CC-BY-4.0":
            raise NaturalBenchmarkError(f"DEV row {index} has unexpected license")
        speaker = str(raw.get("speaker_hmac") or "").lower()
        audio_hash = str(raw.get("audio_sha256") or "").lower()
        if len(speaker) != 64 or any(ch not in "0123456789abcdef" for ch in speaker):
            raise NaturalBenchmarkError(f"DEV row {index} has invalid speaker HMAC")
        if len(audio_hash) != 64 or any(ch not in "0123456789abcdef" for ch in audio_hash):
            raise NaturalBenchmarkError(f"DEV row {index} has invalid audio SHA-256")
        if audio_hash in seen_audio:
            raise NaturalBenchmarkError(f"DEV manifest contains duplicate audio hash at row {index}")
        seen_audio.add(audio_hash)
        if speaker in train_speakers_global:
            raise NaturalBenchmarkError(
                f"TRAIN/DEV speaker HMAC overlap in corpus-global speaker namespace for {language}"
            )
        transcript = str(raw.get("transcript") or "").strip()
        if not transcript:
            raise NaturalBenchmarkError(f"DEV row {index} has an empty reference transcript")
        relative = Path(str(raw.get("audio_path") or ""))
        path = (relative if relative.is_absolute() else root / relative).resolve()
        if path != root and root not in path.parents:
            raise NaturalBenchmarkError(f"DEV row {index} audio path escapes audio root")
        if not path.is_file() or sha256_file(path) != audio_hash:
            raise NaturalBenchmarkError(f"DEV row {index} audio file or SHA-256 is invalid")
        duration = float(raw.get("duration") or 0.0)
        if not 0.5 <= duration <= 30.0:
            raise NaturalBenchmarkError(f"DEV row {index} duration is outside the Saaras REST limit")
        speakers[language].add(speaker)
        samples[language].append({
            "audio_path": path,
            "text": transcript,
            "duration": duration,
            "audio_sha256": audio_hash,
            "speaker_hmac": speaker,
        })

    expected_languages = set(LANGUAGES)
    if set(lang for lang, rows in samples.items() if rows) != expected_languages:
        raise NaturalBenchmarkError("DEV manifest must cover Assamese, Bengali and Odia")
    for language in LANGUAGES:
        if len(speakers[language]) != expected_speakers_per_language:
            raise NaturalBenchmarkError(
                f"{language}: expected {expected_speakers_per_language} speakers, got {len(speakers[language])}"
            )
        counts: dict[str, int] = defaultdict(int)
        for row in samples[language]:
            counts[row["speaker_hmac"]] += 1
        if set(counts.values()) != {expected_clips_per_speaker}:
            raise NaturalBenchmarkError(
                f"{language}: each selected speaker must contribute exactly {expected_clips_per_speaker} clips"
            )
        if len(samples[language]) != expected_speakers_per_language * expected_clips_per_speaker:
            raise NaturalBenchmarkError(f"{language}: sample size does not match speaker/clip contract")

    prepared_train_count = sum(len(items) for items in train_speakers.values())
    return samples, {
        "dataset_id": "ai4bharat/IndicVoices",
        "dataset_revision": "c96f9088f138cf89d419da7e8e643e1f05c00a87",
        "source_split": "valid",
        "languages": list(LANGUAGES),
        "clips": sum(len(items) for items in samples.values()),
        "per_language_clips": {lang: len(samples[lang]) for lang in LANGUAGES},
        "per_language_speakers": {lang: len(speakers[lang]) for lang in LANGUAGES},
        "train_speaker_hmacs_checked": prepared_train_count,
        "speaker_disjoint_from_full_train_manifest": True,
        "speaker_disjoint_scope": "corpus-global HMAC across all four TRAIN language configurations",
        "publisher_test_accessed": False,
    }


def attach_speakers(scored_rows: list[dict[str, Any]], samples: dict[str, list[dict[str, Any]]]):
    by_hash = {
        row["audio_sha256"]: row["speaker_hmac"]
        for language in LANGUAGES for row in samples[language]
    }
    for row in scored_rows:
        row["speaker_hmac"] = by_hash[row["audio_sha256"]]
    return scored_rows


def paired_speaker_bootstrap(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    *,
    candidate_name: str = "candidate",
    replicates: int = 5000,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Paired bootstrap of whole speaker clusters, stratified by language."""
    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    base_map = {row["audio_sha256"]: row for row in baseline}
    cand_map = {row["audio_sha256"]: row for row in candidate}
    if base_map.keys() != cand_map.keys():
        raise NaturalBenchmarkError("providers were not scored on identical audio hashes")

    grouped: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    for model_name, rows in (("baseline", baseline), ("candidate", candidate)):
        by_language: dict[str, dict[str, list[dict[str, Any]]]] = {
            language: defaultdict(list) for language in LANGUAGES
        }
        for row in rows:
            by_language[row["language"]][row["speaker_hmac"]].append(row)
        grouped[model_name] = by_language

    rng = random.Random(seed)
    wer_delta = []
    cer_delta = []
    for _ in range(replicates):
        per_language_wer = []
        per_language_cer = []
        for language in LANGUAGES:
            speakers = sorted(grouped["baseline"][language])
            if len(speakers) < 20:
                raise NaturalBenchmarkError(f"{language}: bootstrap needs at least 20 speakers")
            chosen = [rng.choice(speakers) for _ in speakers]
            model_rates = {}
            for model_name in ("baseline", "candidate"):
                wer_errors = wer_units = cer_errors = cer_units = 0
                groups = grouped[model_name][language]
                for speaker in chosen:
                    for row in groups[speaker]:
                        wer_errors += row["word_errors"]
                        wer_units += row["reference_words"]
                        cer_errors += row["char_errors"]
                        cer_units += row["reference_characters"]
                if not wer_units or not cer_units:
                    raise NaturalBenchmarkError("bootstrap sample contains zero reference units")
                model_rates[model_name] = (
                    wer_errors / wer_units,
                    cer_errors / cer_units,
                )
            per_language_wer.append(100.0 * (
                model_rates["baseline"][0] - model_rates["candidate"][0]
            ))
            per_language_cer.append(100.0 * (
                model_rates["baseline"][1] - model_rates["candidate"][1]
            ))
        wer_delta.append(statistics.mean(per_language_wer))
        cer_delta.append(statistics.mean(per_language_cer))

    def interval(values: list[float]) -> dict[str, float]:
        values = sorted(values)
        return {
            "lower_95": values[int(0.025 * (len(values) - 1))],
            "upper_95": values[int(0.975 * (len(values) - 1))],
            "mean": statistics.mean(values),
        }

    return {
        "metric": f"baseline minus {candidate_name}; positive values favour {candidate_name}",
        "bootstrap_unit": "speaker HMAC cluster, stratified within language, paired by audio SHA-256",
        "replicates": replicates,
        "seed": seed,
        "macro_wer_improvement_pp": interval(wer_delta),
        "macro_cer_improvement_pp": interval(cer_delta),
    }


def estimate_saaras_cost_inr(samples: dict[str, list[dict[str, Any]]]) -> float:
    total_seconds = sum(
        float(row["duration"])
        for language in LANGUAGES
        for row in samples[language]
    )
    return total_seconds / 60.0 * 0.49


def run(
    *,
    manifest_path: Path,
    train_speaker_manifest_path: Path,
    audio_root: Path,
    native_root: Path,
    output_path: Path,
    hf_token: str,
    run_sravaani_model: bool,
    run_indicconformer_600m_model: bool,
    run_sarvam_model: bool,
    api_key: str,
    allow_paid_apis: bool,
    max_saaras_cost_inr: float,
    expected_speakers_per_language: int,
    expected_clips_per_speaker: int,
    bootstrap_replicates: int,
) -> dict[str, Any]:
    """Run matched local baselines; Saaras remains separately paid and opt-in."""
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite existing results: {output_path}")
    if (run_sravaani_model or run_indicconformer_600m_model) and not hf_token.strip():
        raise NaturalBenchmarkError("HF_TOKEN is required for requested gated model access; no audio was sent to a model")
    if run_sarvam_model and not allow_paid_apis:
        raise NaturalBenchmarkError("paid Saaras calls are blocked without explicit --allow-paid-apis")
    if run_sarvam_model and not api_key.strip():
        raise NaturalBenchmarkError("SARVAM_API_KEY is missing; no provider audio was sent")

    samples, dataset = validate_pack(
        read_jsonl(manifest_path),
        read_jsonl(train_speaker_manifest_path),
        audio_root,
        expected_speakers_per_language=expected_speakers_per_language,
        expected_clips_per_speaker=expected_clips_per_speaker,
    )
    total_audio_seconds = sum(
        row["duration"] for language in LANGUAGES for row in samples[language]
    )

    baseline_rows, baseline_meta = native_sovereign(samples, native_root)
    if len(baseline_rows) != dataset["clips"]:
        raise NaturalBenchmarkError(
            f"SOVEREIGN returned {len(baseline_rows)} of {dataset['clips']} required clips"
        )
    baseline_metrics, baseline_scored = score_rows(baseline_rows)
    baseline_scored = attach_speakers(baseline_scored, samples)

    providers: dict[str, dict[str, Any]] = {
        "sovereign_upstream_int4": {
            "status": "completed",
            "metadata": baseline_meta,
            "metrics": baseline_metrics,
        }
    }
    paired_bootstraps: dict[str, Any] = {}

    if run_sravaani_model:
        try:
            candidate_rows, candidate_meta = run_sravaani(samples, hf_token)
            if len(candidate_rows) != dataset["clips"]:
                raise NaturalBenchmarkError(
                    f"SraVaani returned {len(candidate_rows)} of {dataset['clips']} required clips"
                )
            candidate_metrics, candidate_scored = score_rows(candidate_rows)
            candidate_scored = attach_speakers(candidate_scored, samples)
            bootstrap = paired_speaker_bootstrap(
                baseline_scored,
                candidate_scored,
                candidate_name="SraVaani 1.5",
                replicates=bootstrap_replicates,
            )
            providers["sravaani_1_5"] = {
                "status": "completed",
                "metadata": candidate_meta,
                "metrics": candidate_metrics,
            }
            paired_bootstraps["sovereign_vs_sravaani_1_5"] = bootstrap
        except Exception as exc:
            failure = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "note": "Detailed exception text, local paths, transcripts and model responses are not persisted.",
            }
            if isinstance(exc, ModuleNotFoundError) and getattr(exc, "name", None):
                failure["missing_module"] = str(exc.name)
            providers["sravaani_1_5"] = failure
    else:
        providers["sravaani_1_5"] = {
            "status": "skipped",
            "reason": "disabled by workflow input",
        }

    if run_indicconformer_600m_model:
        try:
            candidate_rows, candidate_meta = run_indicconformer_600m(samples, hf_token)
            if len(candidate_rows) != dataset["clips"]:
                raise NaturalBenchmarkError(
                    f"IndicConformer-600M returned {len(candidate_rows)} of {dataset['clips']} required clips"
                )
            candidate_metrics, candidate_scored = score_rows(candidate_rows)
            candidate_scored = attach_speakers(candidate_scored, samples)
            bootstrap = paired_speaker_bootstrap(
                baseline_scored,
                candidate_scored,
                candidate_name="IndicConformer-600M",
                replicates=bootstrap_replicates,
                seed=20270103,
            )
            providers["indicconformer_600m"] = {
                "status": "completed",
                "metadata": candidate_meta,
                "metrics": candidate_metrics,
            }
            paired_bootstraps["sovereign_vs_indicconformer_600m"] = bootstrap
        except Exception as exc:
            failure = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "note": "Detailed exception text, local paths, transcripts and model responses are not persisted.",
            }
            if isinstance(exc, ModuleNotFoundError) and getattr(exc, "name", None):
                failure["missing_module"] = str(exc.name)
            providers["indicconformer_600m"] = failure
    else:
        providers["indicconformer_600m"] = {
            "status": "skipped",
            "reason": "disabled by workflow input",
        }

    estimated_saaras_cost = estimate_saaras_cost_inr(samples)
    if run_sarvam_model:
        if max_saaras_cost_inr <= 0 or estimated_saaras_cost > max_saaras_cost_inr:
            raise NaturalBenchmarkError(
                f"estimated Saaras cost INR {estimated_saaras_cost:.2f} exceeds configured ceiling "
                f"INR {max_saaras_cost_inr:.2f}; no provider audio was sent"
            )
        try:
            candidate_rows, candidate_meta = run_sarvam(
                samples, api_key, language_hint=False
            )
            if len(candidate_rows) != dataset["clips"]:
                raise NaturalBenchmarkError(
                    f"Saaras returned {len(candidate_rows)} of {dataset['clips']} required clips"
                )
            candidate_metrics, candidate_scored = score_rows(candidate_rows)
            candidate_scored = attach_speakers(candidate_scored, samples)
            bootstrap = paired_speaker_bootstrap(
                baseline_scored,
                candidate_scored,
                candidate_name="Saaras v4",
                replicates=bootstrap_replicates,
                seed=20270102,
            )
            providers["saaras_v4_auto_language"] = {
                "status": "completed",
                "metadata": candidate_meta,
                "metrics": candidate_metrics,
            }
            paired_bootstraps["sovereign_vs_saaras_v4_auto_language"] = bootstrap
        except Exception as exc:
            failure = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "note": "Detailed exception text, local paths, transcripts and provider responses are not persisted.",
            }
            if isinstance(exc, ModuleNotFoundError) and getattr(exc, "name", None):
                failure["missing_module"] = str(exc.name)
            providers["saaras_v4_auto_language"] = failure
    else:
        providers["saaras_v4_auto_language"] = {
            "status": "skipped",
            "reason": "paid API disabled; no Saaras audio requests were made",
        }

    successful_comparisons = [
        name for name, provider in providers.items()
        if name != "sovereign_upstream_int4" and provider.get("status") == "completed"
    ]
    result = {
        "status": "completed",
        "comparison_status": (
            "completed_with_at_least_one_external_baseline"
            if successful_comparisons else
            "sovereign_baseline_only_no_external_comparison_completed"
        ),
        "protocol": (
            "SOVEREIGN INT4, SraVaani 1.5, IndicConformer-600M and optional Saaras v4 "
            "on identical four-language speaker-disjoint IndicVoices VALID natural speech"
        ),
        "dataset": dataset,
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "metrics": {
            name: provider["metrics"]
            for name, provider in providers.items()
            if provider.get("status") == "completed" and "metrics" in provider
        },
        "provider_status": {
            name: {
                key: value for key, value in provider.items()
                if key != "metrics" and key != "metadata"
            } | ({"metadata": provider["metadata"]} if "metadata" in provider else {})
            for name, provider in providers.items()
        },
        "paired_speaker_bootstrap": paired_bootstraps,
        "audio_minutes": round(total_audio_seconds / 60.0, 3),
        "estimated_saaras_cost_inr_ex_gst": round(estimated_saaras_cost, 2),
        "max_saaras_cost_ceiling_inr_ex_gst": round(max_saaras_cost_inr, 2),
        "decode_policy": {
            "sovereign": "native C API, beam 4, two CPU threads, supplied gold language label",
            "sravaani_1_5": "official local Transformers inference, CPU, two Torch threads, language-restricted decoding",
            "indicconformer_600m": "official gated Hugging Face AutoModel, CTC, CPU, two Torch threads, explicit language code",
            "saaras_v4_auto_language": "REST transcribe; language_code omitted for automatic language identification; no keyterms; paid requests only after explicit opt-in",
        },
        "limitations": [
            "This is a speaker-disjoint sample from IndicVoices publisher VALID relative to the complete TRAIN speaker manifest; overlapping speakers were excluded.",
            "Publisher VALID is a development split, not a hidden publisher TEST split.",
            "SOVEREIGN and SraVaani are both supplied the known language label; Saaras, if explicitly enabled, is evaluated with automatic language identification. The Saaras condition is therefore a separate end-to-end default-path comparison.",
            "SOVEREIGN uses two separate upstream INT4 packs: gu-bn-pa-si-or-as for Assamese/Bengali/Odia and hi-mr-ur for Hindi; all model files are hash-verified before inference.",
            "IndicConformer-600M and SraVaani model revisions are resolved to immutable Hub commit SHAs at run time and recorded in the aggregate report.",
            "SraVaani output follows the published code-switching transcription policy; English words may be written in Latin script where the reference convention differs.",
            "IndicVoices does not replace an independently collected, consented field evaluation with noise, telephony and regional coverage.",
            "No student checkpoint is trained, promoted, or routed by this benchmark.",
        ],
        "publisher_test_accessed": False,
        "audio_exported": False,
        "transcripts_exported": False,
        "speaker_hmacs_exported": False,
        "raw_speaker_ids_exported": False,
        "per_utterance_hypotheses_saved": False,
        "promotion_eligible": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")

    summary = {
        "status": result["status"],
        "comparison_status": result["comparison_status"],
        "clips": dataset["clips"],
        "speakers": dataset["per_language_speakers"],
        "audio_minutes": result["audio_minutes"],
        "provider_status": {name: value["status"] for name, value in providers.items()},
        "macro_wer_pct": {
            name: round(100 * provider["metrics"]["macro_wer"], 3)
            for name, provider in providers.items()
            if provider.get("status") == "completed" and "metrics" in provider
        },
        "speaker_bootstrap_comparisons": list(paired_bootstraps),
        "estimated_saaras_cost_inr_ex_gst": result["estimated_saaras_cost_inr_ex_gst"],
        "paid_saaras_enabled": run_sarvam_model,
        "publisher_test_accessed": False,
        "promotion_eligible": False,
        "output": str(output_path),
    }
    return summary

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-speaker-manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hf-token-env", default="HF_TOKEN")
    parser.add_argument("--api-key-env", default="SARVAM_API_KEY")
    parser.add_argument("--run-sravaani", action="store_true")
    parser.add_argument("--run-indicconformer-600m", action="store_true")
    parser.add_argument("--run-sarvam", action="store_true")
    parser.add_argument("--allow-paid-apis", action="store_true")
    parser.add_argument("--max-saaras-cost-inr", type=float, default=50.0)
    parser.add_argument("--speakers-per-language", type=int, default=64)
    parser.add_argument("--clips-per-speaker", type=int, default=2)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    args = parser.parse_args()

    hf_token = os.environ.get(args.hf_token_env, "")
    api_key = os.environ.get(args.api_key_env, "")
    result = run(
        manifest_path=args.manifest,
        train_speaker_manifest_path=args.train_speaker_manifest,
        audio_root=args.audio_root,
        native_root=args.native_root,
        output_path=args.output,
        hf_token=hf_token,
        run_sravaani_model=args.run_sravaani,
        run_indicconformer_600m_model=args.run_indicconformer_600m,
        run_sarvam_model=args.run_sarvam,
        api_key=api_key,
        allow_paid_apis=args.allow_paid_apis,
        max_saaras_cost_inr=args.max_saaras_cost_inr,
        expected_speakers_per_language=args.speakers_per_language,
        expected_clips_per_speaker=args.clips_per_speaker,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
