#!/usr/bin/env python3
"""Speaker-safe, first-pass-only selective ASR escalation research prototype.

Train on human-gold TRAIN rows with paired primary/specialist hypotheses. At
inference, the decision uses only the cheap primary hypothesis and audio
metadata. It never reads the specialist transcript before deciding whether to
escalate. Thresholds are selected from speaker-grouped out-of-fold TRAIN
predictions and evaluated once on speaker-disjoint DEV.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evidence_first_router import (  # noqa: E402
    LANGUAGES,
    RouterError,
    _standardize,
    _standardizer,
    load_rows,
    normalize_text,
    script_fractions,
    wer_parts,
    write_json_atomic,
)
from evidence_first_diagnostics import (  # noqa: E402
    _aggregate_quality,
    _speaker_bootstrap,
    cer_parts,
)


class EscalationError(ValueError):
    """Raised when the escalation protocol or policy is invalid."""


FEATURE_NAMES = (
    "confidence_z",
    "confidence_missing",
    "target_script_fraction",
    "latin_fraction",
    "log_token_count",
    "log_character_count",
    "log_tokens_per_second",
    "log_duration_seconds",
    "snr_scaled",
    "snr_missing",
    "log_primary_latency_seconds",
    "primary_train_wer_prior",
)


def _sigmoid(value: float) -> float:
    value = max(-35.0, min(35.0, value))
    return 1.0 / (1.0 + math.exp(-value))


def _confidence_stats(rows: list[dict[str, Any]], primary: str) -> dict[str, float]:
    values = [
        row["hypotheses"][primary]["confidence"]
        for row in rows
        if row["hypotheses"][primary]["confidence"] is not None
    ]
    if not values:
        return {"mean": 0.0, "std": 1.0, "available": 0.0}
    mean = statistics.fmean(values)
    variance = statistics.fmean((value - mean) ** 2 for value in values)
    return {"mean": mean, "std": max(math.sqrt(variance), 1e-6), "available": 1.0}


def _primary_wer_prior(
    rows: list[dict[str, Any]], primary: str, exclude_speaker: str | None = None
) -> float:
    errors = words = 0
    for row in rows:
        if exclude_speaker is not None and row["speaker_hmac"] == exclude_speaker:
            continue
        current_errors, current_words = wer_parts(
            row["reference_gold"], row["hypotheses"][primary]["text"]
        )
        errors += current_errors
        words += current_words
    return errors / max(words, 1)


def _feature_vector(
    *,
    language: str,
    text: str,
    confidence: float | None,
    latency_ms: float | None,
    duration_seconds: float | None,
    snr_db: float | None,
    confidence_stats: dict[str, float],
    primary_wer_prior: float,
) -> list[float]:
    target_fraction, latin_fraction = script_fractions(text, language)
    normalized = normalize_text(text)
    tokens = len(normalized.split())
    characters = len(normalized.replace(" ", ""))
    duration = max(float(duration_seconds or 0.0), 0.05)
    if confidence is None or not confidence_stats["available"]:
        confidence_z, confidence_missing = 0.0, 1.0
    else:
        confidence_z = max(
            -5.0,
            min(5.0, (float(confidence) - confidence_stats["mean"]) / confidence_stats["std"]),
        )
        confidence_missing = 0.0
    snr_missing = 1.0 if snr_db is None else 0.0
    latency = max(float(latency_ms or 0.0), 0.0)
    return [
        confidence_z,
        confidence_missing,
        target_fraction,
        latin_fraction,
        math.log1p(tokens),
        math.log1p(characters),
        math.log1p(tokens / duration),
        math.log1p(duration) if duration_seconds is not None else 0.0,
        float(snr_db) / 40.0 if snr_db is not None else 0.0,
        snr_missing,
        math.log1p(latency / 1000.0) if latency_ms is not None else 0.0,
        min(max(primary_wer_prior, 0.0), 2.0),
    ]


def _fit_binary_logistic(
    vectors: list[list[float]],
    labels: list[int],
    *,
    epochs: int = 300,
    learning_rate: float = 0.10,
    l2: float = 0.025,
) -> tuple[float, list[float]]:
    if not vectors or len(vectors) != len(labels):
        raise EscalationError("cannot fit risk model without paired TRAIN features and labels")
    dimensions = len(vectors[0])
    if any(len(vector) != dimensions for vector in vectors):
        raise EscalationError("inconsistent escalation feature dimensions")

    # A smoothed constant model is safer than a numerically unstable optimizer
    # when an individual fold contains only one observed class.
    if len(set(labels)) == 1:
        prior = (sum(labels) + 1.0) / (len(labels) + 2.0)
        return math.log(prior / (1.0 - prior)), [0.0] * dimensions

    bias = 0.0
    weights = [0.0] * dimensions
    for epoch in range(epochs):
        grad_bias = 0.0
        gradients = [0.0] * dimensions
        for vector, label in zip(vectors, labels):
            probability = _sigmoid(bias + sum(w * x for w, x in zip(weights, vector)))
            error = probability - label
            grad_bias += error
            for index, value in enumerate(vector):
                gradients[index] += error * value
        scale = 1.0 / len(vectors)
        step = learning_rate / math.sqrt(1.0 + epoch / 100.0)
        bias -= step * grad_bias * scale
        for index in range(dimensions):
            weights[index] -= step * (
                gradients[index] * scale + l2 * weights[index]
            )
    return bias, weights


def _training_design(
    rows: list[dict[str, Any]], primary: str
) -> tuple[list[list[float]], list[int], dict[str, Any]]:
    confidence = _confidence_stats(rows, primary)
    vectors = []
    labels = []
    # Leave each training speaker out of the historical primary-WER feature.
    for row in rows:
        prior = _primary_wer_prior(rows, primary, exclude_speaker=row["speaker_hmac"])
        hyp = row["hypotheses"][primary]
        vectors.append(_feature_vector(
            language=row["language"],
            text=hyp["text"],
            confidence=hyp["confidence"],
            latency_ms=hyp["latency_ms"],
            duration_seconds=row["duration_seconds"],
            snr_db=row["snr_db"],
            confidence_stats=confidence,
            primary_wer_prior=prior,
        ))
        primary_errors, _ = wer_parts(row["reference_gold"], hyp["text"])
        specialist_errors, _ = wer_parts(
            row["reference_gold"], row["hypotheses"][row["_specialist_system"]]["text"]
        )
        labels.append(1 if specialist_errors < primary_errors else 0)
    return vectors, labels, confidence


def _fit_language_model(
    rows: list[dict[str, Any]], primary: str, specialist: str
) -> dict[str, Any]:
    if len({row["speaker_hmac"] for row in rows}) < 2:
        raise EscalationError("each language/fold needs at least two training speakers")
    staged = []
    for row in rows:
        staged.append({**row, "_specialist_system": specialist})
    vectors, labels, confidence = _training_design(staged, primary)
    means, scales = _standardizer([[vector] for vector in vectors])
    standardized = [_standardize(vector, means, scales) for vector in vectors]
    bias, weights = _fit_binary_logistic(standardized, labels)
    return {
        "primary_system": primary,
        "specialist_system": specialist,
        "primary_revision": rows[0]["hypotheses"][primary]["model_revision"],
        "specialist_revision": rows[0]["hypotheses"][specialist]["model_revision"],
        "confidence_stats": confidence,
        "primary_wer_prior": _primary_wer_prior(rows, primary),
        "feature_means": means,
        "feature_scales": scales,
        "feature_names": list(FEATURE_NAMES),
        "bias": bias,
        "weights": weights,
        "training_rows": len(rows),
        "training_speakers": len({row["speaker_hmac"] for row in rows}),
        "specialist_wins": sum(labels),
        "specialist_win_rate": sum(labels) / len(labels),
    }


def _predict_probability(model: dict[str, Any], feature: list[float]) -> float:
    if len(feature) != len(model["weights"]):
        raise EscalationError("inference feature dimensions do not match the saved policy")
    standardized = _standardize(feature, model["feature_means"], model["feature_scales"])
    return _sigmoid(
        model["bias"] + sum(w * x for w, x in zip(model["weights"], standardized))
    )


def _speaker_folds(
    rows: list[dict[str, Any]], folds: int, seed: int
) -> list[tuple[set[str], set[str]]]:
    speakers = sorted({row["speaker_hmac"] for row in rows})
    if len(speakers) < folds:
        raise EscalationError(
            f"need at least {folds} independent TRAIN speakers per language for OOF threshold selection"
        )
    rng = random.Random(seed)
    rng.shuffle(speakers)
    buckets = [set() for _ in range(folds)]
    for index, speaker in enumerate(speakers):
        buckets[index % folds].add(speaker)
    return [
        (set().union(*[bucket for j, bucket in enumerate(buckets) if j != fold]), buckets[fold])
        for fold in range(folds)
    ]


def _select_threshold(
    rows: list[dict[str, Any]],
    probabilities: dict[str, float],
    primary: str,
    specialist: str,
) -> dict[str, float]:
    candidates = {0.0, 1.000001, *probabilities.values()}
    scored = []
    for threshold in candidates:
        errors = words = escalations = 0
        for row in rows:
            use_specialist = probabilities[row["clip_id"]] >= threshold
            selected = specialist if use_specialist else primary
            current_errors, current_words = wer_parts(
                row["reference_gold"], row["hypotheses"][selected]["text"]
            )
            errors += current_errors
            words += current_words
            escalations += int(use_specialist)
        rate = errors / max(words, 1)
        fallback_rate = escalations / len(rows)
        scored.append((rate, fallback_rate, -threshold, threshold))
    best = min(scored)
    return {
        "threshold": best[3],
        "oof_wer": best[0],
        "oof_escalation_rate": best[1],
    }


def build_policy(
    rows: list[dict[str, Any]],
    primary_by_language: dict[str, str],
    specialist_by_language: dict[str, str],
    *,
    folds: int = 4,
    seed: int = 20261230,
) -> dict[str, Any]:
    train_rows = [row for row in rows if row["split"] == "train"]
    if not train_rows:
        raise EscalationError("human-gold TRAIN rows are required")
    if not 3 <= folds <= 10:
        raise EscalationError("folds must be between 3 and 10")
    if set(primary_by_language) != set(LANGUAGES):
        raise EscalationError("primary mapping must name all four target languages")
    if set(specialist_by_language) != set(LANGUAGES):
        raise EscalationError("specialist mapping must name all four target languages")

    models = {}
    thresholds = {}
    oof_summary = {}
    for language_index, language in enumerate(LANGUAGES):
        lang_rows = [row for row in train_rows if row["language"] == language]
        primary = primary_by_language[language]
        specialist = specialist_by_language[language]
        if primary == specialist:
            raise EscalationError(f"{language}: primary and specialist must differ")
        for row in lang_rows:
            if primary not in row["hypotheses"] or specialist not in row["hypotheses"]:
                raise EscalationError(
                    f"{language}: configured primary/specialist candidates must exist on every TRAIN row"
                )

        oof_probabilities: dict[str, float] = {}
        for fold_index, (fit_speakers, heldout_speakers) in enumerate(
            _speaker_folds(lang_rows, folds, seed + language_index)
        ):
            fit_rows = [row for row in lang_rows if row["speaker_hmac"] in fit_speakers]
            heldout_rows = [row for row in lang_rows if row["speaker_hmac"] in heldout_speakers]
            model = _fit_language_model(fit_rows, primary, specialist)
            for row in heldout_rows:
                hyp = row["hypotheses"][primary]
                feature = _feature_vector(
                    language=language,
                    text=hyp["text"],
                    confidence=hyp["confidence"],
                    latency_ms=hyp["latency_ms"],
                    duration_seconds=row["duration_seconds"],
                    snr_db=row["snr_db"],
                    confidence_stats=model["confidence_stats"],
                    primary_wer_prior=model["primary_wer_prior"],
                )
                oof_probabilities[row["clip_id"]] = _predict_probability(model, feature)

        if len(oof_probabilities) != len(lang_rows):
            raise EscalationError(f"{language}: OOF predictions do not cover every TRAIN row")
        threshold = _select_threshold(
            lang_rows, oof_probabilities, primary, specialist
        )
        final_model = _fit_language_model(lang_rows, primary, specialist)
        final_model["threshold"] = threshold["threshold"]
        final_model["threshold_selection"] = "speaker_grouped_out_of_fold_human_gold_train_wer"
        models[language] = final_model
        thresholds[language] = threshold
        oof_summary[language] = {
            "training_clips": len(lang_rows),
            "training_speakers": len({row["speaker_hmac"] for row in lang_rows}),
            "specialist_win_rate": final_model["specialist_win_rate"],
            "oof_threshold": threshold,
        }

    return {
        "policy_name": "SOVEREIGN-speaker-safe-first-pass-selective-escalation",
        "policy_version": 1,
        "training_split": "human_gold_train_only",
        "threshold_selection": "speaker_grouped_out_of_fold_train_only",
        "evaluation_split": "speaker_disjoint_dev_only",
        "objective": "WER",
        "decision_uses": [
            "primary hypothesis text",
            "primary confidence when genuinely emitted",
            "duration and optional SNR",
            "primary inference latency",
            "TRAIN-only primary-model reliability prior",
        ],
        "decision_does_not_use": [
            "specialist transcript",
            "specialist confidence",
            "gold reference",
            "clip ID",
            "speaker ID or HMAC",
            "DEV labels",
            "TEST rows",
        ],
        "models_by_language": models,
        "oof_training_summary": oof_summary,
        "speaker_hmacs_not_exported": True,
        "references_and_hypotheses_not_exported": True,
    }


def predict_escalation(policy: dict[str, Any], first_pass: dict[str, Any]) -> dict[str, Any]:
    """Decide whether to escalate using only one completed primary hypothesis."""
    language_raw = str(first_pass.get("language", "")).strip().lower()
    aliases = {
        "as": "assamese", "bn": "bengali", "hi": "hindi",
        "or": "odia", "oriya": "odia",
    }
    language = aliases.get(language_raw, language_raw)
    if language not in policy.get("models_by_language", {}):
        raise EscalationError("unsupported or missing inference language")
    model = policy["models_by_language"][language]
    hyp = first_pass.get("primary_hypothesis")
    if not isinstance(hyp, dict):
        raise EscalationError("primary_hypothesis must be an object")
    if hyp.get("model_revision") != model["primary_revision"]:
        raise EscalationError("primary model revision mismatch")
    text = hyp.get("text")
    if not isinstance(text, str) or not normalize_text(text):
        raise EscalationError("primary hypothesis text must be non-empty")
    confidence = hyp.get("confidence")
    if confidence is not None:
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise EscalationError("primary confidence must be numeric or null")
        if not math.isfinite(float(confidence)) or not 0.0 <= float(confidence) <= 1.0:
            raise EscalationError("primary confidence must be in [0, 1]")
    latency = hyp.get("latency_ms")
    if latency is not None:
        if isinstance(latency, bool) or not isinstance(latency, (int, float)):
            raise EscalationError("primary latency_ms must be numeric or null")
        if not math.isfinite(float(latency)) or not 0.0 <= float(latency) <= 3600000.0:
            raise EscalationError("primary latency_ms must be finite and non-negative")
    duration = first_pass.get("duration_seconds")
    if duration is not None and (
        isinstance(duration, bool) or not isinstance(duration, (int, float))
        or not math.isfinite(float(duration)) or not 0.05 <= float(duration) <= 3600.0
    ):
        raise EscalationError("duration_seconds is outside the permitted range")
    snr = first_pass.get("snr_db")
    if snr is not None and (
        isinstance(snr, bool) or not isinstance(snr, (int, float))
        or not math.isfinite(float(snr)) or not -20.0 <= float(snr) <= 80.0
    ):
        raise EscalationError("snr_db is outside the permitted range")

    feature = _feature_vector(
        language=language,
        text=text,
        confidence=float(confidence) if confidence is not None else None,
        latency_ms=float(latency) if latency is not None else None,
        duration_seconds=float(duration) if duration is not None else None,
        snr_db=float(snr) if snr is not None else None,
        confidence_stats=model["confidence_stats"],
        primary_wer_prior=model["primary_wer_prior"],
    )
    probability = _predict_probability(model, feature)
    escalate = probability >= model["threshold"]
    return {
        "language": language,
        "primary_system": model["primary_system"],
        "specialist_system": model["specialist_system"],
        "required_specialist_revision": model["specialist_revision"],
        "probability_specialist_has_lower_WER": probability,
        "threshold": model["threshold"],
        "escalate": escalate,
        "decision_source": "primary_first_pass_only",
    }


def evaluate_policy(
    rows: list[dict[str, Any]],
    policy: dict[str, Any],
    *,
    bootstrap_reps: int = 2000,
    seed: int = 20261230,
) -> dict[str, Any]:
    dev_rows = [row for row in rows if row["split"] == "dev"]
    if not dev_rows:
        raise EscalationError("speaker-disjoint DEV rows are required")
    primary_choices = {}
    specialist_choices = {}
    cascade_choices = {}
    cascade_probabilities = {}
    for row in dev_rows:
        language = row["language"]
        model = policy["models_by_language"][language]
        primary = model["primary_system"]
        specialist = model["specialist_system"]
        primary_hyp = row["hypotheses"][primary]
        first_pass = {
            "language": language,
            "duration_seconds": row["duration_seconds"],
            "snr_db": row["snr_db"],
            "primary_hypothesis": {
                "model_revision": primary_hyp["model_revision"],
                "text": primary_hyp["text"],
                "confidence": primary_hyp["confidence"],
                "latency_ms": primary_hyp["latency_ms"],
            },
        }
        decision = predict_escalation(policy, first_pass)
        clip_id = row["clip_id"]
        primary_choices[clip_id] = primary
        specialist_choices[clip_id] = specialist
        cascade_choices[clip_id] = specialist if decision["escalate"] else primary
        cascade_probabilities[clip_id] = decision["probability_specialist_has_lower_WER"]

    quality = {
        "always_primary": _aggregate_quality(dev_rows, primary_choices),
        "selective_cascade": _aggregate_quality(dev_rows, cascade_choices),
        "always_specialist": _aggregate_quality(dev_rows, specialist_choices),
    }
    fallback_by_language = {}
    fallback_total = 0
    latency_values = []
    for language in LANGUAGES:
        lang_rows = [row for row in dev_rows if row["language"] == language]
        escalated = [row for row in lang_rows if cascade_choices[row["clip_id"]] == policy["models_by_language"][language]["specialist_system"]]
        fallback_total += len(escalated)
        primary_latencies = []
        cascade_latencies = []
        for row in lang_rows:
            model = policy["models_by_language"][language]
            primary_ms = row["hypotheses"][model["primary_system"]]["latency_ms"]
            specialist_ms = row["hypotheses"][model["specialist_system"]]["latency_ms"]
            selected_ms = None
            if primary_ms is not None and (
                row["clip_id"] not in {item["clip_id"] for item in escalated}
                or specialist_ms is not None
            ):
                selected_ms = float(primary_ms)
                if row["clip_id"] in {item["clip_id"] for item in escalated}:
                    selected_ms += float(specialist_ms)
                cascade_latencies.append(selected_ms)
                latency_values.append(selected_ms)
            if primary_ms is not None:
                primary_latencies.append(float(primary_ms))
        fallback_by_language[language] = {
            "dev_clips": len(lang_rows),
            "escalated_clips": len(escalated),
            "escalation_rate": len(escalated) / max(len(lang_rows), 1),
            "mean_primary_latency_ms": statistics.fmean(primary_latencies) if primary_latencies else None,
            "mean_estimated_sequential_latency_ms": statistics.fmean(cascade_latencies) if cascade_latencies else None,
            "timed_cascade_clips": len(cascade_latencies),
        }

    return {
        "status": "completed",
        "scope": "speaker-disjoint DEV; policy and threshold learned from human-gold TRAIN only",
        "dev_clips": len(dev_rows),
        "quality": quality,
        "fallback": {
            "total_escalated": fallback_total,
            "overall_escalation_rate": fallback_total / len(dev_rows),
            "per_language": fallback_by_language,
        },
        "speaker_clustered_wer_uncertainty": _speaker_bootstrap(
            dev_rows, primary_choices, cascade_choices, "wer", bootstrap_reps, seed
        ),
        "latency_interpretation": (
            "Sequential latency estimate = primary inference time plus specialist inference "
            "time only when escalated. It excludes model load, audio I/O, orchestration, "
            "queueing and memory-residency effects; measure end-to-end latency on target CPU "
            "before any deployment claim."
        ),
        "privacy": {
            "private_content_exported": False,
            "speaker_hmacs_not_exported": True,
            "clip_ids_not_exported": True,
            "references_and_hypotheses_not_exported": True,
        },
        "decision_boundary": (
            "Research only. No production routing change. Require positive speaker-cluster "
            "evidence or a pre-registered accuracy/latency trade-off, per-language non-regression, "
            "a newly locked final set and target-hardware end-to-end measurements."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Private TRAIN/DEV hypothesis JSONL; do not commit or upload")
    parser.add_argument("--primary-map", type=Path, required=True,
                        help="JSON mapping each target language to its cheap first-pass system ID")
    parser.add_argument("--specialist-map", type=Path, required=True,
                        help="JSON mapping each target language to its escalation system ID")
    parser.add_argument("--policy-out", type=Path, required=True,
                        help="Aggregate model policy without any row-level content")
    parser.add_argument("--summary-out", type=Path, required=True,
                        help="Aggregate-only DEV evaluation summary")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()
    paths = [
        args.input.expanduser().resolve(),
        args.primary_map.expanduser().resolve(),
        args.specialist_map.expanduser().resolve(),
        args.policy_out.expanduser().resolve(),
        args.summary_out.expanduser().resolve(),
    ]
    if len(set(paths)) != len(paths):
        parser.error("input, mapping, policy and summary paths must all be distinct")
    if args.policy_out.expanduser().is_symlink() or args.summary_out.expanduser().is_symlink():
        parser.error("output destinations must not be symbolic links")
    if not 200 <= args.bootstrap_reps <= 10000:
        parser.error("--bootstrap-reps must be in [200, 10000]")
    try:
        rows = load_rows(args.input)
        with args.primary_map.expanduser().open(encoding="utf-8") as handle:
            primary_map = json.load(handle)
        with args.specialist_map.expanduser().open(encoding="utf-8") as handle:
            specialist_map = json.load(handle)
        if not isinstance(primary_map, dict) or not isinstance(specialist_map, dict):
            raise EscalationError("candidate mappings must be JSON objects")
        policy = build_policy(rows, primary_map, specialist_map, folds=args.folds, seed=args.seed)
        report = evaluate_policy(rows, policy, bootstrap_reps=args.bootstrap_reps, seed=args.seed)
        write_json_atomic(args.policy_out, policy)
        write_json_atomic(args.summary_out, report)
    except (OSError, json.JSONDecodeError, RouterError, EscalationError, ValueError) as exc:
        print(f"SELECTIVE ESCALATION FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
