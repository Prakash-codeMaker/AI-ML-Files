#!/usr/bin/env python3
"""Aggregate-only quality and inference-cost diagnostics for SOVEREIGN's CPU router.

Reads the private TRAIN/DEV hypothesis manifest and a policy created by
evidence_first_router.py. All row-level text, references, clip IDs and speaker
HMACs remain local. The output contains aggregate metrics only.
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
    _predict_row,
    edit_distance,
    load_rows,
    normalize_text,
    wer_parts,
    write_json_atomic,
)


class DiagnosticError(ValueError):
    """Raised when the private inputs or saved policy are inconsistent."""


def cer_parts(reference: str, hypothesis: str) -> tuple[int, int]:
    """Return code-point CER after normalization, ignoring whitespace.

    Removing whitespace makes this character metric less sensitive to word
    segmentation. This is distinct from WER and is not an official benchmark
    scorer.
    """
    ref = normalize_text(reference).replace(" ", "")
    hyp = normalize_text(hypothesis).replace(" ", "")
    if not ref:
        raise DiagnosticError("gold reference becomes empty after CER normalization")
    return edit_distance(list(ref), list(hyp)), len(ref)


def _rank_percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[rank - 1]


def _distribution(values: list[float], unit: str) -> dict[str, Any]:
    return {
        "observations": len(values),
        "mean": statistics.fmean(values) if values else None,
        "p50": _rank_percentile(values, 0.50),
        "p95": _rank_percentile(values, 0.95),
        "unit": unit,
    }


def _aggregate_quality(
    rows: list[dict[str, Any]],
    selected_by_clip: dict[str, str],
) -> dict[str, Any]:
    totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"wer_errors": 0, "reference_words": 0,
                 "cer_errors": 0, "reference_codepoints": 0, "clips": 0}
    )
    for row in rows:
        system_id = selected_by_clip[row["clip_id"]]
        hypothesis = row["hypotheses"][system_id]["text"]
        wer_errors, ref_words = wer_parts(row["reference_gold"], hypothesis)
        cer_errors, ref_codepoints = cer_parts(row["reference_gold"], hypothesis)
        item = totals[row["language"]]
        item["wer_errors"] += wer_errors
        item["reference_words"] += ref_words
        item["cer_errors"] += cer_errors
        item["reference_codepoints"] += ref_codepoints
        item["clips"] += 1

    per_language: dict[str, Any] = {}
    for language in LANGUAGES:
        item = totals[language]
        per_language[language] = {
            **item,
            "wer": item["wer_errors"] / max(item["reference_words"], 1),
            "cer": item["cer_errors"] / max(item["reference_codepoints"], 1),
        }

    present = [per_language[language] for language in LANGUAGES]
    macro_wer = statistics.fmean(item["wer"] for item in present)
    macro_cer = statistics.fmean(item["cer"] for item in present)
    total_words = sum(item["reference_words"] for item in present)
    total_codepoints = sum(item["reference_codepoints"] for item in present)
    micro_wer = sum(item["wer_errors"] for item in present) / max(total_words, 1)
    micro_cer = sum(item["cer_errors"] for item in present) / max(total_codepoints, 1)
    return {
        "macro": {"wer": macro_wer, "cer": macro_cer},
        "micro": {"wer": micro_wer, "cer": micro_cer},
        "per_language": per_language,
    }


def _speaker_bootstrap(
    rows: list[dict[str, Any]],
    static_by_clip: dict[str, str],
    adaptive_by_clip: dict[str, str],
    metric: str,
    reps: int,
    seed: int,
) -> dict[str, Any]:
    """Paired, language-stratified speaker-cluster bootstrap.

    Positive deltas mean the adaptive route has lower error than the static
    route. Speakers, not utterances, are the resampling units.
    """
    grouped: dict[str, dict[str, list[tuple[int, int, int, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        language = row["language"]
        speaker = row["speaker_hmac"]
        if metric == "wer":
            static_error, denominator = wer_parts(
                row["reference_gold"], row["hypotheses"][static_by_clip[row["clip_id"]]]["text"]
            )
            adaptive_error, adaptive_denominator = wer_parts(
                row["reference_gold"], row["hypotheses"][adaptive_by_clip[row["clip_id"]]]["text"]
            )
        elif metric == "cer":
            static_error, denominator = cer_parts(
                row["reference_gold"], row["hypotheses"][static_by_clip[row["clip_id"]]]["text"]
            )
            adaptive_error, adaptive_denominator = cer_parts(
                row["reference_gold"], row["hypotheses"][adaptive_by_clip[row["clip_id"]]]["text"]
            )
        else:
            raise DiagnosticError(f"unsupported bootstrap metric: {metric}")
        grouped[language][speaker].append(
            (static_error, denominator, adaptive_error, adaptive_denominator)
        )

    rng = random.Random(seed)
    deltas: list[float] = []
    per_language_deltas: dict[str, list[float]] = {
        language: [] for language in LANGUAGES
    }
    for _ in range(reps):
        static_rates: list[float] = []
        adaptive_rates: list[float] = []
        for language in LANGUAGES:
            speakers = sorted(grouped[language])
            if len(speakers) < 2:
                raise DiagnosticError(
                    f"{language}: at least two DEV speakers are required for bootstrap"
                )
            sampled = [rng.choice(speakers) for _ in range(len(speakers))]
            static_errors = static_denominator = 0
            adaptive_errors = adaptive_denominator = 0
            for speaker in sampled:
                for se, sd, ae, ad in grouped[language][speaker]:
                    static_errors += se
                    static_denominator += sd
                    adaptive_errors += ae
                    adaptive_denominator += ad
            static_rate = static_errors / max(static_denominator, 1)
            adaptive_rate = adaptive_errors / max(adaptive_denominator, 1)
            static_rates.append(static_rate)
            adaptive_rates.append(adaptive_rate)
            per_language_deltas[language].append(
                (static_rate - adaptive_rate) * 100.0
            )
        deltas.append(
            (statistics.fmean(static_rates) - statistics.fmean(adaptive_rates)) * 100.0
        )

    deltas.sort()
    low_index = int(0.025 * (len(deltas) - 1))
    high_index = int(0.975 * (len(deltas) - 1))
    per_language = {}
    for language, values in per_language_deltas.items():
        ordered = sorted(values)
        per_language[language] = {
            "adaptive_improvement_over_static_pp": statistics.fmean(ordered),
            "speaker_cluster_bootstrap_95ci_pp": [
                ordered[low_index], ordered[high_index]
            ],
        }
    return {
        "adaptive_improvement_over_static_pp": statistics.fmean(deltas),
        "speaker_cluster_bootstrap_95ci_pp": [deltas[low_index], deltas[high_index]],
        "per_language": per_language,
        "bootstrap_replicates": reps,
        "seed": seed,
        "positive_means_adaptive_has_lower_error": True,
    }


def _runtime_metrics(
    rows: list[dict[str, Any]],
    selected_by_clip: dict[str, str],
) -> dict[str, Any]:
    """Summarise observed inference timings without inventing missing values."""
    selected_ms: list[float] = []
    selected_rtf: list[float] = []
    fanout_ms: list[float] = []
    fanout_rtf: list[float] = []
    incomplete_fanout = 0
    per_language: dict[str, dict[str, Any]] = {
        language: {
            "selected_ms": [], "selected_rtf": [],
            "fanout_ms": [], "fanout_rtf": [],
            "fanout_incomplete_clips": 0,
        }
        for language in LANGUAGES
    }

    for row in rows:
        language = row["language"]
        duration = row["duration_seconds"]
        selected_latency = row["hypotheses"][selected_by_clip[row["clip_id"]]]["latency_ms"]
        if selected_latency is not None:
            selected_ms.append(selected_latency)
            per_language[language]["selected_ms"].append(selected_latency)
            if duration is not None and duration > 0:
                rtf = selected_latency / 1000.0 / duration
                selected_rtf.append(rtf)
                per_language[language]["selected_rtf"].append(rtf)

        latencies = [item["latency_ms"] for item in row["hypotheses"].values()]
        if latencies and all(value is not None for value in latencies):
            total = float(sum(latencies))
            fanout_ms.append(total)
            per_language[language]["fanout_ms"].append(total)
            if duration is not None and duration > 0:
                rtf = total / 1000.0 / duration
                fanout_rtf.append(rtf)
                per_language[language]["fanout_rtf"].append(rtf)
        else:
            incomplete_fanout += 1
            per_language[language]["fanout_incomplete_clips"] += 1

    by_language = {}
    for language, values in per_language.items():
        by_language[language] = {
            "selected_candidate_inference_ms": _distribution(values["selected_ms"], "ms"),
            "selected_candidate_rtf": _distribution(values["selected_rtf"], "ratio"),
            "full_fanout_sum_candidate_inference_ms": _distribution(values["fanout_ms"], "ms"),
            "full_fanout_rtf": _distribution(values["fanout_rtf"], "ratio"),
            "clips_missing_one_or_more_candidate_timings": values["fanout_incomplete_clips"],
        }

    return {
        "selected_candidate_inference_ms": _distribution(selected_ms, "ms"),
        "selected_candidate_rtf": _distribution(selected_rtf, "ratio"),
        "full_fanout_sum_candidate_inference_ms": _distribution(fanout_ms, "ms"),
        "full_fanout_rtf": _distribution(fanout_rtf, "ratio"),
        "clips_missing_one_or_more_candidate_timings": incomplete_fanout,
        "per_language": by_language,
        "interpretation": (
            "Selected-candidate timing is not the latency of the current full-fan-out "
            "router. Full-fan-out timing is the sum of recorded candidate inference "
            "times for each clip; it excludes model loading, audio I/O, orchestration, "
            "queueing and process startup. Treat it as an inference-cost estimate, "
            "not measured end-to-end wall-clock latency. Missing timings are excluded, "
            "never imputed."
        ),
    }


def build_diagnostics(
    rows: list[dict[str, Any]],
    policy: dict[str, Any],
    bootstrap_reps: int = 2000,
    seed: int = 20261230,
) -> dict[str, Any]:
    if not 200 <= bootstrap_reps <= 10000:
        raise DiagnosticError("bootstrap_reps must be in [200, 10000]")
    if policy.get("training_split") != "human_gold_train_only":
        raise DiagnosticError("policy must be trained on human-gold TRAIN only")
    if policy.get("evaluation_split") != "speaker_disjoint_dev_only":
        raise DiagnosticError("policy must declare speaker-disjoint DEV evaluation")

    dev_rows = [row for row in rows if row["split"] == "dev"]
    if not dev_rows:
        raise DiagnosticError("no DEV rows are available")

    static_systems = policy.get("static_train_selected_system_by_language")
    if not isinstance(static_systems, dict):
        raise DiagnosticError("policy is missing TRAIN-selected static systems")

    static_by_clip: dict[str, str] = {}
    adaptive_by_clip: dict[str, str] = {}
    oracle_wer_by_clip: dict[str, str] = {}
    oracle_cer_by_clip: dict[str, str] = {}
    for row in dev_rows:
        language = row["language"]
        static_system = static_systems.get(language)
        if static_system not in row["hypotheses"]:
            raise DiagnosticError(f"{language}: static policy candidate is unavailable")
        static_by_clip[row["clip_id"]] = static_system
        adaptive_by_clip[row["clip_id"]] = _predict_row(policy, row)[0]
        oracle_wer_by_clip[row["clip_id"]] = min(
            sorted(row["hypotheses"]),
            key=lambda system: wer_parts(
                row["reference_gold"], row["hypotheses"][system]["text"]
            )[0],
        )
        oracle_cer_by_clip[row["clip_id"]] = min(
            sorted(row["hypotheses"]),
            key=lambda system: cer_parts(
                row["reference_gold"], row["hypotheses"][system]["text"]
            )[0],
        )

    quality = {
        "train_selected_static": _aggregate_quality(dev_rows, static_by_clip),
        "adaptive_router": _aggregate_quality(dev_rows, adaptive_by_clip),
        "oracle_wer_selected_upper_bound_only": _aggregate_quality(dev_rows, oracle_wer_by_clip),
        "oracle_cer_selected_upper_bound_only": _aggregate_quality(dev_rows, oracle_cer_by_clip),
    }
    quality["static_minus_adaptive_improvement_pp"] = {
        metric: (
            quality["train_selected_static"]["macro"][metric]
            - quality["adaptive_router"]["macro"][metric]
        ) * 100.0
        for metric in ("wer", "cer")
    }

    uncertainty = {
        "wer": _speaker_bootstrap(
            dev_rows, static_by_clip, adaptive_by_clip, "wer", bootstrap_reps, seed
        ),
        "cer": _speaker_bootstrap(
            dev_rows, static_by_clip, adaptive_by_clip, "cer", bootstrap_reps, seed + 1
        ),
    }
    runtime = {
        "train_selected_static": _runtime_metrics(dev_rows, static_by_clip),
        "adaptive_router": _runtime_metrics(dev_rows, adaptive_by_clip),
    }

    return {
        "status": "completed",
        "scope": "aggregate-only diagnostics on the same private speaker-disjoint DEV hypotheses used by the router report",
        "clips": len(dev_rows),
        "speakers_by_language": {
            language: len({
                row["speaker_hmac"] for row in dev_rows if row["language"] == language
            })
            for language in LANGUAGES
        },
        "quality": quality,
        "speaker_clustered_uncertainty": uncertainty,
        "runtime": runtime,
        "metric_definitions": {
            "wer": "Word edit distance divided by normalized reference whitespace-token count, using the router's NFC/casefold/punctuation normalization.",
            "cer": "Unicode code-point edit distance divided by normalized reference code-point count after removing whitespace, using the same normalization.",
            "macro": "Unweighted arithmetic mean of the four language rates.",
            "micro": "Total errors divided by total reference units across the four languages.",
            "bootstrap": "Paired, language-stratified resampling of DEV speaker clusters; positive static-minus-adaptive deltas favour the adaptive router.",
        },
        "privacy": {
            "private_content_exported": False,
            "speaker_hmacs_not_exported": True,
            "clip_ids_not_exported": True,
            "references_and_hypotheses_not_exported": True,
        },
        "decision_boundary": (
            "Research only. Do not promote from these diagnostics alone. Require a "
            "positive speaker-cluster confidence interval, per-language non-regression, "
            "a fresh locked final set, and measured end-to-end latency on the target CPU."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Private TRAIN/DEV hypothesis JSONL; do not upload or commit")
    parser.add_argument("--policy", type=Path, required=True,
                        help="Local policy JSON created by evidence_first_router.py")
    parser.add_argument("--summary-out", type=Path, required=True,
                        help="Aggregate-only diagnostics JSON")
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()

    paths = [
        args.input.expanduser().resolve(),
        args.policy.expanduser().resolve(),
        args.summary_out.expanduser().resolve(),
    ]
    if len(set(paths)) != 3:
        parser.error("input, policy and summary paths must be distinct")
    if args.summary_out.expanduser().is_symlink():
        parser.error("summary output must not be a symbolic link")

    try:
        rows = load_rows(args.input)
        with args.policy.expanduser().open("r", encoding="utf-8") as handle:
            policy = json.load(handle)
        if not isinstance(policy, dict):
            raise DiagnosticError("policy JSON must contain an object")
        report = build_diagnostics(rows, policy, args.bootstrap_reps, args.seed)
        write_json_atomic(args.summary_out, report)
    except (OSError, json.JSONDecodeError, RouterError, DiagnosticError, ValueError) as exc:
        print(f"EVIDENCE DIAGNOSTICS FAILED: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
