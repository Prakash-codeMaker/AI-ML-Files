#!/usr/bin/env python3
"""Merge privacy-safe per-language Indic DiarBench locked-evaluation shards."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any

LANGUAGES = ("assamese", "bengali", "hindi", "odia")
EXPECTED_TEST_ROWS = {"assamese": 27, "bengali": 104, "hindi": 94, "odia": 48}
TRACKS = ("track_a_non_overlap", "track_b_overlap")
BASELINE = "pravega_beam"


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def _combine_stats(entries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Combine additive counts exactly; pooled latency quantiles are intentionally omitted."""
    rows = list(entries.values())
    turns = sum(int(row.get("turns", 0)) for row in rows)
    wer_errors = sum(int(row.get("wer_errors", 0)) for row in rows)
    wer_units = sum(int(row.get("wer_units", 0)) for row in rows)
    cer_errors = sum(int(row.get("cer_errors", 0)) for row in rows)
    cer_units = sum(int(row.get("cer_units", 0)) for row in rows)
    recording_groups = sum(int(row.get("recording_groups", 0)) for row in rows)

    def weighted_mean(metric: str) -> float | None:
        pairs = [
            (float(row[metric]["mean"]), int(row.get("turns", 0)))
            for row in rows
            if isinstance(row.get(metric), dict) and row[metric].get("mean") is not None
        ]
        denominator = sum(weight for _, weight in pairs)
        return (
            sum(value * weight for value, weight in pairs) / denominator
            if denominator else None
        )

    return {
        "turns": turns,
        "recording_groups": recording_groups,
        "WER": wer_errors / wer_units if wer_units else None,
        "CER": cer_errors / cer_units if cer_units else None,
        "wer_errors": wer_errors,
        "wer_units": wer_units,
        "cer_errors": cer_errors,
        "cer_units": cer_units,
        "latency_seconds": {
            "mean": weighted_mean("latency_seconds"),
            "p50": None,
            "p90": None,
            "note": "pooled quantiles unavailable from per-language aggregates; see per_language",
        },
        "real_time_factor": {
            "mean": weighted_mean("real_time_factor"),
            "p50": None,
            "p90": None,
            "note": "pooled quantiles unavailable from per-language aggregates; see per_language",
        },
    }


def _combine_model_metrics(shards: list[dict[str, Any]], track: str, model: str) -> dict[str, Any]:
    per_language: dict[str, dict[str, Any]] = {}
    per_language_condition: dict[str, dict[str, Any]] = {}
    for shard in shards:
        language = shard["dataset"]["languages"][0]
        model_summary = shard["metrics_by_track"][track]["models"].get(model, {})
        language_summary = model_summary.get("per_language", {}).get(language)
        if language_summary is not None:
            per_language[language] = language_summary
        condition_summary = model_summary.get("per_language_condition", {}).get(language)
        if condition_summary:
            per_language_condition[language] = condition_summary

    ordered_per_language = {lang: per_language[lang] for lang in LANGUAGES if lang in per_language}
    overall = _combine_stats(ordered_per_language)
    wer_values = [entry["WER"] for entry in ordered_per_language.values() if entry.get("WER") is not None]
    cer_values = [entry["CER"] for entry in ordered_per_language.values() if entry.get("CER") is not None]
    overall["macro_WER_over_covered_languages"] = statistics.mean(wer_values) if wer_values else None
    overall["macro_CER_over_covered_languages"] = statistics.mean(cer_values) if cer_values else None
    overall["coverage_languages"] = list(ordered_per_language)
    overall["coverage_complete"] = set(ordered_per_language) == set(LANGUAGES)

    conditions = sorted({
        condition
        for language_conditions in per_language_condition.values()
        for condition in language_conditions
    })
    per_condition: dict[str, Any] = {}
    for condition in conditions:
        condition_entries = {
            lang: language_conditions[condition]
            for lang, language_conditions in per_language_condition.items()
            if condition in language_conditions
        }
        combined = _combine_stats(condition_entries)
        condition_wer = [
            entry["WER"] for entry in condition_entries.values()
            if entry.get("WER") is not None
        ]
        condition_cer = [
            entry["CER"] for entry in condition_entries.values()
            if entry.get("CER") is not None
        ]
        combined["macro_WER_over_covered_languages"] = (
            statistics.mean(condition_wer) if condition_wer else None
        )
        combined["macro_CER_over_covered_languages"] = (
            statistics.mean(condition_cer) if condition_cer else None
        )
        combined["coverage_languages"] = list(condition_entries)
        per_condition[condition] = combined

    return {
        "overall_micro": overall,
        "per_language": ordered_per_language,
        "per_language_condition": per_language_condition,
        "per_condition": per_condition,
    }


def _merge_bootstrap(shards: list[dict[str, Any]], track: str) -> dict[str, Any]:
    completed = []
    for shard in shards:
        summary = shard["paired_recording_cluster_bootstrap_by_track"].get(track, {})
        if summary.get("status") == "completed":
            completed.append((shard["dataset"]["languages"][0], summary))
    if not completed:
        return {
            "status": "not_estimable",
            "reason": "no language shard had enough independent recording clusters",
            "coverage_languages": [],
        }

    candidates = sorted({
        name
        for _, summary in completed
        for name in summary.get("comparisons", {})
    })
    merged_comparisons: dict[str, Any] = {}
    for candidate in candidates:
        per_language: dict[str, Any] = {}
        draws_by_language: dict[str, list[float]] = {}
        condition_per_language: dict[str, dict[str, Any]] = {}
        condition_draws: dict[str, dict[str, list[float]]] = {}
        for language, summary in completed:
            comparison = summary.get("comparisons", {}).get(candidate)
            if not comparison:
                continue
            details = comparison.get("per_language", {}).get(language)
            if details:
                per_language[language] = details
            draws = comparison.get("macro_bootstrap_draws_pp")
            if isinstance(draws, list) and draws:
                draws_by_language[language] = [float(value) for value in draws]
            for condition, condition_summary in comparison.get("by_condition", {}).items():
                details = condition_summary.get("per_language", {}).get(language)
                if details:
                    condition_per_language.setdefault(condition, {})[language] = details
                raw = condition_summary.get("macro_bootstrap_draws_pp")
                if isinstance(raw, list) and raw:
                    condition_draws.setdefault(condition, {})[language] = [
                        float(value) for value in raw
                    ]

        covered = [language for language in LANGUAGES if language in per_language]
        macro_draws: list[float] = []
        if draws_by_language and len({len(value) for value in draws_by_language.values()}) == 1:
            draw_count = len(next(iter(draws_by_language.values())))
            for index in range(draw_count):
                macro_draws.append(statistics.mean(
                    draws_by_language[language][index]
                    for language in LANGUAGES if language in draws_by_language
                ))
        point_values = [
            float(per_language[language]["improvement_pp"])
            for language in covered
        ]
        comparison_result: dict[str, Any] = {
            "paired_turns": sum(
                int(shard["metrics_by_track"].get(track, {}).get("models", {})
                    .get(BASELINE, {}).get("per_language", {})
                    .get(language, {}).get("turns", 0))
                for shard in shards
                for language in shard["dataset"]["languages"]
            ),
            "coverage_languages": covered,
            "macro_improvement_pp_over_covered_languages": (
                statistics.mean(point_values) if point_values else None
            ),
            "macro_ci95_pp_over_covered_languages": [
                _percentile(macro_draws, 0.025),
                _percentile(macro_draws, 0.975),
            ] if macro_draws else None,
            "per_language": {lang: per_language[lang] for lang in covered},
            "method": (
                "paired bootstrap over complete recording_id clusters within each language; "
                "language-specific random streams are merged into the unweighted macro"
            ),
        }

        merged_conditions: dict[str, Any] = {}
        for condition, entries in condition_per_language.items():
            condition_covered = [lang for lang in LANGUAGES if lang in entries]
            raw_by_language = condition_draws.get(condition, {})
            merged_draws = []
            if raw_by_language and len({len(value) for value in raw_by_language.values()}) == 1:
                n = len(next(iter(raw_by_language.values())))
                merged_draws = [
                    statistics.mean(raw_by_language[lang][i] for lang in LANGUAGES if lang in raw_by_language)
                    for i in range(n)
                ]
            values = [float(entries[lang]["improvement_pp"]) for lang in condition_covered]
            merged_conditions[condition] = {
                "coverage_languages": condition_covered,
                "macro_improvement_pp_over_covered_languages": (
                    statistics.mean(values) if values else None
                ),
                "ci95_pp_over_covered_languages": [
                    _percentile(merged_draws, 0.025),
                    _percentile(merged_draws, 0.975),
                ] if merged_draws else None,
                "per_language": {
                    lang: entries[lang] for lang in condition_covered
                },
            }
        comparison_result["by_condition"] = merged_conditions
        merged_comparisons[candidate] = comparison_result

    first = completed[0][1]
    return {
        "status": "completed" if set(language for language, _ in completed) == set(LANGUAGES) else "partially_estimable",
        "replicates": first.get("replicates"),
        "seed": first.get("seed"),
        "baseline": first.get("baseline", BASELINE),
        "coverage_languages": [language for language in LANGUAGES if any(x[0] == language for x in completed)],
        "comparisons": merged_comparisons,
        "limitations": [
            "Macro intervals combine independent, language-specific recording-cluster bootstrap streams.",
            "A language without at least two recording clusters is excluded from the estimable interval and named in coverage.",
            "Condition-level intervals use only languages with turns in that condition.",
        ],
    }


def merge_shard_summaries(shards: list[dict[str, Any]]) -> dict[str, Any]:
    if len(shards) != len(LANGUAGES):
        raise ValueError(f"expected exactly {len(LANGUAGES)} language shards")
    by_language: dict[str, dict[str, Any]] = {}
    for shard in shards:
        languages = shard.get("dataset", {}).get("languages")
        if not isinstance(languages, list) or len(languages) != 1:
            raise ValueError("each shard must contain exactly one target language")
        language = languages[0]
        if language not in LANGUAGES or language in by_language:
            raise ValueError(f"invalid or duplicate language shard: {language!r}")
        if shard.get("status") != "completed":
            raise ValueError(f"{language} shard did not complete")
        expected = EXPECTED_TEST_ROWS[language]
        if shard["dataset"].get("test_clips_read") != expected:
            raise ValueError(f"{language} did not read its exact pinned row count")
        if shard["dataset"].get("test_clips_expected_from_footer") != expected:
            raise ValueError(f"{language} footer row count does not match")
        by_language[language] = shard
    if set(by_language) != set(LANGUAGES):
        raise ValueError("one or more required languages are missing")

    ordered = [by_language[language] for language in LANGUAGES]
    first = ordered[0]
    for shard in ordered[1:]:
        for key in ("source_commit", "dataset", "models", "evaluation_contract"):
            if key == "dataset":
                left, right = first[key], shard[key]
                for dataset_key in ("id", "revision", "split", "license", "attribution"):
                    if left.get(dataset_key) != right.get(dataset_key):
                        raise ValueError(f"dataset pin mismatch across language shards: {dataset_key}")
            elif first.get(key) != shard.get(key):
                raise ValueError(f"shard mismatch for {key}")

    metrics_by_track = {}
    bootstrap_by_track = {}
    track_definitions = {}
    matched_crop_sets = {}
    for track in TRACKS:
        template = next((shard["track_definitions"][track] for shard in ordered), None)
        if template is None:
            raise ValueError(f"missing track definition: {track}")
        definition = dict(template)
        definition["eligible_turns"] = sum(
            int(shard["track_definitions"][track].get("eligible_turns", 0))
            for shard in ordered
        )
        track_definitions[track] = definition

        model_names = sorted({
            name
            for shard in ordered
            for name in shard["metrics_by_track"].get(track, {}).get("models", {})
        })
        models = {
            model: _combine_model_metrics(ordered, track, model)
            for model in model_names
        }
        metrics_by_track[track] = {
            "status": "completed" if any(
                model_summary["overall_micro"]["turns"] > 0
                for model_summary in models.values()
            ) else "not_available",
            "models": models,
        }
        bootstrap_by_track[track] = _merge_bootstrap(ordered, track)

        matched = [
            shard["matched_crop_sets"].get(track, {})
            for shard in ordered
            if int(shard["matched_crop_sets"].get(track, {}).get("unique_crops", 0)) > 0
        ]
        turn_counts = {name: 0 for name in model_names}
        for shard_match in matched:
            for name, count in shard_match.get("turns_per_model", {}).items():
                turn_counts[name] = turn_counts.get(name, 0) + int(count)
        matched_crop_sets[track] = {
            "matched": bool(matched) and all(item.get("matched") for item in matched),
            "models": model_names,
            "turns_per_model": turn_counts,
            "unique_crops": sum(int(item.get("unique_crops", 0)) for item in matched),
            "coverage_languages": [
                language for language, shard in zip(LANGUAGES, ordered)
                if shard["matched_crop_sets"].get(track, {}).get("matched")
            ],
        }

    diagnostics = {
        language: by_language[language]["dataset_diagnostics"][language]
        for language in LANGUAGES
    }
    test_clips = sum(EXPECTED_TEST_ROWS.values())
    return {
        "status": "completed",
        "protocol": "SOVEREIGN Indic DiarBench one-time locked-test CPU evaluation (parallel language shards)",
        "source_commit": first["source_commit"],
        "dataset": {
            **{
                key: first["dataset"].get(key)
                for key in ("id", "revision", "split", "license", "attribution")
            },
            "test_clips_read": test_clips,
            "test_clips_expected_from_footer": test_clips,
            "languages": list(LANGUAGES),
            "source_audio_exported": False,
            "transcripts_exported": False,
            "hypotheses_exported": False,
            "raw_or_pseudonymous_identifiers_exported": False,
        },
        "models": first["models"],
        "track_definitions": track_definitions,
        "evaluation_contract": {
            **first["evaluation_contract"],
            "execution": "four isolated language jobs; every job repeated the synthetic-silence model-cache preflight before opening only its assigned language config",
            "publisher_test_used_for_training": False,
            "publisher_test_used_for_tuning": False,
            "publisher_test_used_for_model_selection": False,
            "test_split_opened_after_frozen_model_preflight": True,
        },
        "dataset_diagnostics": diagnostics,
        "matched_crop_sets": matched_crop_sets,
        "metrics_by_track": metrics_by_track,
        "paired_recording_cluster_bootstrap_by_track": bootstrap_by_track,
        "source_recording_groups_by_language": {
            language: int(
                by_language[language]["dataset_diagnostics"][language].get(
                    "unique_recording_groups", 0
                )
            )
            for language in LANGUAGES
        },
        "bootstrap_recording_groups_by_track": {
            track: {
                language: (
                    by_language[language]["metrics_by_track"][track]
                    ["models"][BASELINE]["per_language"].get(language, {})
                    .get("recording_groups")
                )
                for language in LANGUAGES
            }
            for track in TRACKS
        },
        "model_load_seconds_by_language": {
            language: by_language[language].get("model_load_seconds", {})
            for language in LANGUAGES
        },
        "runtime": {
            "torch_threads_per_job": 4,
            "peak_rss_mb_max_across_language_jobs": max(
                float(shard.get("runtime", {}).get("peak_rss_mb", 0.0))
                for shard in ordered
            ),
            "bootstrap_replicates": int(first["runtime"]["bootstrap_replicates"]),
            "bootstrap_seed": int(first["runtime"]["bootstrap_seed"]),
            "language_jobs": len(LANGUAGES),
        },
        "limitations": list(first.get("limitations", [])) + [
            "Pooled latency quantiles are not reconstructed from per-language aggregates; consult per-language latency distributions.",
            "This is a one-time public-test evaluation; do not use the scores for training, tuning, routing, or model selection.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    shards = []
    for language in LANGUAGES:
        path = args.input_dir / f"sovereign-diarbench-{language}" / "summary.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing completed language summary: {path}")
        shards.append(json.loads(path.read_text(encoding="utf-8")))
    merged = merge_shard_summaries(shards)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(merged, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": merged["status"],
        "dataset_test_clips": merged["dataset"]["test_clips_read"],
        "languages": merged["dataset"]["languages"],
        "track_a_non_overlap_turns": merged["track_definitions"]["track_a_non_overlap"]["eligible_turns"],
        "track_b_overlap_turns": merged["track_definitions"]["track_b_overlap"]["eligible_turns"],
        "output": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    main()
