#!/usr/bin/env python3
"""Sentence-group bootstrap uncertainty for an existing FLEURS ASR JSON report.

This reads only a saved prediction/metric JSON report. It never loads audio,
downloads data, changes model selection, or trains a model. FLEURS id values
identify sentence groups, not speakers; intervals are therefore NOT speaker CIs.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    import regex
except ImportError as exc:  # pragma: no cover
    raise ImportError("Install the regex package to calculate Unicode grapheme clusters") from exc


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFC", str(value or "")).casefold()
    chars = []
    for char in value:
        if unicodedata.category(char).startswith("P"):
            continue
        chars.append(" " if char.isspace() else char)
    return " ".join("".join(chars).split())


def levenshtein(reference: list[str], hypothesis: list[str]) -> int:
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref_token in enumerate(reference, 1):
        current = [i]
        for j, hyp_token in enumerate(hypothesis, 1):
            current.append(min(
                previous[j - 1] + (ref_token != hyp_token),
                current[j - 1] + 1,
                previous[j] + 1,
            ))
        previous = current
    return previous[-1]


def row_counts(row: dict[str, Any]) -> dict[str, int]:
    reference = normalize_text(str(row.get("reference", "")))
    prediction = normalize_text(str(row.get("prediction", "")))
    if not reference:
        raise ValueError("every baseline row must have a non-empty reference")
    ref_words = reference.split()
    hyp_words = prediction.split() if prediction else []
    ref_graphemes = regex.findall(r"\X", reference)
    hyp_graphemes = regex.findall(r"\X", prediction) if prediction else []
    return {
        "word_errors": levenshtein(ref_words, hyp_words),
        "reference_words": len(ref_words),
        "grapheme_errors": levenshtein(ref_graphemes, hyp_graphemes),
        "reference_graphemes": len(ref_graphemes),
    }


def _micro(rows: list[dict[str, int]]) -> dict[str, float]:
    word_errors = sum(row["word_errors"] for row in rows)
    reference_words = sum(row["reference_words"] for row in rows)
    grapheme_errors = sum(row["grapheme_errors"] for row in rows)
    reference_graphemes = sum(row["reference_graphemes"] for row in rows)
    return {
        "micro_wer_percent": 100.0 * word_errors / max(1, reference_words),
        "micro_grapheme_cer_percent": 100.0 * grapheme_errors / max(1, reference_graphemes),
    }


def percentile(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("cannot calculate a percentile from an empty sample")
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def bootstrap_report(
    report: dict[str, Any],
    *,
    resamples: int = 5000,
    seed: int = 20261229,
) -> dict[str, Any]:
    if resamples < 100:
        raise ValueError("resamples must be at least 100")
    rows = report.get("results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("report must contain a non-empty results list")

    grouped: dict[str, dict[str, list[dict[str, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    seen_audio: set[str] = set()
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"result row {index} must be an object")
        language = str(row.get("language_config") or "")
        sentence_id = row.get("publisher_test_id")
        audio_hash = str(row.get("source_audio_sha256") or "").lower()
        if not language or sentence_id is None:
            raise ValueError(f"result row {index} lacks language_config or publisher_test_id")
        if len(audio_hash) != 64 or any(c not in "0123456789abcdef" for c in audio_hash):
            raise ValueError(f"result row {index} has invalid source_audio_sha256")
        if audio_hash in seen_audio:
            raise ValueError(f"duplicate source audio hash in report: {audio_hash}")
        seen_audio.add(audio_hash)
        grouped[language][str(sentence_id)].append(row_counts(row))

    languages = sorted(grouped)
    if len(languages) < 2:
        raise ValueError("at least two language configurations are required")
    expected_languages = report.get("dataset", {}).get("configs")
    if expected_languages and set(expected_languages) != set(languages):
        raise ValueError("reported language configurations do not match the results")
    group_counts = {language: len(grouped[language]) for language in languages}
    if any(count < 2 for count in group_counts.values()):
        raise ValueError("each language needs at least two sentence groups")

    point_per_language = {
        language: _micro([row for group in grouped[language].values() for row in group])
        for language in languages
    }
    all_rows = [row for language in languages for group in grouped[language].values() for row in group]
    pooled_point = _micro(all_rows)
    macro_point = {
        "macro_wer_percent": sum(x["micro_wer_percent"] for x in point_per_language.values()) / len(languages),
        "macro_grapheme_cer_percent": sum(
            x["micro_grapheme_cer_percent"] for x in point_per_language.values()
        ) / len(languages),
    }

    rng = random.Random(seed)
    draws: dict[str, list[float]] = {
        "pooled_micro_wer_percent": [],
        "pooled_micro_grapheme_cer_percent": [],
        "fixed_language_macro_wer_percent": [],
        "fixed_language_macro_grapheme_cer_percent": [],
    }
    per_language_draws = {
        language: {"wer": [], "grapheme_cer": []} for language in languages
    }
    for _ in range(resamples):
        sampled_rows = []
        language_wer = []
        language_cer = []
        for language in languages:
            groups = grouped[language]
            ids = list(groups)
            selected_ids = [ids[rng.randrange(len(ids))] for _ in ids]
            sampled = [row for sentence_id in selected_ids for row in groups[sentence_id]]
            metric = _micro(sampled)
            per_language_draws[language]["wer"].append(metric["micro_wer_percent"])
            per_language_draws[language]["grapheme_cer"].append(
                metric["micro_grapheme_cer_percent"]
            )
            language_wer.append(metric["micro_wer_percent"])
            language_cer.append(metric["micro_grapheme_cer_percent"])
            sampled_rows.extend(sampled)
        pooled = _micro(sampled_rows)
        draws["pooled_micro_wer_percent"].append(pooled["micro_wer_percent"])
        draws["pooled_micro_grapheme_cer_percent"].append(
            pooled["micro_grapheme_cer_percent"]
        )
        draws["fixed_language_macro_wer_percent"].append(sum(language_wer) / len(languages))
        draws["fixed_language_macro_grapheme_cer_percent"].append(
            sum(language_cer) / len(languages)
        )

    def ci(values: list[float]) -> list[float]:
        return [percentile(values, 0.025), percentile(values, 0.975)]

    per_language = {}
    for language in languages:
        metric = point_per_language[language]
        per_language[language] = {
            "sentence_group_count": group_counts[language],
            "recording_count": sum(len(x) for x in grouped[language].values()),
            "micro_wer_percent": metric["micro_wer_percent"],
            "micro_wer_95_ci": ci(per_language_draws[language]["wer"]),
            "micro_grapheme_cer_percent": metric["micro_grapheme_cer_percent"],
            "micro_grapheme_cer_95_ci": ci(per_language_draws[language]["grapheme_cer"]),
        }

    return {
        "status": "PASS",
        "method": "stratified_sentence_group_bootstrap",
        "resamples": resamples,
        "seed": seed,
        "confidence_level": 0.95,
        "resampling_unit": "publisher_test_id (sentence group), resampled within language",
        "language_estimand": "fixed four-language set; macro interval conditions on these four languages",
        "speaker_uncertainty": "NOT_ESTIMATED: FLEURS converted rows do not expose speaker IDs",
        "recordings": len(rows),
        "unique_source_audio_hashes": len(seen_audio),
        "per_language": per_language,
        "pooled_micro": {
            **pooled_point,
            "wer_95_ci": ci(draws["pooled_micro_wer_percent"]),
            "grapheme_cer_95_ci": ci(draws["pooled_micro_grapheme_cer_percent"]),
        },
        "fixed_language_macro": {
            **macro_point,
            "wer_95_ci": ci(draws["fixed_language_macro_wer_percent"]),
            "grapheme_cer_95_ci": ci(draws["fixed_language_macro_grapheme_cer_percent"]),
        },
        "interpretation_limits": [
            "Sentence groups are not speakers and do not provide speaker-disjoint uncertainty.",
            "Macro intervals condition on the four specified languages; they do not resample languages.",
            "This is a descriptive uncertainty analysis, not model selection or a claim of spontaneous-speech generalization.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Existing four-language pilot JSON report")
    parser.add_argument("--out", type=Path, default=Path("reports/fleurs_sentence_group_bootstrap.json"))
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    result = bootstrap_report(report, resamples=args.resamples, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "recordings": result["recordings"],
        "sentence_groups": {k: v["sentence_group_count"] for k, v in result["per_language"].items()},
        "pooled_micro": result["pooled_micro"],
        "fixed_language_macro": result["fixed_language_macro"],
        "out": str(args.out),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
