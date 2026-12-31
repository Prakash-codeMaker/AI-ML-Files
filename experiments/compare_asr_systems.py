#!/usr/bin/env python3
"""Paired, speaker-clustered ASR comparison from local DEV hypotheses.

The input contains references and hypotheses and must stay on the user's local
machine. The output is aggregate-only: no transcript, audio path, clip ID,
speaker HMAC, or audio hash is written.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    """Raised when a benchmark manifest violates the paired DEV contract."""


def normalize_text(value: str) -> str:
    """NFC + casefold + punctuation removal; preserves native scripts."""
    value = unicodedata.normalize("NFC", str(value or "")).casefold()
    kept = []
    for char in value:
        category = unicodedata.category(char)
        kept.append(char if category[0] in {"L", "N", "M"} or char.isspace() else " ")
    return " ".join("".join(kept).split())


def edit_distance(left: list[str], right: list[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (a != b),
            ))
        previous = current
    return previous[-1]


def _latency(value: Any, *, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"{label}: latency_seconds must be numeric")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ContractError(f"{label}: latency_seconds must be finite and non-negative")
    return value


def load_rows(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    seen_clips: set[str] = set()
    seen_audio: set[str] = set()
    systems: list[str] | None = None

    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"line {line_number}: invalid JSON") from exc
            if not isinstance(raw, dict):
                raise ContractError(f"line {line_number}: expected a JSON object")

            # This harness handles only a fixed held-out DEV set. Never score TEST.
            split = str(raw.get("split") or "").strip().lower()
            if split != "dev":
                raise ContractError(f"line {line_number}: split must be 'dev'; TEST/other splits are refused")

            clip_id = str(raw.get("clip_id") or "").strip()
            language = str(raw.get("language") or "").strip().lower()
            domain = str(raw.get("domain") or "").strip().lower()
            audio_hash = str(raw.get("audio_sha256") or "").strip().lower()
            speaker_hmac = str(raw.get("speaker_hmac") or "").strip().lower()
            reference = raw.get("reference")
            duration = raw.get("duration_seconds")
            hypotheses = raw.get("hypotheses")

            if not clip_id or clip_id in seen_clips:
                raise ContractError(f"line {line_number}: clip_id is blank or duplicated")
            seen_clips.add(clip_id)
            if not language or not domain:
                raise ContractError(f"line {line_number}: language and domain are required")
            if not HEX64.fullmatch(audio_hash) or audio_hash in seen_audio:
                raise ContractError(f"line {line_number}: audio_sha256 is invalid or duplicated")
            seen_audio.add(audio_hash)
            if not HEX64.fullmatch(speaker_hmac):
                raise ContractError(f"line {line_number}: speaker_hmac must be a 64-character HMAC")
            if not isinstance(reference, str) or not normalize_text(reference):
                raise ContractError(f"line {line_number}: non-empty native-script reference is required")
            if isinstance(duration, bool) or not isinstance(duration, (int, float)):
                raise ContractError(f"line {line_number}: duration_seconds must be numeric")
            duration = float(duration)
            if not math.isfinite(duration) or duration <= 0:
                raise ContractError(f"line {line_number}: duration_seconds must be positive and finite")
            if not isinstance(hypotheses, dict) or len(hypotheses) < 2:
                raise ContractError(f"line {line_number}: hypotheses must contain at least two ASR systems")

            names = sorted(str(name).strip() for name in hypotheses if str(name).strip())
            if len(names) != len(hypotheses):
                raise ContractError(f"line {line_number}: blank or duplicate system name")
            if systems is None:
                systems = names
            elif names != systems:
                raise ContractError(f"line {line_number}: incomplete system coverage; every system must score every clip")

            reference_norm = normalize_text(reference)
            ref_words = reference_norm.split()
            ref_chars = [char for char in reference_norm if not char.isspace()]
            model_counts: dict[str, dict[str, Any]] = {}
            for system in systems:
                item = hypotheses[system]
                if isinstance(item, str):
                    text = item
                    latency = None
                elif isinstance(item, dict):
                    text = item.get("text")
                    latency = _latency(item.get("latency_seconds"), label=f"line {line_number}/{system}")
                else:
                    raise ContractError(f"line {line_number}: hypothesis for {system} must be text or an object")
                if not isinstance(text, str):
                    raise ContractError(f"line {line_number}: hypothesis text for {system} must be a string")
                hyp_norm = normalize_text(text)
                hyp_words = hyp_norm.split()
                hyp_chars = [char for char in hyp_norm if not char.isspace()]
                model_counts[system] = {
                    "word_errors": edit_distance(ref_words, hyp_words),
                    "reference_words": len(ref_words),
                    "char_errors": edit_distance(ref_chars, hyp_chars),
                    "reference_characters": len(ref_chars),
                    "latency_seconds": latency,
                }

            rows.append({
                "language": language,
                "domain": domain,
                "speaker_hmac": speaker_hmac,
                "duration_seconds": duration,
                "model_counts": model_counts,
            })

    if not rows:
        raise ContractError("benchmark input has no DEV rows")
    if systems is None or len(systems) < 2:
        raise ContractError("at least two ASR systems are required")
    return rows, systems


def _aggregate(rows: list[dict[str, Any]], systems: list[str]) -> dict[str, Any]:
    if not rows:
        raise ContractError("cannot aggregate an empty subset")
    languages = sorted({row["language"] for row in rows})
    per_language: dict[str, Any] = {}
    totals: dict[str, dict[str, Any]] = {
        system: {
            "word_errors": 0, "reference_words": 0,
            "char_errors": 0, "reference_characters": 0,
        }
        for system in systems
    }
    latency_by_system: dict[str, list[float]] = {system: [] for system in systems}
    latency_audio_by_system: dict[str, float] = {system: 0.0 for system in systems}
    for language in languages:
        subset = [row for row in rows if row["language"] == language]
        per_language[language] = {
            "clips": len(subset),
            "speakers": len({row["speaker_hmac"] for row in subset}),
            "audio_hours": sum(row["duration_seconds"] for row in subset) / 3600.0,
            "systems": {},
        }
        for system in systems:
            sums = {key: 0.0 for key in ("word_errors", "reference_words", "char_errors", "reference_characters")}
            latencies = []
            for row in subset:
                values = row["model_counts"][system]
                for key in sums:
                    sums[key] += values[key]
                if values["latency_seconds"] is not None:
                    latencies.append(values["latency_seconds"])
            wer = sums["word_errors"] / sums["reference_words"]
            cer = sums["char_errors"] / sums["reference_characters"]
            metric = {
                "wer": wer,
                "cer": cer,
                "word_errors": int(sums["word_errors"]),
                "reference_words": int(sums["reference_words"]),
                "char_errors": int(sums["char_errors"]),
                "reference_characters": int(sums["reference_characters"]),
            }
            if latencies:
                metric["mean_latency_seconds"] = statistics.fmean(latencies)
                metric["p50_latency_seconds"] = _quantile(latencies, 0.50)
                metric["p95_latency_seconds"] = _quantile(latencies, 0.95)
                metric["real_time_factor"] = (
                    sum(latencies)
                    / sum(row["duration_seconds"] for row in subset
                          if row["model_counts"][system]["latency_seconds"] is not None)
                )
                metric["latency_samples"] = len(latencies)
            per_language[language]["systems"][system] = metric
            for key in sums:
                totals[system][key] += sums[key]
            latency_by_system[system].extend(latencies)
            latency_audio_by_system[system] += sum(
                row["duration_seconds"] for row in subset
                if row["model_counts"][system]["latency_seconds"] is not None
            )

    per_system: dict[str, Any] = {}
    for system in systems:
        language_metrics = [per_language[lang]["systems"][system] for lang in languages]
        result = {
            "macro_wer": statistics.fmean(item["wer"] for item in language_metrics),
            "macro_cer": statistics.fmean(item["cer"] for item in language_metrics),
            "micro_wer": totals[system]["word_errors"] / totals[system]["reference_words"],
            "micro_cer": totals[system]["char_errors"] / totals[system]["reference_characters"],
            "word_errors": int(totals[system]["word_errors"]),
            "reference_words": int(totals[system]["reference_words"]),
            "char_errors": int(totals[system]["char_errors"]),
            "reference_characters": int(totals[system]["reference_characters"]),
        }
        if latency_by_system[system]:
            latencies = latency_by_system[system]
            result["mean_latency_seconds"] = statistics.fmean(latencies)
            result["p50_latency_seconds"] = _quantile(latencies, 0.50)
            result["p95_latency_seconds"] = _quantile(latencies, 0.95)
            result["real_time_factor"] = sum(latencies) / latency_audio_by_system[system]
            result["latency_samples"] = len(latencies)
        per_system[system] = result

    return {
        "clips": len(rows),
        "speakers": len({row["speaker_hmac"] for row in rows}),
        "audio_hours": sum(row["duration_seconds"] for row in rows) / 3600.0,
        "languages": per_language,
        "systems": per_system,
    }


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def _speaker_cluster_bootstrap(
    rows: list[dict[str, Any]],
    systems: list[str],
    candidate_system: str,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    by_language: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_language[row["language"]][row["speaker_hmac"]].append(row)
    for language, speakers in by_language.items():
        if len(speakers) < 2:
            raise ContractError(f"{language}: at least two independent DEV speakers are required for bootstrap")

    rng = random.Random(seed)
    metrics = ("macro_wer", "macro_cer", "micro_wer", "micro_cer")
    baselines = [system for system in systems if system != candidate_system]
    deltas: dict[str, dict[str, list[float]]] = {
        system: {metric: [] for metric in metrics}
        for system in baselines
    }
    # Also retain uncertainty by language. The top-line macro interval alone
    # can hide a language-specific regression behind gains elsewhere.
    language_deltas: dict[str, dict[str, dict[str, list[float]]]] = {
        language: {
            system: {"wer": [], "cer": []}
            for system in baselines
        }
        for language in sorted(by_language)
    }
    point = _aggregate(rows, systems)["systems"]
    language_point = {
        language: _aggregate(
            [row for speakers in by_language[language].values() for row in speakers],
            systems,
        )["systems"]
        for language in sorted(by_language)
    }

    for _ in range(replicates):
        sampled_rows: list[dict[str, Any]] = []
        sampled_by_language: dict[str, list[dict[str, Any]]] = {}
        for language in sorted(by_language):
            speakers = by_language[language]
            speaker_ids = list(speakers)
            picks = [rng.choice(speaker_ids) for _ in speaker_ids]
            language_rows: list[dict[str, Any]] = []
            for speaker_id in picks:
                cluster_rows = speakers[speaker_id]
                language_rows.extend(cluster_rows)
                sampled_rows.extend(cluster_rows)
            sampled_by_language[language] = language_rows

        aggregate = _aggregate(sampled_rows, systems)
        candidate = aggregate["systems"][candidate_system]
        for system in baselines:
            baseline = aggregate["systems"][system]
            for metric in metrics:
                deltas[system][metric].append(candidate[metric] - baseline[metric])

        for language, language_rows in sampled_by_language.items():
            language_systems = _aggregate(language_rows, systems)["systems"]
            language_candidate = language_systems[candidate_system]
            for system in baselines:
                language_baseline = language_systems[system]
                language_deltas[language][system]["wer"].append(
                    language_candidate["micro_wer"] - language_baseline["micro_wer"]
                )
                language_deltas[language][system]["cer"].append(
                    language_candidate["micro_cer"] - language_baseline["micro_cer"]
                )

    result: dict[str, Any] = {}
    for system in baselines:
        result[system] = {}
        for metric in metrics:
            values = deltas[system][metric]
            lower, upper = _quantile(values, 0.025), _quantile(values, 0.975)
            result[system][metric] = {
                "candidate_minus_baseline": point[candidate_system][metric] - point[system][metric],
                "ci95_lower": lower,
                "ci95_upper": upper,
                "ci_excludes_zero": upper < 0 or lower > 0,
                "interpretation": "candidate_better" if upper < 0 else "candidate_worse" if lower > 0 else "inconclusive",
            }

    by_language_result: dict[str, Any] = {}
    for language in sorted(language_deltas):
        by_language_result[language] = {}
        for system in baselines:
            by_language_result[language][system] = {}
            for metric in ("wer", "cer"):
                values = language_deltas[language][system][metric]
                lower, upper = _quantile(values, 0.025), _quantile(values, 0.975)
                point_metric = "micro_wer" if metric == "wer" else "micro_cer"
                candidate_value = language_point[language][candidate_system][point_metric]
                baseline_value = language_point[language][system][point_metric]
                by_language_result[language][system][metric] = {
                    "candidate_minus_baseline": candidate_value - baseline_value,
                    "ci95_lower": lower,
                    "ci95_upper": upper,
                    "ci_excludes_zero": upper < 0 or lower > 0,
                    "interpretation": "candidate_better" if upper < 0 else "candidate_worse" if lower > 0 else "inconclusive",
                }

    return {
        "method": "paired speaker-cluster bootstrap, stratified by language",
        "speaker_clustered": True,
        "replicates": replicates,
        "seed": seed,
        "candidate_system": candidate_system,
        "comparisons": result,
        "by_language": by_language_result,
    }


def compare(
    rows: list[dict[str, Any]],
    systems: list[str],
    *,
    candidate_system: str,
    replicates: int = 10000,
    seed: int = 20261231,
) -> dict[str, Any]:
    if not 1000 <= replicates <= 100000:
        raise ValueError("replicates must be between 1000 and 100000")
    if candidate_system not in systems:
        raise ContractError(f"candidate system {candidate_system!r} is absent from the DEV rows")
    languages = sorted({row["language"] for row in rows})
    if len(languages) < 2:
        raise ContractError("a multilingual comparison requires at least two languages")
    aggregate = _aggregate(rows, systems)
    domains = {}
    for domain in sorted({row["domain"] for row in rows}):
        domain_rows = [row for row in rows if row["domain"] == domain]
        domains[domain] = _aggregate(domain_rows, systems)

    return {
        "status": "completed",
        "benchmark": "SOVEREIGN matched Indic ASR DEV comparison",
        "split": "dev",
        "languages": languages,
        "systems": systems,
        "candidate_system": candidate_system,
        "overall": aggregate,
        "by_domain": domains,
        "paired_confidence_intervals": _speaker_cluster_bootstrap(
            rows, systems, candidate_system, replicates=replicates, seed=seed
        ),
        "protocol": {
            "normalization": "Unicode NFC, casefold, punctuation-to-space; no transliteration; preserve native script",
            "wer": "whitespace-delimited native-script token edit distance",
            "cer": "non-whitespace Unicode codepoint edit distance",
            "primary_resampling_unit": "speaker_hmac",
            "publisher_test_split_accessed": False,
            "raw_audio_or_transcripts_in_output": False,
            "audio_uploaded_by_this_script": False,
        },
        "promotion_eligible": False,
        "interpretation": "A DEV benchmark only. This report does not establish universal superiority or release eligibility.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Private local DEV JSONL; do not commit or upload")
    parser.add_argument("--output", type=Path, required=True, help="Aggregate-only JSON output")
    parser.add_argument("--candidate", required=True, help="Exact system name to compare against every other system")
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args()

    rows, systems = load_rows(args.input)
    result = compare(rows, systems, candidate_system=args.candidate, replicates=args.replicates, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "clips": result["overall"]["clips"],
        "speakers": result["overall"]["speakers"],
        "languages": result["languages"],
        "systems": result["systems"],
        "output": str(args.output),
        "raw_transcripts_in_summary": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
