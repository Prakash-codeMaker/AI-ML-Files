#!/usr/bin/env python3
"""Leakage-guarded language/residual-aware TRAIN sampling for PRISM-R1.

This is a new experimental proposal, not the original PRISM 0.2.6 sampler.
Language mass follows sqrt(hours); DEV-derived grapheme error rates provide a
bounded example boost; speaker and phrase caps reduce domination. Only TRAIN
manifest rows and a DEV-only residual profile are accepted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import regex

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
SCHEMA_VERSION = "1.1"


def normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).split())


def _capped_group_masses(weights: list[float], groups: list[str], cap_ratio: float) -> list[float]:
    """Scale group totals to a capped simplex while preserving within-group ratios."""
    if not math.isfinite(cap_ratio) or cap_ratio < 1.0:
        raise ValueError("cap_ratio must be finite and >= 1")
    total = sum(weights)
    if total <= 0:
        raise ValueError("group weights must have positive total")
    group_indices: dict[str, list[int]] = defaultdict(list)
    for index, group in enumerate(groups):
        group_indices[group].append(index)
    count = len(group_indices)
    if count <= 1 or cap_ratio >= count:
        return list(weights)
    original_masses = {key: sum(weights[i] for i in indices) for key, indices in group_indices.items()}
    cap = cap_ratio * total / count
    fixed: dict[str, float] = {}
    remaining = set(group_indices)
    while remaining:
        residual_total = total - sum(fixed.values())
        original_remaining = sum(original_masses[key] for key in remaining)
        if original_remaining <= 0:
            share = residual_total / len(remaining)
            proposed = {key: share for key in remaining}
        else:
            proposed = {
                key: residual_total * original_masses[key] / original_remaining
                for key in remaining
            }
        over = [key for key, value in proposed.items() if value > cap + 1e-12]
        if not over:
            fixed.update(proposed)
            break
        for key in over:
            fixed[key] = cap
            remaining.remove(key)
    output = [0.0] * len(weights)
    for key, indices in group_indices.items():
        old_mass, new_mass = original_masses[key], fixed[key]
        if old_mass <= 0:
            share = new_mass / len(indices)
            for index in indices:
                output[index] = share
        else:
            scale = new_mass / old_mass
            for index in indices:
                output[index] = weights[index] * scale
    return output


def _group_cap_diagnostic(weights: list[float], groups: list[str], cap_ratio: float) -> dict[str, Any]:
    """Report whether a partition's final group masses obey its requested cap."""
    masses: dict[str, float] = defaultdict(float)
    for weight, group in zip(weights, groups):
        masses[group] += weight
    if not masses:
        return {"group_count": 0, "satisfied": True, "max_group_mass": 0.0}
    total = sum(weights)
    cap = cap_ratio * total / len(masses)
    maximum = max(masses.values())
    return {
        "group_count": len(masses),
        "cap_ratio": cap_ratio,
        "cap_mass": cap,
        "max_group_mass": maximum,
        "max_group_to_cap_ratio": maximum / cap if cap > 0 else None,
        "satisfied": maximum <= cap + 1e-10,
    }


def _apply_overlapping_caps(
    weights: list[float],
    speakers: list[str],
    phrases: list[str],
    speaker_cap_ratio: float,
    phrase_cap_ratio: float,
    *,
    max_iterations: int = 500,
) -> tuple[list[float], int, bool]:
    """Alternate speaker/phrase capping until both overlapping partitions pass.

    Each projection preserves total mass. Intersections are not guaranteed to
    be feasible for every speaker/phrase incidence graph, so failure to reach
    both caps is reported rather than hidden.
    """
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")
    current = list(weights)
    for iteration in range(1, max_iterations + 1):
        previous = current
        current = _capped_group_masses(current, speakers, speaker_cap_ratio)
        current = _capped_group_masses(current, phrases, phrase_cap_ratio)
        speaker_ok = _group_cap_diagnostic(current, speakers, speaker_cap_ratio)["satisfied"]
        phrase_ok = _group_cap_diagnostic(current, phrases, phrase_cap_ratio)["satisfied"]
        if speaker_ok and phrase_ok:
            return current, iteration, True
        if max(abs(a - b) for a, b in zip(previous, current)) <= 1e-13:
            break
    return current, iteration, False


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return rows


def _validate_residual_profile(profile: dict[str, Any]) -> None:
    if profile.get("source_split") != "dev":
        raise ValueError("residual profile must have source_split='dev'")
    if profile.get("test_accessed") is not False:
        raise ValueError("residual profile must explicitly set test_accessed=false")
    if not isinstance(profile.get("by_language"), dict) or not profile["by_language"]:
        raise ValueError("residual profile is missing by_language statistics")
    if not str(profile.get("dataset_id", "")).strip():
        raise ValueError("residual profile must pin dataset_id")
    if not SHA40_RE.fullmatch(str(profile.get("dataset_revision", ""))):
        raise ValueError("residual profile must pin an immutable dataset_revision SHA")
    if profile.get("speaker_scope") not in {"global", "language"}:
        raise ValueError("residual profile must declare verified speaker_scope")
    speaker_values = profile.get("speaker_hmac_sha256_values")
    if not isinstance(speaker_values, list) or not speaker_values:
        raise ValueError("residual profile must include pseudonymized DEV speaker HMACs")
    if any(not isinstance(value, str) or not SHA256_RE.fullmatch(value) for value in speaker_values):
        raise ValueError("residual profile contains an invalid DEV speaker HMAC")
    if len(speaker_values) != len(set(speaker_values)):
        raise ValueError("residual profile contains duplicate DEV speaker HMAC values")
    if profile.get("speaker_count") != len(speaker_values):
        raise ValueError("residual profile speaker_count does not match its HMAC inventory")


def build_sampling_weights(
    train_rows: list[dict[str, Any]],
    residual_profile: dict[str, Any],
    *,
    residual_strength: float = 2.0,
    max_residual_boost: float = 2.0,
    speaker_cap_ratio: float = 2.0,
    phrase_cap_ratio: float = 5.0,
    max_cap_iterations: int = 500,
) -> dict[str, Any]:
    _validate_residual_profile(residual_profile)
    if not isinstance(max_cap_iterations, int) or max_cap_iterations < 1:
        raise ValueError("max_cap_iterations must be a positive integer")
    if not math.isfinite(residual_strength) or residual_strength < 0:
        raise ValueError("residual_strength must be finite and >= 0")
    if not math.isfinite(max_residual_boost) or max_residual_boost < 1.0:
        raise ValueError("max_residual_boost must be finite and >= 1")
    if not train_rows:
        raise ValueError("TRAIN manifest is empty")
    seen_ids: set[str] = set()
    prepared = []
    train_speakers: set[str] = set()
    dataset_id = str(residual_profile["dataset_id"])
    dataset_revision = str(residual_profile["dataset_revision"])
    dev_speakers = set(residual_profile["speaker_hmac_sha256_values"])
    seconds_by_language: dict[str, float] = defaultdict(float)
    rows_by_language: dict[str, int] = defaultdict(int)
    for index, row in enumerate(train_rows):
        if row.get("split") != "train":
            raise ValueError(f"row {index}: only split='train' is accepted; got {row.get('split')!r}")
        if row.get("test_accessed") is True:
            raise ValueError(f"row {index}: test_accessed=true is forbidden")
        record_id = str(row.get("record_id", "")).strip()
        language = str(row.get("language", "")).strip()
        speaker = str(row.get("speaker_hmac_sha256", "")).strip()
        row_dataset_id = str(row.get("dataset_id", "")).strip()
        row_dataset_revision = str(row.get("dataset_revision", "")).strip()
        reference = row.get("reference")
        try:
            duration = float(row.get("duration_seconds"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"row {index}: duration_seconds must be numeric") from exc
        if not record_id or record_id in seen_ids:
            raise ValueError(f"row {index}: record_id must be non-empty and unique")
        if not language:
            raise ValueError(f"row {index}: language is required")
        if row_dataset_id != dataset_id:
            raise ValueError(f"row {index}: TRAIN dataset_id does not match DEV residual profile")
        if row_dataset_revision != dataset_revision:
            raise ValueError(f"row {index}: TRAIN dataset_revision does not match DEV residual profile")
        if not SHA256_RE.fullmatch(speaker):
            raise ValueError(f"row {index}: speaker_hmac_sha256 must be a lowercase SHA-256 hex digest")
        if not isinstance(reference, str) or not normalize_text(reference):
            raise ValueError(f"row {index}: non-empty reference is required")
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"row {index}: duration_seconds must be finite and positive")
        if speaker in dev_speakers:
            raise ValueError(f"row {index}: speaker overlap between TRAIN and DEV is forbidden")
        seen_ids.add(record_id)
        train_speakers.add(speaker)
        seconds_by_language[language] += duration
        rows_by_language[language] += 1
        prepared.append({
            "record_id": record_id,
            "language": language,
            "speaker": speaker,
            "reference": normalize_text(reference),
            "duration_seconds": duration,
        })

    hours = {language: seconds / 3600.0 for language, seconds in seconds_by_language.items()}
    sqrt_mass = {language: math.sqrt(value) for language, value in hours.items()}
    mass_total = sum(sqrt_mass.values())
    language_mass = {language: value / mass_total for language, value in sqrt_mass.items()}
    raw_weights = []
    residual_risks = []
    cap_iterations_by_language: dict[str, int] = {}
    residual_by_language = residual_profile["by_language"]
    for row in prepared:
        lang_profile = residual_by_language.get(row["language"], {})
        residual_map = lang_profile.get("residual_by_grapheme", {})
        clusters = regex.findall(r"\X", row["reference"])
        risks = [float(residual_map.get(cluster, {}).get("risk", 0.0)) for cluster in clusters]
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in risks):
            raise ValueError(f"invalid residual risk for language {row['language']!r}")
        residual_risk = sum(risks) / len(risks) if risks else 0.0
        boost = min(max_residual_boost, 1.0 + residual_strength * residual_risk)
        raw_weights.append(language_mass[row["language"]] / rows_by_language[row["language"]] * boost)
        residual_risks.append(residual_risk)

    weights = list(raw_weights)
    for language in sorted(language_mass):
        indices = [i for i, row in enumerate(prepared) if row["language"] == language]
        local = [weights[i] for i in indices]
        local_speakers = [prepared[i]["speaker"] for i in indices]
        local_phrases = [hashlib.sha256(prepared[i]["reference"].encode("utf-8")).hexdigest() for i in indices]
        local, iterations, _ = _apply_overlapping_caps(
            local, local_speakers, local_phrases, speaker_cap_ratio, phrase_cap_ratio,
            max_iterations=max_cap_iterations,
        )
        cap_iterations_by_language[language] = iterations
        local_total = sum(local)
        if local_total <= 0:
            raise RuntimeError(f"all sampling weights vanished for {language!r}")
        local = [value * language_mass[language] / local_total for value in local]
        for index, value in zip(indices, local):
            weights[index] = value

    total_weight = sum(weights)
    if total_weight <= 0 or not math.isfinite(total_weight):
        raise RuntimeError("sampling weights are not finite and positive")
    weights = [value / total_weight for value in weights]
    ess = 1.0 / sum(value * value for value in weights)

    speaker_diagnostics, phrase_diagnostics = {}, {}
    for language in sorted(language_mass):
        indices = [i for i, row in enumerate(prepared) if row["language"] == language]
        local_weights = [weights[i] for i in indices]
        local_speakers = [prepared[i]["speaker"] for i in indices]
        local_phrases = [hashlib.sha256(prepared[i]["reference"].encode("utf-8")).hexdigest() for i in indices]
        speaker_diagnostics[language] = _group_cap_diagnostic(local_weights, local_speakers, speaker_cap_ratio)
        phrase_diagnostics[language] = _group_cap_diagnostic(local_weights, local_phrases, phrase_cap_ratio)
    all_caps_satisfied = all(x["satisfied"] for x in [*speaker_diagnostics.values(), *phrase_diagnostics.values()])

    lang_output = {}
    for language in sorted(language_mass):
        indices = [i for i, row in enumerate(prepared) if row["language"] == language]
        local_mass = sum(weights[i] for i in indices)
        local_ess = local_mass * local_mass / sum(weights[i] * weights[i] for i in indices)
        lang_output[language] = {
            "train_hours": hours[language],
            "rows": len(indices),
            "sqrt_hour_target_mass": language_mass[language],
            "realized_mass_after_caps": local_mass,
            "effective_sample_size": local_ess,
        }
    weighted_rows = [
        {"record_id": row["record_id"], "language": row["language"],
         "sampling_weight": weights[index], "dev_residual_risk": residual_risks[index]}
        for index, row in enumerate(prepared)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "method": "PRISM-R1 candidate: sqrt-hour language mass + DEV grapheme residual boost + speaker/phrase caps",
        "train_rows": len(prepared),
        "source_train_only": True,
        "residual_source_split": "dev",
        "dataset_id": dataset_id,
        "dataset_revision": dataset_revision,
        "speaker_scope": residual_profile["speaker_scope"],
        "train_speaker_count": len(train_speakers),
        "dev_speaker_count": len(dev_speakers),
        "train_dev_speaker_overlap": 0,
        "test_accessed": False,
        "normalization": "Unicode NFC; whitespace collapsed; punctuation retained",
        "parameters": {
            "residual_strength": residual_strength,
            "max_residual_boost": max_residual_boost,
            "speaker_cap_ratio": speaker_cap_ratio,
            "phrase_cap_ratio": phrase_cap_ratio,
            "max_cap_iterations": max_cap_iterations,
        },
        "weight_sum": sum(weights),
        "effective_sample_size": ess,
        "all_concentration_caps_satisfied": all_caps_satisfied,
        "cap_iterations_by_language": cap_iterations_by_language,
        "speaker_cap_diagnostics_by_language": speaker_diagnostics,
        "phrase_cap_diagnostics_by_language": phrase_diagnostics,
        "languages": lang_output,
        "weights": weighted_rows,
        "claim_boundary": "Sampling-policy proposal only; no training, quality gain or historical PRISM 0.2.6 claim.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--dev-residual-profile", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--residual-strength", type=float, default=2.0)
    parser.add_argument("--max-residual-boost", type=float, default=2.0)
    parser.add_argument("--speaker-cap-ratio", type=float, default=2.0)
    parser.add_argument("--phrase-cap-ratio", type=float, default=5.0)
    parser.add_argument("--max-cap-iterations", type=int, default=500)
    args = parser.parse_args()
    result = build_sampling_weights(
        _read_jsonl(Path(args.train_manifest)),
        json.loads(Path(args.dev_residual_profile).read_text(encoding="utf-8")),
        residual_strength=args.residual_strength,
        max_residual_boost=args.max_residual_boost,
        speaker_cap_ratio=args.speaker_cap_ratio,
        phrase_cap_ratio=args.phrase_cap_ratio,
        max_cap_iterations=args.max_cap_iterations,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "PASS",
        "output": str(output),
        "train_rows": result["train_rows"],
        "weight_sum": result["weight_sum"],
        "effective_sample_size": result["effective_sample_size"],
        "languages": sorted(result["languages"]),
        "test_accessed": result["test_accessed"],
        "all_concentration_caps_satisfied": result["all_concentration_caps_satisfied"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
