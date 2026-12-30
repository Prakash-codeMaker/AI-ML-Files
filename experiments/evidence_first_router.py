#!/usr/bin/env python3
"""CPU-first, speaker-safe adaptive ASR hypothesis router.

This is a research tool, not a recognizer. It learns from private human-gold
TRAIN references which pinned local/API candidate is most trustworthy for a
particular utterance, using only candidate metadata and hypothesis disagreement.
It never reads TEST and never emits references, hypotheses, clip IDs or speakers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

LANGUAGE_ALIASES = {
    "as": "assamese", "assamese": "assamese",
    "bn": "bengali", "bengali": "bengali",
    "hi": "hindi", "hindi": "hindi",
    "or": "odia", "odia": "odia", "oriya": "odia",
}
LANGUAGES = ("assamese", "bengali", "hindi", "odia")
SPEAKER_RE = re.compile(r"^[0-9a-f]{64}$")
REVISION_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64}|[A-Za-z0-9][A-Za-z0-9._:/@+-]{2,127})$")
BASE_FEATURES = (
    "confidence_z", "confidence_missing",
    "beam_score_per_token_z", "beam_score_per_token_missing",
    "beam_margin_mean_z", "beam_margin_mean_missing",
    "beam_rank_mean_z", "beam_rank_mean_missing", "peer_agreement",
    "target_script_fraction", "latin_fraction", "relative_token_length",
    "log_token_count", "train_prior_wer", "log_latency_seconds",
    "log_duration_seconds", "snr_scaled", "snr_missing",
)


class RouterError(ValueError):
    pass


def normalize_text(value: str) -> str:
    """NFC + casefold + punctuation-to-space; retain native and Latin letters."""
    text = unicodedata.normalize("NFC", value).casefold()
    chars = []
    for char in text:
        category = unicodedata.category(char)
        if category[0] in {"L", "M", "N"}:
            chars.append(char)
        elif char.isspace() or category[0] in {"P", "S", "Z"}:
            chars.append(" ")
        else:
            chars.append(" ")
    return " ".join("".join(chars).split())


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


def wer_parts(reference: str, hypothesis: str) -> tuple[int, int]:
    ref_tokens = normalize_text(reference).split()
    hyp_tokens = normalize_text(hypothesis).split()
    if not ref_tokens:
        raise RouterError("gold reference becomes empty after normalization")
    return edit_distance(ref_tokens, hyp_tokens), len(ref_tokens)


def script_block(language: str) -> tuple[int, int]:
    if language in {"assamese", "bengali"}:
        return 0x0980, 0x09FF
    if language == "hindi":
        return 0x0900, 0x097F
    return 0x0B00, 0x0B7F


def script_fractions(text: str, language: str) -> tuple[float, float]:
    letters = [c for c in unicodedata.normalize("NFC", text) if unicodedata.category(c).startswith("L")]
    if not letters:
        return 0.0, 0.0
    lo, hi = script_block(language)
    target = sum(lo <= ord(c) <= hi for c in letters)
    latin = sum(0x0041 <= ord(c) <= 0x007A or 0x0041 <= ord(c) <= 0x005A for c in letters)
    return target / len(letters), latin / len(letters)


def similarity(left: str, right: str) -> float:
    a, b = normalize_text(left), normalize_text(right)
    if not a and not b:
        return 1.0
    denominator = max(len(a), len(b), 1)
    return max(0.0, 1.0 - edit_distance(list(a), list(b)) / denominator)


def _finite_number(value: Any, field: str, line: int, minimum: float | None = None,
                   maximum: float | None = None) -> float:
    if isinstance(value, bool):
        raise RouterError(f"line {line}: {field} must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise RouterError(f"line {line}: {field} must be numeric") from exc
    if not math.isfinite(result):
        raise RouterError(f"line {line}: {field} must be finite")
    if minimum is not None and result < minimum:
        raise RouterError(f"line {line}: {field} is below its permitted range")
    if maximum is not None and result > maximum:
        raise RouterError(f"line {line}: {field} is above its permitted range")
    return result


def normalize_row(row: dict[str, Any], line: int) -> dict[str, Any]:
    required = ("clip_id", "language", "split", "speaker_hmac",
                "reference_gold", "reference_source", "hypotheses")
    missing = [key for key in required if key not in row or row[key] is None]
    if missing:
        raise RouterError(f"line {line}: missing required field(s): {', '.join(missing)}")

    language_raw = str(row["language"]).strip().lower()
    language = LANGUAGE_ALIASES.get(language_raw)
    if language not in LANGUAGES:
        raise RouterError(f"line {line}: unsupported language {language_raw!r}")

    split = str(row["split"]).strip().lower()
    if split == "test":
        raise RouterError(f"line {line}: TEST rows are forbidden")
    if split not in {"train", "dev"}:
        raise RouterError(f"line {line}: split must be train or dev")

    speaker = str(row["speaker_hmac"]).strip().lower()
    if not SPEAKER_RE.fullmatch(speaker):
        raise RouterError(f"line {line}: speaker_hmac must be a 64-character HMAC-SHA256")
    clip_id = str(row["clip_id"]).strip()
    if not clip_id:
        raise RouterError(f"line {line}: clip_id must be non-empty")
    if str(row["reference_source"]).strip().lower() != "gold":
        raise RouterError(f"line {line}: reference_source must be human gold")

    reference = row["reference_gold"]
    if not isinstance(reference, str) or not normalize_text(reference):
        raise RouterError(f"line {line}: reference_gold must be non-empty human text")

    hypotheses_raw = row["hypotheses"]
    if isinstance(hypotheses_raw, dict):
        hypotheses_raw = [
            {"system_id": system_id, **(value if isinstance(value, dict) else {"text": value})}
            for system_id, value in hypotheses_raw.items()
        ]
    if not isinstance(hypotheses_raw, list) or len(hypotheses_raw) < 2:
        raise RouterError(f"line {line}: at least two candidate hypotheses are required")

    hypotheses = {}
    for item in hypotheses_raw:
        if not isinstance(item, dict):
            raise RouterError(f"line {line}: each hypothesis must be an object")
        system_id = str(item.get("system_id", "")).strip()
        revision = str(item.get("model_revision", "")).strip()
        text = item.get("text")
        if not system_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{1,79}", system_id):
            raise RouterError(f"line {line}: invalid system_id")
        if not REVISION_RE.fullmatch(revision) or revision.lower() in {"main", "master", "latest", "stable", "default"}:
            raise RouterError(f"line {line}: {system_id} requires a pinned model_revision")
        if not isinstance(text, str) or not normalize_text(text):
            raise RouterError(f"line {line}: {system_id} hypothesis text must be non-empty")
        if system_id in hypotheses:
            raise RouterError(f"line {line}: duplicate system_id {system_id}")
        confidence = item.get("confidence")
        if confidence is not None:
            confidence = _finite_number(confidence, f"{system_id}.confidence", line, 0.0, 1.0)
        latency = item.get("latency_ms")
        if latency is not None:
            latency = _finite_number(latency, f"{system_id}.latency_ms", line, 0.0, 3600000.0)
        beam_score = item.get("beam_score_per_token")
        if beam_score is not None:
            beam_score = _finite_number(beam_score, f"{system_id}.beam_score_per_token", line, -100.0, 0.01)
        beam_margin = item.get("beam_margin_mean")
        if beam_margin is not None:
            beam_margin = _finite_number(beam_margin, f"{system_id}.beam_margin_mean", line, 0.0, 1000.0)
        beam_rank = item.get("beam_rank_mean")
        if beam_rank is not None:
            beam_rank = _finite_number(beam_rank, f"{system_id}.beam_rank_mean", line, 1.0, 10000.0)
        hypotheses[system_id] = {
            "model_revision": revision,
            "text": text,
            "confidence": confidence,
            "beam_score_per_token": beam_score,
            "beam_margin_mean": beam_margin,
            "beam_rank_mean": beam_rank,
            "latency_ms": latency,
        }

    duration = row.get("duration_seconds")
    duration = None if duration is None else _finite_number(duration, "duration_seconds", line, 0.05, 3600.0)
    snr = row.get("snr_db")
    snr = None if snr is None else _finite_number(snr, "snr_db", line, -20.0, 80.0)
    domain = str(row.get("domain", "unknown")).strip().lower() or "unknown"
    allowed_domains = {"read", "extempore", "conversation", "code_mixed", "telephony", "noisy", "broadcast_news", "unknown"}
    if domain not in allowed_domains:
        raise RouterError(f"line {line}: unsupported domain; use the controlled domain vocabulary")
    return {
        "clip_id": clip_id,
        "language": language,
        "split": split,
        "speaker_hmac": speaker,
        "reference_gold": unicodedata.normalize("NFC", reference),
        "domain": domain,
        "duration_seconds": duration,
        "snr_db": snr,
        "hypotheses": hypotheses,
    }


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows, clip_ids = [], set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RouterError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise RouterError(f"line {line_number}: each JSONL record must be an object")
            row = normalize_row(value, line_number)
            if row["clip_id"] in clip_ids:
                raise RouterError(f"line {line_number}: duplicate clip_id")
            clip_ids.add(row["clip_id"])
            rows.append(row)
    if not rows:
        raise RouterError("input contains no rows")

    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    if not train or not dev:
        raise RouterError("both TRAIN and speaker-disjoint DEV rows are required")

    overlaps = defaultdict(set)
    train_speakers = defaultdict(set)
    dev_speakers = defaultdict(set)
    for row in train:
        overlaps[row["language"]].add(row["speaker_hmac"])
        train_speakers[row["language"]].add(row["speaker_hmac"])
    for row in dev:
        dev_speakers[row["language"]].add(row["speaker_hmac"])
        if row["speaker_hmac"] in overlaps[row["language"]]:
            raise RouterError("speaker leakage between TRAIN and DEV")
    for language in LANGUAGES:
        if len(train_speakers[language]) < 2:
            raise RouterError(f"{language}: TRAIN requires at least two independent speakers")
    for language in LANGUAGES:
        if len({r["speaker_hmac"] for r in dev if r["language"] == language}) < 2:
            raise RouterError(f"{language}: DEV requires at least two independent speakers")

    # A system version must not drift within the evaluation manifest.
    revision_map = {}
    system_sets = {"train": defaultdict(set), "dev": defaultdict(set)}
    for row in rows:
        for system_id, hypothesis in row["hypotheses"].items():
            key = (row["language"], system_id)
            revision = hypothesis["model_revision"]
            if key in revision_map and revision_map[key] != revision:
                raise RouterError(f"model revision drift for {row['language']}/{system_id}")
            revision_map[key] = revision
            system_sets[row["split"]][row["language"]].add(system_id)

    for language in LANGUAGES:
        if not any(r["language"] == language and r["split"] == "train" for r in rows):
            raise RouterError(f"missing TRAIN coverage for {language}")
        if not any(r["language"] == language and r["split"] == "dev" for r in rows):
            raise RouterError(f"missing DEV coverage for {language}")
        if system_sets["train"][language] != system_sets["dev"][language]:
            raise RouterError(f"{language}: candidate systems differ between TRAIN and DEV")
        if len(system_sets["train"][language]) < 2:
            raise RouterError(f"{language}: at least two candidate systems required")
        expected = system_sets["train"][language]
        for row in rows:
            if row["language"] == language and set(row["hypotheses"]) != expected:
                raise RouterError(f"{language}: inconsistent candidate set within split")
    return rows


def _evidence_stats(train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = ("confidence", "beam_score_per_token", "beam_margin_mean", "beam_rank_mean")
    grouped = defaultdict(list)
    for row in train_rows:
        for system_id, hyp in row["hypotheses"].items():
            for field in fields:
                if hyp[field] is not None:
                    grouped[(row["language"], system_id, field)].append(hyp[field])
    result = {}
    for (language, system_id, field), values in grouped.items():
        mean = statistics.fmean(values)
        variance = statistics.fmean((x - mean) ** 2 for x in values)
        result[f"{language}|{system_id}|{field}"] = {
            "mean": mean,
            "std": max(math.sqrt(variance), 1e-6),
        }
    return result


def _train_reliability_counts(train_rows: list[dict[str, Any]]) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    totals = defaultdict(lambda: [0, 0])
    by_speaker = defaultdict(lambda: [0, 0])
    for row in train_rows:
        for system_id, hyp in row["hypotheses"].items():
            errors, words = wer_parts(row["reference_gold"], hyp["text"])
            key = f"{row['language']}|{system_id}"
            totals[key][0] += errors
            totals[key][1] += words
            by_speaker[f"{row['language']}|{row['speaker_hmac']}|{system_id}"][0] += errors
            by_speaker[f"{row['language']}|{row['speaker_hmac']}|{system_id}"][1] += words
    return dict(totals), dict(by_speaker)


def _train_reliability(train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    totals, _ = _train_reliability_counts(train_rows)
    return {key: errors / max(words, 1) for key, (errors, words) in totals.items()}


def _raw_features(row: dict[str, Any], system_id: str, stats: dict[str, Any],
                  systems_by_language: dict[str, list[str]],
                  all_systems: list[str], domains: list[str]) -> list[float]:
    hypotheses = row["hypotheses"]
    ordered = sorted(hypotheses)
    current = hypotheses[system_id]
    peers = [hypotheses[name]["text"] for name in ordered if name != system_id]
    agreement = statistics.fmean(similarity(current["text"], peer) for peer in peers)
    script_fraction, latin_fraction = script_fractions(current["text"], row["language"])
    token_count = len(normalize_text(current["text"]).split())
    peer_counts = [len(normalize_text(hypotheses[name]["text"]).split()) for name in ordered if name != system_id]
    median_peer = statistics.median(peer_counts) if peer_counts else 1.0
    relative_length = token_count / max(median_peer, 1.0)

    evidence_values = []
    for field in ("confidence", "beam_score_per_token", "beam_margin_mean", "beam_rank_mean"):
        value = current[field]
        evidence_stats = stats["evidence"].get(f"{row['language']}|{system_id}|{field}")
        if value is None or evidence_stats is None:
            evidence_values.extend((0.0, 1.0))
        else:
            z_score = max(-5.0, min(5.0, (value - evidence_stats["mean"]) / evidence_stats["std"]))
            evidence_values.extend((z_score, 0.0))

    prior_wer = stats["reliability"].get(f"{row['language']}|{system_id}", 1.0)
    latency = current["latency_ms"]
    latency_feature = math.log1p(latency / 1000.0) if latency is not None else 0.0
    duration = row["duration_seconds"]
    duration_feature = math.log1p(duration) if duration is not None else 0.0
    snr = row["snr_db"]
    snr_feature = snr / 40.0 if snr is not None else 0.0
    snr_missing = 1.0 if snr is None else 0.0

    vector = [
        *evidence_values, agreement, script_fraction, latin_fraction,
        relative_length, math.log1p(token_count), min(prior_wer, 2.0),
        latency_feature, duration_feature, snr_feature, snr_missing,
    ]
    vector.extend(1.0 if system_id == name else 0.0 for name in all_systems)
    vector.extend(1.0 if row["language"] == name else 0.0 for name in LANGUAGES)
    vector.extend(1.0 if row["domain"] == name else 0.0 for name in domains)
    return vector


def _standardizer(groups: list[list[list[float]]]) -> tuple[list[float], list[float]]:
    flat = [vector for group in groups for vector in group]
    dimensions = len(flat[0])
    means, scales = [], []
    for index in range(dimensions):
        values = [row[index] for row in flat]
        mean = statistics.fmean(values)
        variance = statistics.fmean((x - mean) ** 2 for x in values)
        means.append(mean)
        scales.append(max(math.sqrt(variance), 1e-6))
    return means, scales


def _standardize(vector: list[float], means: list[float], scales: list[float]) -> list[float]:
    return [(value - means[i]) / scales[i] for i, value in enumerate(vector)]


def _softmax(scores: list[float]) -> list[float]:
    maximum = max(scores)
    values = [math.exp(max(-40.0, min(40.0, score - maximum))) for score in scores]
    total = sum(values)
    return [value / total for value in values]


def _fit_group_softmax(groups: list[tuple[list[list[float]], list[float]]],
                       dimensions: int, epochs: int = 350,
                       learning_rate: float = 0.12, l2: float = 0.015) -> tuple[float, list[float]]:
    bias = 0.0
    weights = [0.0] * dimensions
    if len(groups) < 8:
        raise RouterError("at least eight TRAIN utterances are required to fit the CPU router")
    for epoch in range(epochs):
        grad_bias = 0.0
        gradients = [0.0] * dimensions
        for vectors, target in groups:
            probabilities = _softmax([bias + sum(w * x for w, x in zip(weights, vector)) for vector in vectors])
            for probability, desired, vector in zip(probabilities, target, vectors):
                delta = probability - desired
                grad_bias += delta
                for i, value in enumerate(vector):
                    gradients[i] += delta * value
        scale = 1.0 / len(groups)
        step = learning_rate / math.sqrt(1.0 + epoch / 120.0)
        bias -= step * grad_bias * scale
        for i in range(dimensions):
            gradient = gradients[i] * scale + l2 * weights[i]
            weights[i] -= step * gradient
    return bias, weights


def _predict_scores(vectors: list[list[float]], bias: float, weights: list[float]) -> list[float]:
    return [bias + sum(w * x for w, x in zip(weights, vector)) for vector in vectors]


def _best_systems_by_language(train_rows: list[dict[str, Any]]) -> dict[str, str]:
    totals = defaultdict(lambda: [0, 0])
    for row in train_rows:
        for system_id, hyp in row["hypotheses"].items():
            errors, words = wer_parts(row["reference_gold"], hyp["text"])
            pair = totals[(row["language"], system_id)]
            pair[0] += errors
            pair[1] += words
    result = {}
    for language in LANGUAGES:
        candidates = [
            (errors / max(words, 1), system_id)
            for (lang, system_id), (errors, words) in totals.items() if lang == language
        ]
        result[language] = min(candidates)[1]
    return result


def _system_revisions(rows: list[dict[str, Any]]) -> dict[str, dict[str, str]]:
    revisions = {}
    for row in rows:
        language = row["language"]
        revisions.setdefault(language, {})
        for system_id, hyp in row["hypotheses"].items():
            revisions[language][system_id] = hyp["model_revision"]
    return revisions


def _predict_row(policy: dict[str, Any], row: dict[str, Any]) -> tuple[str, list[float]]:
    language = row["language"]
    systems = policy["systems_by_language"].get(language)
    if not systems or set(row["hypotheses"]) != set(systems):
        raise RouterError(f"{language}: inference candidate set does not match the pinned policy")
    expected_revisions = policy["model_revisions"][language]
    for system_id, hyp in row["hypotheses"].items():
        if hyp["model_revision"] != expected_revisions[system_id]:
            raise RouterError(f"model revision mismatch for {language}/{system_id}")
    raw = [
        _raw_features(row, system_id, policy["feature_stats"], policy["systems_by_language"], policy["all_systems"], policy["domains"])
        for system_id in systems
    ]
    vectors = [_standardize(x, policy["feature_means"], policy["feature_scales"]) for x in raw]
    scores = _predict_scores(vectors, policy["bias"], policy["weights"])
    selected = systems[max(range(len(systems)), key=lambda index: scores[index])]
    return selected, scores


def predict_system(policy: dict[str, Any], candidate_row: dict[str, Any]) -> str:
    """Predict a system for one inference row; no reference or speaker ID is needed."""
    row = normalize_row({
        **candidate_row,
        "clip_id": candidate_row.get("clip_id", "inference-only"),
        "split": "dev",
        "speaker_hmac": candidate_row.get("speaker_hmac") or ("0" * 64),
        "reference_gold": candidate_row.get("reference_gold") or "inference placeholder",
        "reference_source": "gold",
    }, 1)
    # For inference, callers may omit reference_gold and speaker_hmac. These
    # placeholder values are used only to satisfy the common safe parser.
    selected, _ = _predict_row(policy, row)
    return selected


def _wer_for_selector(rows: list[dict[str, Any]], selector) -> dict[str, Any]:
    totals = defaultdict(lambda: [0, 0, 0, 0.0, 0])
    for row in rows:
        system_id = selector(row)
        errors, words = wer_parts(row["reference_gold"], row["hypotheses"][system_id]["text"])
        item = totals[row["language"]]
        item[0] += errors
        item[1] += words
        item[2] += 1
        latency = row["hypotheses"][system_id]["latency_ms"]
        if latency is not None:
            item[3] += latency
            item[4] += 1
    return {
        language: {
            "wer": totals[language][0] / max(totals[language][1], 1),
            "errors": totals[language][0],
            "reference_words": totals[language][1],
            "clips": totals[language][2],
            "mean_selected_latency_ms": (
                totals[language][3] / totals[language][4]
                if totals[language][4] else None
            ),
            "selected_latency_observations": totals[language][4],
        }
        for language in sorted(totals)
    }


def _macro(metrics: dict[str, Any]) -> float:
    return statistics.fmean(value["wer"] for value in metrics.values())


def _bootstrap_delta(rows: list[dict[str, Any]], static_choice: dict[str, str],
                     dynamic_choices: dict[str, str], reps: int, seed: int) -> dict[str, Any]:
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        language = row["language"]
        speaker = row["speaker_hmac"]
        static_errors, static_words = wer_parts(
            row["reference_gold"], row["hypotheses"][static_choice[language]]["text"]
        )
        dynamic_errors, dynamic_words = wer_parts(
            row["reference_gold"], row["hypotheses"][dynamic_choices[row["clip_id"]]]["text"]
        )
        grouped[language][speaker].append((static_errors, static_words, dynamic_errors, dynamic_words))
    rng = random.Random(seed)
    deltas = []
    for _ in range(reps):
        static_wers, dynamic_wers = [], []
        for language in LANGUAGES:
            speakers = list(grouped[language])
            sampled = [rng.choice(speakers) for _ in range(len(speakers))]
            se = sw = de = dw = 0
            for speaker in sampled:
                for a, b, c, d in grouped[language][speaker]:
                    se += a
                    sw += b
                    de += c
                    dw += d
            static_wers.append(se / max(sw, 1))
            dynamic_wers.append(de / max(dw, 1))
        deltas.append((statistics.fmean(static_wers) - statistics.fmean(dynamic_wers)) * 100.0)
    deltas.sort()
    lower = deltas[int(0.025 * (len(deltas) - 1))]
    upper = deltas[int(0.975 * (len(deltas) - 1))]
    return {
        "adaptive_router_improvement_over_train_selected_static_router_pp": statistics.fmean(deltas),
        "speaker_cluster_bootstrap_95ci_pp": [lower, upper],
        "bootstrap_replicates": reps,
        "seed": seed,
        "positive_means_adaptive_router_has_lower_WER": True,
    }


def train_and_evaluate(rows: list[dict[str, Any]], bootstrap_reps: int = 2000,
                       seed: int = 20261230) -> tuple[dict[str, Any], dict[str, Any]]:
    train_rows = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    systems_by_language = {
        language: sorted({system for row in train_rows if row["language"] == language for system in row["hypotheses"]})
        for language in LANGUAGES
    }
    all_systems = sorted({system for candidates in systems_by_language.values() for system in candidates})
    domains = sorted({row["domain"] for row in train_rows})
    reliability_totals, reliability_by_speaker = _train_reliability_counts(train_rows)
    feature_stats = {
        "evidence": _evidence_stats(train_rows),
        "reliability": {
            key: errors / max(words, 1)
            for key, (errors, words) in reliability_totals.items()
        },
    }

    raw_groups = []
    targets = []
    for row in train_rows:
        systems = systems_by_language[row["language"]]
        # Leave the current speaker out of the reliability prior. This avoids
        # self-influence from that speaker's own gold labels during router fitting.
        row_reliability = {}
        for system in systems:
            key = f"{row['language']}|{system}"
            speaker_key = f"{row['language']}|{row['speaker_hmac']}|{system}"
            total_errors, total_words = reliability_totals[key]
            speaker_errors, speaker_words = reliability_by_speaker.get(speaker_key, [0, 0])
            row_reliability[key] = (
                (total_errors - speaker_errors) / max(total_words - speaker_words, 1)
            )
        row_stats = {"evidence": feature_stats["evidence"], "reliability": row_reliability}
        vectors = [_raw_features(row, system, row_stats, systems_by_language, all_systems, domains) for system in systems]
        errors = [wer_parts(row["reference_gold"], row["hypotheses"][system]["text"])[0]
                  for system in systems]
        best = min(errors)
        winners = [1.0 if error == best else 0.0 for error in errors]
        total = sum(winners)
        target = [value / total for value in winners]
        raw_groups.append(vectors)
        targets.append(target)

    means, scales = _standardizer(raw_groups)
    train_groups = [
        ([_standardize(vector, means, scales) for vector in vectors], target)
        for vectors, target in zip(raw_groups, targets)
    ]
    dimensions = len(means)
    bias, weights = _fit_group_softmax(train_groups, dimensions)
    static_choice = _best_systems_by_language(train_rows)

    revisions = _system_revisions(rows)
    policy = {
        "policy_name": "SOVEREIGN-evidence-first-cpu-router",
        "policy_version": 1,
        "training_split": "human_gold_train_only",
        "evaluation_split": "speaker_disjoint_dev_only",
        "normalizer": "NFC_casefold_unicode_punctuation_space_v1",
        "systems_by_language": systems_by_language,
        "all_systems": all_systems,
        "model_revisions": revisions,
        "domains": domains,
        "feature_stats": feature_stats,
        "feature_names": list(BASE_FEATURES) + [
            *[f"system:{name}" for name in sorted({s for values in systems_by_language.values() for s in values})],
            *[f"language:{name}" for name in LANGUAGES],
            *[f"domain:{name}" for name in domains],
        ],
        "feature_means": means,
        "feature_scales": scales,
        "bias": bias,
        "weights": weights,
        "static_train_selected_system_by_language": static_choice,
        "training_clips": len(train_rows),
        "speaker_hmacs_not_exported": True,
        "references_and_hypotheses_not_exported": True,
    }

    dynamic_choices = {}
    for row in dev_rows:
        selected, _ = _predict_row(policy, row)
        dynamic_choices[row["clip_id"]] = selected
    static_metrics = _wer_for_selector(dev_rows, lambda row: static_choice[row["language"]])
    dynamic_metrics = _wer_for_selector(dev_rows, lambda row: dynamic_choices[row["clip_id"]])
    oracle_metrics = _wer_for_selector(
        dev_rows,
        lambda row: min(
            row["hypotheses"],
            key=lambda system: wer_parts(row["reference_gold"], row["hypotheses"][system]["text"])[0],
        ),
    )
    per_system = {}
    for language in LANGUAGES:
        per_system[language] = {}
        for system in systems_by_language[language]:
            per_system[language][system] = _wer_for_selector(
                [row for row in dev_rows if row["language"] == language],
                lambda row, selected=system: selected,
            )[language]

    selection_counts = {language: defaultdict(int) for language in LANGUAGES}
    for row in dev_rows:
        selection_counts[row["language"]][dynamic_choices[row["clip_id"]]] += 1

    delta = _bootstrap_delta(dev_rows, static_choice, dynamic_choices, bootstrap_reps, seed)
    static_macro = _macro(static_metrics)
    dynamic_macro = _macro(dynamic_metrics)
    oracle_macro = _macro(oracle_metrics)
    report = {
        "status": "completed",
        "protocol": "candidate generation is external; this tool learns only a CPU model-selection gate from TRAIN human-gold references",
        "normalizer": policy["normalizer"],
        "train_clips": len(train_rows),
        "dev_clips": len(dev_rows),
        "dev_speakers_by_language": {
            language: len({r["speaker_hmac"] for r in dev_rows if r["language"] == language})
            for language in LANGUAGES
        },
        "train_dev_speaker_overlap": 0,
        "test_rows_accessed": False,
        "pseudo_references_used": False,
        "macro_native_wer": {
            "train_selected_static_router": static_macro,
            "adaptive_cpu_router": dynamic_macro,
            "oracle_per_utterance_upper_bound_only": oracle_macro,
            "static_minus_adaptive_improvement_pp": (static_macro - dynamic_macro) * 100.0,
            "adaptive_minus_oracle_headroom_pp": (dynamic_macro - oracle_macro) * 100.0,
        },
        "micro_native_wer": {
            "train_selected_static_router": (
                sum(v["errors"] for v in static_metrics.values()) /
                max(sum(v["reference_words"] for v in static_metrics.values()), 1)
            ),
            "adaptive_cpu_router": (
                sum(v["errors"] for v in dynamic_metrics.values()) /
                max(sum(v["reference_words"] for v in dynamic_metrics.values()), 1)
            ),
        },
        "per_language": {
            language: {
                "static_selected_system": static_choice[language],
                "static_wer": static_metrics[language]["wer"],
                "adaptive_wer": dynamic_metrics[language]["wer"],
                "oracle_wer_upper_bound": oracle_metrics[language]["wer"],
                "adaptive_selection_counts": dict(selection_counts[language]),
                "per_system_wer": {system: per_system[language][system]["wer"] for system in systems_by_language[language]},
                "dev_reference_words": dynamic_metrics[language]["reference_words"],
                "dev_clips": dynamic_metrics[language]["clips"],
            }
            for language in LANGUAGES
        },
        "speaker_clustered_uncertainty": delta,
        "decision": (
            "research_only_not_promoted; require a positive speaker-cluster confidence interval, "
            "a fresh locked final set, and per-language non-regression before production use"
        ),
        "metric_caveat": (
            "This internal Unicode-normalized WER is for router development only. "
            "It is not comparable to external benchmarks unless their exact normalizer, "
            "reference policy and segment selection are reproduced."
        ),
        "private_content_exported": False,
    }
    return policy, report


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise RouterError("output destinations must not be symbolic links")
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Private TRAIN/DEV JSONL with gold references and local hypotheses")
    parser.add_argument("--policy-out", type=Path, required=True, help="Local CPU routing policy JSON")
    parser.add_argument("--summary-out", type=Path, required=True, help="Aggregate-only JSON report")
    parser.add_argument("--bootstrap-reps", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()
    paths = [args.input.expanduser().resolve(), args.policy_out.expanduser().resolve(), args.summary_out.expanduser().resolve()]
    if len(set(paths)) != 3:
        parser.error("input, policy and summary paths must be distinct")
    if not 200 <= args.bootstrap_reps <= 10000:
        parser.error("--bootstrap-reps must be in [200, 10000]")
    try:
        rows = load_rows(args.input)
        policy, report = train_and_evaluate(rows, args.bootstrap_reps, args.seed)
        write_json_atomic(args.policy_out, policy)
        write_json_atomic(args.summary_out, report)
    except (OSError, RouterError, ValueError) as exc:
        print(f"EVIDENCE ROUTER FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
