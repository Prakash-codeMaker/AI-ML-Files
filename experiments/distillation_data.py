#!/usr/bin/env python3
"""Build leakage-safe, confidence-aware sequence targets for SOVEREIGN students.

Teacher reliability is estimated on a separate, speaker-disjoint DEV partition.
TRAIN hypotheses are fused without access to their references. Uncertain
examples are emitted to a review queue rather than converted into pseudo-labels.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from teacher_complementarity import edit, graphemes, norm, progressive


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_no}: each JSONL row must be an object")
            rows.append(value)
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _split_name(value: Any) -> str:
    split = str(value or "").strip().lower()
    if split in {"train", "training"}:
        return "train"
    if split in {"dev", "valid", "validation", "development"}:
        return "dev"
    if split in {"test", "testing", "eval", "evaluation"}:
        return "test"
    raise ValueError(f"Unrecognized or missing split value: {value!r}")


def load_reliability(path: Path, min_dev_clips: int = 20, metric: str = "wer") -> dict[str, dict[str, float]]:
    """Load per-language, per-model error rates measured on speaker-disjoint DEV only."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if _split_name(payload.get("split")) != "dev":
        raise ValueError("Teacher reliability must come from a distinct DEV split, never TRAIN or TEST")
    if payload.get("test_accessed", False):
        raise ValueError("Refusing reliability file marked as having accessed TEST")
    if payload.get("speaker_disjoint") is not True:
        raise ValueError("Teacher reliability must be measured on a verified speaker-disjoint DEV partition")
    if not str(payload.get("dataset") or "").strip() or not str(payload.get("dataset_revision") or "").strip():
        raise ValueError("Reliability file must pin dataset and immutable dataset_revision")
    by_language = payload.get("by_language")
    if not isinstance(by_language, dict) or not by_language:
        raise ValueError("reliability JSON must contain a non-empty by_language mapping")
    result: dict[str, dict[str, float]] = {}
    key = "wer" if metric.lower() == "wer" else "cer"
    for language, model_values in by_language.items():
        if not isinstance(model_values, dict):
            continue
        result[language] = {}
        for model, details in model_values.items():
            if not isinstance(details, dict):
                continue
            count = int(details.get("n_clips", 0))
            error = float(details.get(key, math.nan))
            if count < min_dev_clips or not math.isfinite(error) or error < 0:
                continue
            result[language][model] = error
        if not result[language]:
            result.pop(language)
    if not result:
        raise ValueError(f"No language/model reliability estimate has at least {min_dev_clips} valid DEV clips")
    return result


def _teacher_weights(errors: dict[str, float], floor: float = 0.05) -> dict[str, float]:
    if len(errors) < 2:
        return {}
    raw = {model: 1.0 / (max(0.0, error) + floor) for model, error in errors.items()}
    total = sum(raw.values())
    return {model: weight / total for model, weight in raw.items()}


def _pairwise_similarity(hypotheses: list[str]) -> float:
    if len(hypotheses) < 2:
        return 0.0
    tokenized = [norm(text).split() for text in hypotheses]
    values = []
    for i in range(len(tokenized)):
        for j in range(i + 1, len(tokenized)):
            a, b = tokenized[i], tokenized[j]
            values.append(1.0 - edit(a, b) / max(1, len(a), len(b)))
    return statistics.mean(values) if values else 0.0


def weighted_rover_with_support(hypotheses: list[str], models: list[str], weights: dict[str, float]) -> tuple[str, float]:
    """Word-level weighted ROVER and mean normalized winning-token support."""
    token_sequences = [norm(text).split() for text in hypotheses]
    columns = progressive(token_sequences)
    total_weight = sum(weights[m] for m in models)
    output: list[str] = []
    supports: list[float] = []
    for column in columns:
        votes: dict[str, float] = defaultdict(float)
        gap = 0.0
        for index, token in enumerate(column):
            weight = weights[models[index]]
            if token is None:
                gap += weight
            else:
                votes[token] += weight
        if not votes:
            continue
        winner, winning_weight = max(votes.items(), key=lambda item: (item[1], item[0]))
        if winning_weight >= gap:
            output.append(winner)
            supports.append(winning_weight / max(total_weight, 1e-12))
    text = " ".join(output)
    return text, (statistics.mean(supports) if supports else 0.0)


def _safe_audio_path(audio_root: Path, relative: str) -> Path:
    root = audio_root.resolve()
    candidate = (root / relative).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"audio_path escapes configured audio root: {relative!r}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Training audio does not exist: {candidate}")
    return candidate


def _validate_manifest(rows: list[dict[str, Any]], audio_root: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    seen_hashes: set[str] = set()
    speaker_splits: dict[str, set[str]] = defaultdict(set)
    normalized: list[dict[str, Any]] = []
    split_counts: Counter[str] = Counter()
    for index, source in enumerate(rows, 1):
        required = ("audio_sha256", "language", "split", "speaker_hmac", "license",
                    "license_source", "dataset_id", "dataset_revision", "audio_path")
        missing = [key for key in required if not str(source.get(key) or "").strip()]
        if missing:
            raise ValueError(f"Manifest row {index}: missing required provenance fields {missing}")
        digest = str(source["audio_sha256"]).lower()
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Manifest row {index}: audio_sha256 must be a 64-character SHA-256 hex digest")
        if digest in seen_hashes:
            raise ValueError(f"Manifest row {index}: duplicate audio_sha256 {digest}")
        seen_hashes.add(digest)
        speaker_hmac = str(source["speaker_hmac"]).lower()
        if len(speaker_hmac) != 64 or any(c not in "0123456789abcdef" for c in speaker_hmac):
            raise ValueError(f"Manifest row {index}: speaker_hmac must be a 64-character HMAC-SHA256 hex pseudonym")
        split = _split_name(source["split"])
        speaker_splits[speaker_hmac].add(split)
        audio_path = _safe_audio_path(audio_root, str(source["audio_path"]))
        row = dict(source)
        row["split"] = split
        row["audio_path"] = str(audio_path)
        normalized.append(row)
        split_counts[split] += 1
    overlap = {speaker: sorted(splits) for speaker, splits in speaker_splits.items() if len(splits) > 1}
    if overlap:
        examples = list(overlap.items())[:5]
        raise ValueError(f"Speaker leakage across splits detected (HMAC IDs only): {examples}")
    return normalized, dict(split_counts)


def prepare_targets(
    manifest_rows: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    reliability: dict[str, dict[str, float]],
    audio_root: Path,
    min_support: float = 0.62,
    min_similarity: float = 0.35,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if not 0.5 <= min_support <= 1.0:
        raise ValueError("min_support must be between 0.5 and 1.0")
    if not 0.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity must be between 0 and 1")

    manifest, split_counts = _validate_manifest(manifest_rows, audio_root)
    predictions: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    for index, row in enumerate(prediction_rows, 1):
        required = ("audio_sha256", "language", "model", "hypothesis")
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f"Prediction row {index}: missing required fields {missing}")
        key = (str(row["language"]), str(row["audio_sha256"]).lower())
        model = str(row["model"])
        if model in predictions[key]:
            raise ValueError(f"Prediction row {index}: duplicate prediction for {key}/{model}")
        predictions[key][model] = str(row.get("hypothesis") or "")
        # Any 'reference' field in benchmark predictions is intentionally ignored.

    train_rows = [row for row in manifest if row["split"] == "train"]
    targets: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    for row in train_rows:
        ground_truth = str(row.get("transcript") or "").strip()
        common = {key: row[key] for key in (
            "audio_sha256", "language", "audio_path", "speaker_hmac", "license",
            "license_source", "dataset_id", "dataset_revision"
        )}
        common["split"] = "train"
        if ground_truth:
            targets.append(common | {"target_text": ground_truth, "target_source": "ground_truth",
                                     "target_confidence": 1.0, "teacher_models": []})
            reasons["ground_truth"] += 1
            continue

        available_errors = reliability.get(str(row["language"]), {})
        available_predictions = predictions.get((str(row["language"]), str(row["audio_sha256"]).lower()), {})
        models = sorted(m for m in available_predictions if m in available_errors and norm(available_predictions[m]))
        weights = _teacher_weights({m: available_errors[m] for m in models})
        if len(models) < 2 or not weights:
            reason = "fewer_than_two_calibrated_teachers"
            review.append(common | {"review_reason": reason, "teacher_models_available": models})
            reasons[reason] += 1
            continue

        ordered = sorted(models, key=lambda m: (-weights[m], m))
        hypotheses = [available_predictions[m] for m in ordered]
        target, support = weighted_rover_with_support(hypotheses, ordered, weights)
        similarity = _pairwise_similarity(hypotheses)
        confidence = 0.5 * support + 0.5 * similarity
        if not target:
            reason = "empty_consensus"
        elif support < min_support:
            reason = "low_weighted_token_support"
        elif similarity < min_similarity:
            reason = "low_pairwise_agreement"
        else:
            targets.append(common | {"target_text": target, "target_source": "teacher_consensus",
                "target_confidence": round(confidence, 6), "mean_weighted_token_support": round(support, 6),
                "mean_pairwise_word_similarity": round(similarity, 6), "teacher_models": ordered,
                "teacher_weights": {m: round(weights[m], 8) for m in ordered}})
            reasons["teacher_consensus"] += 1
            continue
        review.append(common | {"review_reason": reason, "teacher_models_available": ordered,
                                "mean_weighted_token_support": round(support, 6),
                                "mean_pairwise_word_similarity": round(similarity, 6)})
        reasons[reason] += 1

    stats = {"manifest_rows": len(manifest), "split_counts": split_counts,
             "train_rows": len(train_rows), "accepted_targets": len(targets),
             "review_queue_rows": len(review), "target_sources_or_abstention_reasons": dict(reasons),
             "min_weighted_support": min_support, "min_pairwise_similarity": min_similarity,
             "pseudo_labels_use_reference_text": False,
             "teacher_reliability_source": "separate speaker-disjoint DEV-only per-language error rates with immutable dataset revision",
             "test_rows_used_for_target_generation": False,
             "speaker_split_audit": "all speakers have exactly one split across supplied manifest"}
    return targets, review, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Create ground-truth and abstaining multi-teacher CTC-student targets.")
    parser.add_argument("--manifest", type=Path, required=True, help="Canonical JSONL manifest with train/dev/test labels and HMAC speaker IDs.")
    parser.add_argument("--predictions", type=Path, required=True, help="Teacher prediction JSONL keyed by language + audio SHA-256.")
    parser.add_argument("--reliability", type=Path, required=True, help="JSON with per-language teacher WER/CER from speaker-disjoint DEV.")
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--min-dev-clips", type=int, default=20)
    parser.add_argument("--metric", choices=("wer", "cer"), default="wer")
    parser.add_argument("--min-support", type=float, default=0.62)
    parser.add_argument("--min-similarity", type=float, default=0.35)
    args = parser.parse_args()

    reliability = load_reliability(args.reliability, args.min_dev_clips, args.metric)
    targets, review, stats = prepare_targets(read_jsonl(args.manifest), read_jsonl(args.predictions),
                                              reliability, args.audio_root, args.min_support, args.min_similarity)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "student_train_targets.jsonl", targets)
    write_jsonl(args.out_dir / "teacher_disagreement_review.jsonl", review)
    (args.out_dir / "target_build_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
