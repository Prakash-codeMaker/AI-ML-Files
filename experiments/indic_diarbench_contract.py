"""Contract helpers for the locked, test-only Indic DiarBench evaluation.

No audio, references, hypotheses, or speaker IDs are written by this module.
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from typing import Any, Iterable, Mapping, Sequence

DATASET_ID = "sarvamai/indic-diarbench"
DATASET_REVISION = "2edac741ebf5aa3b669dfef9a584ddb344d210e4"
DATASET_SPLIT = "test"
DATASET_LICENSE = "cc-by-4.0"

LANGUAGE_CODES: dict[str, str] = {
    "assamese": "as",
    "bengali": "bn",
    "bodo": "brx",
    "dogri": "doi",
    "gujarati": "gu",
    "hindi": "hi",
    "kannada": "kn",
    "kashmiri": "ks",
    "konkani": "kok",
    "maithili": "mai",
    "malayalam": "ml",
    "manipuri": "mni",
    "marathi": "mr",
    "nepali": "ne",
    "odia": "or",
    "punjabi": "pa",
    "sanskrit": "sa",
    "santali": "sat",
    "sindhi": "sd",
    "tamil": "ta",
    "telugu": "te",
    "urdu": "ur",
}
CODE_TO_LANGUAGE = {code: name for name, code in LANGUAGE_CODES.items()}


def language_code(value: str) -> str:
    """Resolve a full language name or ISO-style code to a published code."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError("language must be a non-empty string")
    key = value.strip().casefold()
    if key in LANGUAGE_CODES:
        return LANGUAGE_CODES[key]
    if key in CODE_TO_LANGUAGE:
        return key
    raise ValueError(f"unsupported Indic DiarBench language: {value!r}")


def _finite_number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def validate_split(split: str) -> None:
    """Fail closed unless the dataset split is the published test split."""
    if split != DATASET_SPLIT:
        raise ValueError(
            f"Indic DiarBench is locked test-only; expected split={DATASET_SPLIT!r}"
        )


def validate_row(row: Mapping[str, Any], split: str = DATASET_SPLIT) -> dict[str, Any]:
    """Validate one dataset row and return a small in-memory descriptor.

    The returned object intentionally excludes audio bytes, transcripts, and
    speaker identities. Keep the original row in memory only for scoring.
    """
    validate_split(split)
    required = ("sample_id", "recording_id", "language", "dataset_type",
                "annotated_transcript", "duration_seconds")
    missing = [key for key in required if key not in row]
    if missing:
        raise ValueError(f"missing Indic DiarBench fields: {', '.join(missing)}")

    sample_id = row["sample_id"]
    recording_id = row["recording_id"]
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("sample_id must be a non-empty string")
    if not isinstance(recording_id, str) or not recording_id:
        raise ValueError("recording_id must be a non-empty string")

    code = language_code(row["language"])
    condition = row["dataset_type"]
    if condition not in {"Near field", "Far field", "In the wild"}:
        raise ValueError(f"unknown recording condition: {condition!r}")
    duration = _finite_number(row["duration_seconds"], "duration_seconds")
    if duration <= 0:
        raise ValueError("duration_seconds must be positive")

    segments = validate_segments(row["annotated_transcript"], duration)
    return {
        "sample_id": sample_id,
        "recording_id": recording_id,
        "language": code,
        "condition": condition,
        "duration_seconds": duration,
        "segment_count": len(segments),
    }


def validate_segments(segments: Any, duration: float) -> list[dict[str, Any]]:
    """Validate speaker/time-aligned transcript segments without exporting IDs."""
    if not isinstance(segments, list) or not segments:
        raise ValueError("annotated_transcript must be a non-empty list")
    checked: list[dict[str, Any]] = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, Mapping):
            raise ValueError(f"segment {index} must be a mapping")
        speaker = segment.get("speaker_id")
        text = segment.get("transcript")
        start = _finite_number(segment.get("start_time"), f"segment[{index}].start_time")
        end = _finite_number(segment.get("end_time"), f"segment[{index}].end_time")
        if not isinstance(speaker, str) or not speaker:
            raise ValueError(f"segment {index} has no speaker_id")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"segment {index} has empty transcript")
        if start < 0 or end <= start or end > duration + 0.05:
            raise ValueError(f"segment {index} has invalid time bounds")
        checked.append({
            "index": index,
            "speaker_id": speaker,
            "transcript": text,
            "start_time": start,
            "end_time": min(end, duration),
        })
    return checked


def overlapping_segment_indices(segments: Sequence[Mapping[str, Any]]) -> set[int]:
    """Return segment indices overlapping another speaker's time interval."""
    overlapping: set[int] = set()
    for i, left in enumerate(segments):
        for j in range(i + 1, len(segments)):
            right = segments[j]
            if left["speaker_id"] == right["speaker_id"]:
                continue
            intersection = min(float(left["end_time"]), float(right["end_time"])) - max(
                float(left["start_time"]), float(right["start_time"])
            )
            if intersection > 0:
                overlapping.add(int(left["index"]))
                overlapping.add(int(right["index"]))
    return overlapping


def classify_segments(segments: Sequence[Mapping[str, Any]]) -> dict[str, list[int]]:
    """Classify transcript segments into non-overlap and overlap subsets."""
    overlap = overlapping_segment_indices(segments)
    all_indices = [int(segment["index"]) for segment in segments]
    return {
        "non_overlap": [index for index in all_indices if index not in overlap],
        "overlap": [index for index in all_indices if index in overlap],
    }


def crop_bounds(
    start_seconds: float,
    end_seconds: float,
    duration_seconds: float,
    sample_rate: int = 16000,
    padding_seconds: float = 0.150,
) -> tuple[int, int]:
    """Return padded, clipped waveform sample bounds for one utterance."""
    start = _finite_number(start_seconds, "start_seconds")
    end = _finite_number(end_seconds, "end_seconds")
    duration = _finite_number(duration_seconds, "duration_seconds")
    padding = _finite_number(padding_seconds, "padding_seconds")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if duration <= 0 or start < 0 or end <= start or end > duration + 0.05:
        raise ValueError("invalid crop time bounds")
    if padding < 0:
        raise ValueError("padding_seconds cannot be negative")
    left = max(0.0, start - padding)
    right = min(duration, end + padding)
    first = int(round(left * sample_rate))
    last = int(round(right * sample_rate))
    if last <= first:
        raise ValueError("crop is empty after conversion to samples")
    return first, last


def recording_level_smoke_sample(
    rows: Iterable[Mapping[str, Any]],
    per_language_recordings: int,
    seed: str = "sovereign-diarbench-contract-v1",
) -> list[Mapping[str, Any]]:
    """Deterministic smoke-only sample, keeping every row from chosen recordings.

    This helper is for loader/shape smoke tests only. It must never be used to
    tune models or choose a release candidate on the locked test set.
    """
    if isinstance(per_language_recordings, bool) or not isinstance(per_language_recordings, int):
        raise ValueError("per_language_recordings must be an integer")
    if per_language_recordings <= 0:
        raise ValueError("per_language_recordings must be positive")
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        descriptor = validate_row(row, split=DATASET_SPLIT)
        key = (descriptor["language"], descriptor["recording_id"])
        grouped[key].append(row)

    by_language: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for language, recording_id in grouped:
        by_language[language].append((language, recording_id))

    selected: set[tuple[str, str]] = set()
    for language, keys in by_language.items():
        ranked = sorted(
            keys,
            key=lambda key: hashlib.sha256(
                f"{seed}|{key[0]}|{key[1]}".encode("utf-8")
            ).hexdigest(),
        )
        selected.update(ranked[:per_language_recordings])

    result: list[Mapping[str, Any]] = []
    for key in sorted(selected):
        result.extend(sorted(grouped[key], key=lambda row: str(row["sample_id"])))
    return result


def privacy_safe_metric_row(
    *,
    sample_id: str,
    recording_id: str,
    language: str,
    condition: str,
    reference_words: int,
    substitutions: int,
    deletions: int,
    insertions: int,
    latency_seconds: float,
    audio_sha256: str | None = None,
) -> dict[str, Any]:
    """Build an artifact row that excludes text, audio and speaker identities."""
    if not sample_id or not recording_id:
        raise ValueError("sample and recording IDs are required for clustering")
    if condition not in {"Near field", "Far field", "In the wild"}:
        raise ValueError("unknown recording condition")
    counts = (reference_words, substitutions, deletions, insertions)
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts):
        raise ValueError("metric counts must be non-negative integers")
    latency = _finite_number(latency_seconds, "latency_seconds")
    if latency < 0:
        raise ValueError("latency_seconds cannot be negative")
    if audio_sha256 is not None and (
        not isinstance(audio_sha256, str) or len(audio_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in audio_sha256.casefold())
    ):
        raise ValueError("audio_sha256 must be a 64-character hexadecimal digest")

    return {
        "sample_hash": hashlib.sha256(sample_id.encode("utf-8")).hexdigest(),
        "recording_cluster_hash": hashlib.sha256(recording_id.encode("utf-8")).hexdigest(),
        "language": language_code(language),
        "condition": condition,
        "reference_words": reference_words,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "latency_seconds": latency,
        "audio_sha256": audio_sha256,
    }
