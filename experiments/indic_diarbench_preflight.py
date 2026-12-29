#!/usr/bin/env python3
"""Metadata-only preflight for the locked Indic DiarBench test repository.

This deliberately reads no dataset rows, no audio payloads and no transcript
values. It inspects only dataset configuration, split metadata and Parquet
feature metadata so the publisher TEST split remains unopened.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

DATASET_ID = "sarvamai/indic-diarbench"
DATASET_REVISION = "2edac741ebf5aa3b669dfef9a584ddb344d210e4"
LICENSE = "CC-BY-4.0"

LANGUAGES = (
    "Assamese", "Bengali", "Bodo", "Dogri", "Gujarati", "Hindi",
    "Kannada", "Kashmiri", "Konkani", "Maithili", "Malayalam", "Manipuri",
    "Marathi", "Nepali", "Odia", "Punjabi", "Sanskrit", "Santali",
    "Sindhi", "Tamil", "Telugu", "Urdu",
)
TARGET_LANGUAGES = ("Assamese", "Bengali", "Hindi", "Odia")
EXPECTED_ROW_FIELDS = {
    "audio", "recording_id", "language", "annotated_transcript",
    "dataset_type", "sample_id", "num_speakers", "num_segments",
    "duration_seconds",
}
EXPECTED_SEGMENT_FIELDS = {"speaker_id", "transcript", "start_time", "end_time"}


def feature_name(feature: Any) -> str:
    return type(feature).__name__


def nested_feature_fields(feature: Any) -> list[str]:
    """Extract nested names from a HF Sequence/feature mapping without reading rows."""
    inner = getattr(feature, "feature", feature)
    if isinstance(inner, Mapping):
        return sorted(str(key) for key in inner.keys())
    nested = getattr(inner, "features", None)
    if isinstance(nested, Mapping):
        return sorted(str(key) for key in nested.keys())
    return []


def validate_config_names(config_names: list[str] | tuple[str, ...]) -> list[str]:
    normalized = {str(name).casefold(): str(name) for name in config_names}
    missing = [name for name in LANGUAGES if name.casefold() not in normalized]
    if missing:
        raise ValueError("dataset is missing language configs: " + ", ".join(missing))
    return [normalized[name.casefold()] for name in LANGUAGES]


def inspect_builder(builder: Any, language: str) -> dict[str, Any]:
    info = builder.info
    splits = getattr(info, "splits", None)
    if splits is None:
        raise ValueError(language + ": dataset split metadata is unavailable")
    split_names = sorted(str(key) for key in splits.keys())
    # The dataset is published as a locked TEST-only benchmark.
    if split_names != ["test"]:
        raise ValueError(
            language + ": expected exactly the locked test split, found " + ",".join(split_names)
        )

    features = getattr(info, "features", None)
    if not isinstance(features, Mapping):
        raise ValueError(language + ": Parquet feature metadata is unavailable")
    feature_keys = set(str(key) for key in features.keys())
    missing = sorted(EXPECTED_ROW_FIELDS - feature_keys)
    if missing:
        raise ValueError(language + ": missing required feature metadata: " + ",".join(missing))
    nested = nested_feature_fields(features["annotated_transcript"])
    if not EXPECTED_SEGMENT_FIELDS.issubset(set(nested)):
        raise ValueError(
            language + ": annotated_transcript feature metadata does not expose the required segment fields"
        )

    audio = features["audio"]
    audio_rate = getattr(audio, "sampling_rate", None)
    test_split = splits["test"]
    num_examples = getattr(test_split, "num_examples", None)
    num_bytes = getattr(test_split, "num_bytes", None)
    return {
        "language_config": language,
        "split_names": split_names,
        "test_examples_from_metadata": num_examples,
        "test_bytes_from_metadata": num_bytes,
        "row_feature_names": sorted(feature_keys),
        "audio_feature_type": feature_name(audio),
        "audio_sampling_rate_metadata": audio_rate,
        "annotated_transcript_feature_type": feature_name(features["annotated_transcript"]),
        "annotated_transcript_segment_fields": nested,
        "test_rows_read": 0,
        "audio_payloads_read": 0,
        "transcript_values_read": 0,
    }


def run_preflight() -> dict[str, Any]:
    try:
        from datasets import get_dataset_config_names, load_dataset_builder
    except ImportError as exc:
        raise RuntimeError("Install datasets before running the preflight") from exc

    config_names = get_dataset_config_names(
        DATASET_ID,
        revision=DATASET_REVISION,
    )
    canonical_names = validate_config_names(config_names)
    languages = {}
    for language in TARGET_LANGUAGES:
        builder = load_dataset_builder(
            DATASET_ID,
            name=language,
            revision=DATASET_REVISION,
        )
        languages[language] = inspect_builder(builder, language)

    return {
        "status": "completed",
        "purpose": "repository/config/Parquet-feature metadata only; no test rows opened",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "license": LICENSE,
        "all_22_language_configs_verified": canonical_names,
        "target_languages": languages,
        "publisher_test_split_locked": True,
        "privacy": {
            "test_rows_read": 0,
            "audio_payloads_read": 0,
            "transcript_values_read": 0,
            "sample_ids_read": 0,
            "recording_ids_read": 0,
            "speaker_ids_read": 0,
            "demographics_read": 0,
            "artifact_contains_audio_or_text": False,
        },
        "limitations": [
            "This metadata preflight is not an ASR benchmark.",
            "It validates configuration, split and feature metadata; it deliberately does not materialize or iterate the publisher TEST split.",
            "The exact runtime audio/timestamp values must be validated by the frozen evaluator in its one-time test run, not by opening the locked TEST rows in advance.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_preflight()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "summary.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "dataset_id": result["dataset_id"],
        "dataset_revision": result["dataset_revision"],
        "all_22_language_configs_verified": result["all_22_language_configs_verified"],
        "target_splits": {
            language: details["split_names"]
            for language, details in result["target_languages"].items()
        },
        "row_feature_names": {
            language: details["row_feature_names"]
            for language, details in result["target_languages"].items()
        },
        "transcript_segment_features": {
            language: details["annotated_transcript_segment_fields"]
            for language, details in result["target_languages"].items()
        },
        "privacy": result["privacy"],
        "output": str(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
