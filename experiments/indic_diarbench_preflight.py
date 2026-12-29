#!/usr/bin/env python3
"""Metadata-only preflight for the locked Indic DiarBench test corpus.

This tool inspects dataset config names, split metadata and feature metadata.
It deliberately never iterates a split, downloads Parquet rows, decodes audio,
or reads transcript/sample/recording/speaker values.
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
    "audio",
    "recording_id",
    "language",
    "annotated_transcript",
    "dataset_type",
    "sample_id",
    "num_speakers",
    "num_segments",
    "duration_seconds",
}
EXPECTED_SEGMENT_FIELDS = {
    "speaker_id",
    "transcript",
    "start_time",
    "end_time",
}


def validate_config_names(config_names: list[str] | tuple[str, ...]) -> list[str]:
    """Return canonical config names in project order, failing on missing configs."""
    normalized = {str(name).casefold(): str(name) for name in config_names}
    missing = [language for language in LANGUAGES if language.casefold() not in normalized]
    if missing:
        raise ValueError("missing language configs: " + ", ".join(missing))
    return [normalized[language.casefold()] for language in LANGUAGES]


def nested_feature_fields(feature: Any) -> list[str]:
    """Inspect a nested HF Sequence/struct feature without reading any rows."""
    if isinstance(feature, Mapping):
        return sorted(str(key) for key in feature.keys())
    inner = getattr(feature, "feature", None)
    if isinstance(inner, Mapping):
        return sorted(str(key) for key in inner.keys())
    features = getattr(inner, "features", None)
    if isinstance(features, Mapping):
        return sorted(str(key) for key in features.keys())
    features = getattr(feature, "features", None)
    if isinstance(features, Mapping):
        return sorted(str(key) for key in features.keys())
    return []


def _feature_type(feature: Any) -> str:
    return type(feature).__name__


def inspect_builder(builder: Any, language: str) -> dict[str, Any]:
    """Inspect one config's builder.info only; no datasets or split rows are touched."""
    info = builder.info
    split_info = getattr(info, "splits", None)
    split_metadata_source = "builder.info.splits"
    if split_info is not None and hasattr(split_info, "keys"):
        split_names = sorted(str(name) for name in split_info.keys())
    else:
        # Parquet repositories often expose split-to-file mappings in config
        # metadata even when DatasetInfo.splits has not been populated.
        data_files = getattr(getattr(builder, "config", None), "data_files", None)
        if data_files is None:
            raise ValueError(
                language + ": split metadata unavailable from both builder.info.splits "
                "and builder.config.data_files"
            )
        if hasattr(data_files, "keys"):
            split_names = sorted(str(name) for name in data_files.keys())
        elif isinstance(data_files, (list, tuple)):
            split_names = ["test"] if data_files else []
        else:
            raise ValueError(
                language + ": unsupported builder.config.data_files metadata type "
                + type(data_files).__name__
            )
        split_metadata_source = "builder.config.data_files"
    if split_names != ["test"]:
        raise ValueError(
            language + ": expected exactly the locked test split, found "
            + (",".join(split_names) if split_names else "<none>")
        )

    features = getattr(info, "features", None)
    if not isinstance(features, Mapping):
        features = getattr(getattr(builder, "config", None), "features", None)
    if not isinstance(features, Mapping):
        raise ValueError(language + ": Parquet feature metadata is unavailable")
    feature_names = {str(key) for key in features.keys()}
    missing = sorted(EXPECTED_ROW_FIELDS - feature_names)
    if missing:
        raise ValueError(
            language + ": missing required top-level feature metadata: " + ",".join(missing)
        )

    nested_fields = nested_feature_fields(features["annotated_transcript"])
    if not EXPECTED_SEGMENT_FIELDS.issubset(set(nested_fields)):
        raise ValueError(
            language + ": nested annotated_transcript feature metadata is incomplete; "
            "expected " + ",".join(sorted(EXPECTED_SEGMENT_FIELDS))
        )

    audio_feature = features["audio"]
    sampling_rate = getattr(audio_feature, "sampling_rate", None)
    test_metadata = split_info["test"] if split_info is not None else None
    return {
        "config_present": True,
        "split_names": split_names,
        "split_metadata_source": split_metadata_source,
        "test_split_declared": True,
        "test_examples_from_metadata": getattr(test_metadata, "num_examples", None),
        "test_bytes_from_metadata": getattr(test_metadata, "num_bytes", None),
        "row_feature_names": sorted(feature_names),
        "annotated_transcript_feature_type": _feature_type(features["annotated_transcript"]),
        "annotated_transcript_segment_fields": nested_fields,
        "audio_feature_type": _feature_type(audio_feature),
        "audio_sampling_rate_metadata": sampling_rate,
        "split_rows_read": 0,
        "audio_payloads_read": 0,
        "transcript_values_read": 0,
    }


def run_preflight() -> dict[str, Any]:
    try:
        from datasets import get_dataset_config_names, load_dataset_builder
    except ImportError as exc:
        raise RuntimeError(
            "Install datasets first: python -m pip install 'datasets>=3.0,<5'"
        ) from exc

    config_names = get_dataset_config_names(
        DATASET_ID,
        revision=DATASET_REVISION,
    )
    canonical_names = validate_config_names(config_names)
    results: dict[str, Any] = {}

    # Inspect all 22 configs and their split/feature metadata. load_dataset_builder
    # does not iterate or materialize split rows.
    for language in canonical_names:
        builder = load_dataset_builder(
            DATASET_ID,
            name=language,
            revision=DATASET_REVISION,
        )
        results[language] = inspect_builder(builder, language)

    return {
        "status": "completed",
        "purpose": "metadata-only preflight; no split rows or audio/transcript values read",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "license": LICENSE,
        "language_config_count": len(results),
        "languages": results,
        "publisher_test_split_rows_read": False,
        "audio_downloaded_or_decoded": False,
        "transcripts_read": False,
        "privacy": {
            "audio_exported": False,
            "transcripts_exported": False,
            "sample_ids_exported": False,
            "recording_ids_exported": False,
            "speaker_ids_exported": False,
            "demographics_exported": False,
        },
        "limitations": [
            "Only immutable Hub configuration, split and feature metadata are inspected.",
            "This is not row-level validation and produces no ASR score.",
            "The publisher TEST split remains locked for a later frozen-model evaluation.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    result = run_preflight()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "summary.json"
    output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "dataset_id": result["dataset_id"],
        "dataset_revision": result["dataset_revision"],
        "language_config_count": result["language_config_count"],
        "languages": sorted(result["languages"]),
        "publisher_test_split_rows_read": False,
        "audio_downloaded_or_decoded": False,
        "transcripts_read": False,
        "output": str(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
