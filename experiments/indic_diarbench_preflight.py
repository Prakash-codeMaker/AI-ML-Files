#!/usr/bin/env python3
"""Metadata-only preflight for the locked Indic DiarBench test corpus.

This inspects immutable config/split metadata and Parquet footers using HTTP
range reads. It never iterates Parquet rows, decodes audio, or reads transcript
values. The publisher TEST split remains locked for the future frozen-model run.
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


def validate_config_names(config_names: list[str] | tuple[str, ...]) -> list[str]:
    normalized = {str(name).casefold(): str(name) for name in config_names}
    missing = [language for language in LANGUAGES if language.casefold() not in normalized]
    if missing:
        raise ValueError("missing language configs: " + ", ".join(missing))
    return [normalized[language.casefold()] for language in LANGUAGES]


def _data_file_values(builder: Any) -> list[str]:
    """Read only the config's split-to-file map; do not fetch any file bytes."""
    data_files = getattr(getattr(builder, "config", None), "data_files", None)
    if data_files is None or not hasattr(data_files, "keys"):
        raise ValueError("builder.config.data_files split map is unavailable")
    split_names = sorted(str(name) for name in data_files.keys())
    if split_names != ["test"]:
        raise ValueError(
            "expected exactly the locked test split, found "
            + (",".join(split_names) if split_names else "<none>")
        )
    files = data_files["test"]
    values = [str(value) for value in files]
    if not values:
        raise ValueError("test split declares no Parquet files")
    return values


def _resolve_parquet_url(path: str) -> str:
    if path.startswith(("http://", "https://")):
        return path
    prefix = f"hf://datasets/{DATASET_ID}@{DATASET_REVISION}/"
    if path.startswith(prefix):
        path = path[len(prefix):]
    elif path.startswith("hf://datasets/"):
        # Fail closed rather than silently redirecting a different repo/revision.
        raise ValueError("Parquet reference does not match the pinned dataset revision")
    from huggingface_hub import hf_hub_url
    return hf_hub_url(
        repo_id=DATASET_ID,
        filename=path,
        repo_type="dataset",
        revision=DATASET_REVISION,
    )


def nested_arrow_fields(data_type: Any, pa: Any) -> list[str]:
    while pa.types.is_list(data_type) or pa.types.is_large_list(data_type):
        data_type = data_type.value_type
    if pa.types.is_struct(data_type):
        return sorted(field.name for field in data_type)
    return []


def inspect_arrow_schema(schema: Any, pa: Any, language: str) -> dict[str, Any]:
    names = set(schema.names)
    missing = sorted(EXPECTED_ROW_FIELDS - names)
    if missing:
        raise ValueError(
            language + ": Parquet footer is missing required fields: " + ",".join(missing)
        )
    transcript_fields = nested_arrow_fields(schema.field("annotated_transcript").type, pa)
    if not EXPECTED_SEGMENT_FIELDS.issubset(set(transcript_fields)):
        raise ValueError(
            language + ": Parquet footer annotated_transcript struct is missing: "
            + ",".join(sorted(EXPECTED_SEGMENT_FIELDS - set(transcript_fields)))
        )
    audio_type = schema.field("audio").type
    return {
        "row_feature_names": sorted(names),
        "annotated_transcript_arrow_type": str(schema.field("annotated_transcript").type),
        "annotated_transcript_segment_fields": transcript_fields,
        "audio_arrow_type": str(audio_type),
        "audio_struct_fields": nested_arrow_fields(audio_type, pa),
        "schema_source": "Parquet footer via HTTP range read",
    }


def inspect_builder(builder: Any, language: str, *, read_parquet_footer: bool = True) -> dict[str, Any]:
    """Inspect config metadata and optionally Parquet footer only; no row batches."""
    info = builder.info
    file_values = _data_file_values(builder)
    split_info = getattr(info, "splits", None)
    split_source = "builder.info.splits" if split_info is not None else "builder.config.data_files"
    if split_info is not None and hasattr(split_info, "keys"):
        split_names = sorted(str(name) for name in split_info.keys())
        if split_names != ["test"]:
            raise ValueError(
                language + ": expected exactly the locked test split, found "
                + (",".join(split_names) if split_names else "<none>")
            )
        test_metadata = split_info["test"]
    else:
        split_names = ["test"]
        test_metadata = None

    if read_parquet_footer:
        import fsspec
        import pyarrow as pa
        import pyarrow.parquet as pq

        schemas = []
        parquet_rows = 0
        parquet_row_groups = 0
        # ParquetFile inspects the footer with seek/range reads. No read_table,
        # read_row_group, iter_batches, or Dataset iteration is performed.
        for value in file_values:
            url = _resolve_parquet_url(value)
            with fsspec.open(url, "rb", block_size=64 * 1024, cache_type="readahead") as source:
                parquet = pq.ParquetFile(source)
                schemas.append(parquet.schema_arrow)
                parquet_rows += int(parquet.metadata.num_rows)
                parquet_row_groups += int(parquet.metadata.num_row_groups)
        if not schemas:
            raise ValueError(language + ": no Parquet footer metadata was inspected")
        schema = schemas[0]
        for other in schemas[1:]:
            if not schema.equals(other, check_metadata=False):
                raise ValueError(language + ": Parquet shard schemas disagree")
        schema_metadata = inspect_arrow_schema(schema, pa, language)
        parquet_file_count = len(file_values)
    else:
        schema_metadata = {
            "row_feature_names": None,
            "annotated_transcript_segment_fields": None,
            "schema_source": "not inspected for non-target language",
        }
        parquet_file_count = None
        parquet_rows = None
        parquet_row_groups = None

    return {
        "config_present": True,
        "split_names": split_names,
        "split_metadata_source": split_source,
        "test_split_declared": True,
        "test_examples_from_split_metadata": getattr(test_metadata, "num_examples", None),
        "test_bytes_from_split_metadata": getattr(test_metadata, "num_bytes", None),
        "parquet_file_count": parquet_file_count,
        "parquet_rows_from_footer_metadata": parquet_rows,
        "parquet_row_groups_from_footer_metadata": parquet_row_groups,
        **schema_metadata,
        "split_rows_read": 0,
        "audio_payloads_read": 0,
        "transcript_values_read": 0,
    }


def run_preflight() -> dict[str, Any]:
    try:
        from datasets import get_dataset_config_names, load_dataset_builder
    except ImportError as exc:
        raise RuntimeError("Install datasets before running the preflight") from exc

    config_names = get_dataset_config_names(DATASET_ID, revision=DATASET_REVISION)
    canonical_names = validate_config_names(config_names)
    results: dict[str, Any] = {}
    for language in canonical_names:
        builder = load_dataset_builder(
            DATASET_ID,
            name=language,
            revision=DATASET_REVISION,
        )
        results[language] = inspect_builder(
            builder,
            language,
            read_parquet_footer=language in TARGET_LANGUAGES,
        )

    return {
        "status": "completed",
        "purpose": "all-config split metadata and four-language Parquet-footer schema preflight; zero rows read",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "license": LICENSE,
        "language_config_count": len(results),
        "languages": results,
        "publisher_test_split_rows_read": False,
        "parquet_footer_metadata_read": True,
        "audio_payloads_downloaded_or_decoded": False,
        "transcript_values_read": False,
        "privacy": {
            "audio_exported": False,
            "transcripts_exported": False,
            "sample_ids_exported": False,
            "recording_ids_exported": False,
            "speaker_ids_exported": False,
            "demographics_exported": False,
        },
        "limitations": [
            "Only Parquet footer/schema and row-group metadata are read; no row batches are fetched.",
            "This is schema preflight, not an ASR benchmark or row-value validation.",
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
        "target_language_schema": {
            language: {
                "schema_source": result["languages"][language]["schema_source"],
                "row_fields": result["languages"][language]["row_feature_names"],
                "segment_fields": result["languages"][language]["annotated_transcript_segment_fields"],
                "parquet_files": result["languages"][language]["parquet_file_count"],
                "parquet_rows_from_footer": result["languages"][language]["parquet_rows_from_footer_metadata"],
            }
            for language in TARGET_LANGUAGES
        },
        "publisher_test_split_rows_read": False,
        "audio_payloads_downloaded_or_decoded": False,
        "transcript_values_read": False,
        "output": str(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
