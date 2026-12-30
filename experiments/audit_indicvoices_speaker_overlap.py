#!/usr/bin/env python3
"""Metadata-only IndicVoices TRAIN/VALID speaker overlap audit.

This tool reads only projected Parquet metadata columns. It refuses to run
without an explicitly reviewed access flag, HF_TOKEN, and a private HMAC key.
It never decodes audio or reads transcript columns.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import hmac
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

DATASET_ID = "ai4bharat/IndicVoices"
PINNED_REVISION = "c96f9088f138cf89d419da7e8e643e1f05c00a87"
LANGUAGES = ("assamese", "bengali", "hindi", "odia")
SPLITS = ("train", "valid")
EXPECTED_ROWS = {
    "assamese": {"train": 469187, "valid": 5062},
    "bengali": {"train": 335367, "valid": 4009},
    "hindi": {"train": 445160, "valid": 5530},
    "odia": {"train": 394263, "valid": 5245},
}
META_COLUMNS = ("speaker_id", "scenario", "task_name", "duration", "lang")
FORBIDDEN_COLUMNS = {
    "audio", "audio_filepath", "text", "verbatim", "normalized",
    "unsanitized_verbatim", "unsanitized_normalized", "transcript",
}


def _token(value: Any) -> str:
    return str(value or "").strip()


def hmac_speaker(value: Any, secret: bytes) -> str:
    """Return a keyed digest for in-memory split comparison only."""
    raw = _token(value)
    if not raw:
        return ""
    return hmac.new(secret, raw.encode("utf-8"), hashlib.sha256).hexdigest()


def path_tokens(path: str) -> set[str]:
    return {part for part in re.split(r"[^a-z0-9]+", path.casefold()) if part}


def map_parquet_files(paths: list[str]) -> dict[str, dict[str, list[str]]]:
    """Map each parquet path to exactly one known language/split, fail closed."""
    result = {language: {split: [] for split in SPLITS} for language in LANGUAGES}
    ambiguous: list[str] = []
    unmatched: list[str] = []
    for path in paths:
        if not path.casefold().endswith(".parquet"):
            continue
        tokens = path_tokens(path)
        languages = [language for language in LANGUAGES if language in tokens]
        splits = [split for split in ("train", "valid", "test", "validation") if split in tokens]
        if not languages or not splits:
            unmatched.append(path)
            continue
        if len(languages) != 1 or len(splits) != 1:
            ambiguous.append(path)
            continue
        split = "valid" if splits[0] == "validation" else splits[0]
        if split in SPLITS:
            result[languages[0]][split].append(path)
    if ambiguous:
        raise ValueError(
            "Parquet file layout is ambiguous; refusing to select files: "
            + ", ".join(ambiguous[:12])
        )
    missing = [
        f"{language}/{split}"
        for language in LANGUAGES
        for split in SPLITS
        if not result[language][split]
    ]
    if missing:
        sample = ", ".join(unmatched[:12])
        raise ValueError(
            "Could not map required Parquet files for: " + ", ".join(missing)
            + (f". Unmatched parquet paths (first 12): {sample}" if sample else "")
        )
    return result


def _assert_range_support(url: str, headers: dict[str, str], requests_module) -> None:
    """Verify Range support before opening any Parquet data columns."""
    response = requests_module.get(
        url,
        headers={**headers, "Range": "bytes=0-0"},
        allow_redirects=True,
        stream=True,
        timeout=(20, 60),
    )
    try:
        if response.status_code != 206:
            raise RuntimeError(
                "Parquet server did not honor a one-byte Range request "
                f"(HTTP {response.status_code}); refusing any full-file download."
            )
        content_range = response.headers.get("Content-Range", "")
        if not content_range.casefold().startswith("bytes 0-0/"):
            raise RuntimeError(
                "Range response is missing the expected Content-Range header; "
                "refusing to read this file."
            )
        _ = response.raw.read(1)
    finally:
        response.close()


def scan_parquet_file(
    url: str,
    *,
    hf_token: str,
    hmac_secret: bytes,
    pa_module,
    pq_module,
    fsspec_module,
    requests_module,
) -> dict[str, Any]:
    """Read only approved metadata columns from one remote Parquet file."""
    headers = {"Authorization": f"Bearer {hf_token}"}
    _assert_range_support(url, headers, requests_module)

    opener = fsspec_module.open(
        url,
        mode="rb",
        block_size=1 << 20,
        cache_type="none",
        headers=headers,
    )
    with opener as remote_file:
        parquet = pq_module.ParquetFile(remote_file)
        names = set(parquet.schema_arrow.names)
        if "speaker_id" not in names:
            raise ValueError("Parquet schema is missing required speaker_id.")
        selected = [name for name in META_COLUMNS if name in names]
        if any(name.casefold() in FORBIDDEN_COLUMNS for name in selected):
            raise RuntimeError("Forbidden audio/transcript column selected.")
        if selected != [name for name in META_COLUMNS if name in names]:
            raise RuntimeError("Unexpected metadata-column projection.")

        result: dict[str, Any] = {
            "rows": 0,
            "speaker_hmacs": set(),
            "missing_speaker_rows": 0,
            "scenario_counts": collections.Counter(),
            "task_name_counts": collections.Counter(),
            "lang_counts": collections.Counter(),
            "duration_seconds": 0.0,
            "duration_rows": 0,
            "duration_invalid_rows": 0,
            "parquet_files_scanned": 1,
            "schema_columns": sorted(names),
        }
        for batch in parquet.iter_batches(batch_size=65536, columns=selected):
            arrays = {
                name: batch.column(batch.schema.get_field_index(name)).to_pylist()
                for name in selected
            }
            row_count = batch.num_rows
            result["rows"] += row_count
            for index in range(row_count):
                speaker = arrays["speaker_id"][index]
                digest = hmac_speaker(speaker, hmac_secret)
                if not digest:
                    result["missing_speaker_rows"] += 1
                else:
                    result["speaker_hmacs"].add(digest)
                for column, counter_name in (
                    ("scenario", "scenario_counts"),
                    ("task_name", "task_name_counts"),
                    ("lang", "lang_counts"),
                ):
                    if column not in arrays:
                        continue
                    label = _token(arrays[column][index]) or "__MISSING__"
                    result[counter_name][label] += 1
                if "duration" in arrays:
                    value = arrays["duration"][index]
                    try:
                        number = float(value)
                        if number < 0 or number != number or number in (float("inf"), float("-inf")):
                            raise ValueError("invalid duration")
                        result["duration_seconds"] += number
                        result["duration_rows"] += 1
                    except (TypeError, ValueError):
                        result["duration_invalid_rows"] += 1

        expected_rows = parquet.metadata.num_rows
        if result["rows"] != expected_rows:
            raise RuntimeError(
                f"Projected scan row count mismatch: scanned {result['rows']}, "
                f"Parquet footer declares {expected_rows}."
            )
        # No raw IDs or keyed digests are returned to the caller.
        result["unique_speakers"] = len(result["speaker_hmacs"])
        return result


def _safe_split_summary(scan: dict[str, Any], expected: int) -> dict[str, Any]:
    return {
        "rows": int(scan["rows"]),
        "expected_rows_from_pinned_readme": int(expected),
        "row_count_matches": int(scan["rows"]) == int(expected),
        "unique_speakers": int(scan["unique_speakers"]),
        "missing_speaker_rows": int(scan["missing_speaker_rows"]),
        "duration_hours": round(float(scan["duration_seconds"]) / 3600.0, 4),
        "duration_rows": int(scan["duration_rows"]),
        "duration_invalid_rows": int(scan["duration_invalid_rows"]),
        "scenario_counts": dict(sorted(scan["scenario_counts"].items())),
        "task_name_counts": dict(sorted(scan["task_name_counts"].items())),
        "lang_counts": dict(sorted(scan["lang_counts"].items())),
        "parquet_files_scanned": int(scan["parquet_files_scanned"]),
        "projection_columns": list(META_COLUMNS),
        "audio_columns_read": False,
        "transcript_columns_read": False,
        "raw_speaker_ids_exported": False,
        "speaker_hmacs_exported": False,
    }


def run_audit(
    *,
    hf_token: str,
    hmac_secret: bytes,
    reviewed_access: bool,
    output_path: Path,
    revision: str = PINNED_REVISION,
) -> dict[str, Any]:
    if not reviewed_access:
        raise PermissionError(
            "The account holder must personally review and accept the official IndicVoices "
            "access conditions before running this audit."
        )
    if not hf_token.strip():
        raise PermissionError("HF_TOKEN is required; do not paste it into chat or commit it.")
    if len(hmac_secret) < 32:
        raise ValueError("HMAC key must contain at least 32 bytes.")
    if revision != PINNED_REVISION:
        raise ValueError(
            "Revision does not match the reviewed metadata snapshot. Create a new protocol "
            "and re-check row counts/schema before using a different revision."
        )

    import fsspec
    import pyarrow as pa
    import pyarrow.parquet as pq
    import requests
    from huggingface_hub import HfApi, hf_hub_url

    api = HfApi(token=hf_token)
    info = api.dataset_info(DATASET_ID, revision=revision, files_metadata=True)
    if getattr(info, "sha", None) != revision:
        raise RuntimeError(
            f"Hub resolved revision {getattr(info, 'sha', None)!r}, expected exact pin {revision!r}."
        )
    sibling_paths = [
        sibling.rfilename
        for sibling in (getattr(info, "siblings", None) or [])
        if str(sibling.rfilename).casefold().endswith(".parquet")
    ]
    if not sibling_paths:
        raise RuntimeError(
            "No Parquet files are visible at the pinned gated revision. "
            "Do not substitute the mutable Dataset Viewer conversion branch."
        )
    file_map = map_parquet_files(sibling_paths)

    results: dict[str, Any] = {}
    disjoint_by_language: dict[str, bool] = {}
    for language in LANGUAGES:
        scanned: dict[str, dict[str, Any]] = {}
        for split in SPLITS:
            aggregate: dict[str, Any] = {
                "rows": 0,
                "speaker_hmacs": set(),
                "missing_speaker_rows": 0,
                "scenario_counts": collections.Counter(),
                "task_name_counts": collections.Counter(),
                "lang_counts": collections.Counter(),
                "duration_seconds": 0.0,
                "duration_rows": 0,
                "duration_invalid_rows": 0,
                "parquet_files_scanned": 0,
            }
            for filename in sorted(file_map[language][split]):
                url = hf_hub_url(
                    repo_id=DATASET_ID,
                    filename=filename,
                    repo_type="dataset",
                    revision=revision,
                )
                part = scan_parquet_file(
                    url,
                    hf_token=hf_token,
                    hmac_secret=hmac_secret,
                    pa_module=pa,
                    pq_module=pq,
                    fsspec_module=fsspec,
                    requests_module=requests,
                )
                aggregate["rows"] += part["rows"]
                aggregate["speaker_hmacs"].update(part["speaker_hmacs"])
                aggregate["missing_speaker_rows"] += part["missing_speaker_rows"]
                aggregate["scenario_counts"].update(part["scenario_counts"])
                aggregate["task_name_counts"].update(part["task_name_counts"])
                aggregate["lang_counts"].update(part["lang_counts"])
                aggregate["duration_seconds"] += part["duration_seconds"]
                aggregate["duration_rows"] += part["duration_rows"]
                aggregate["duration_invalid_rows"] += part["duration_invalid_rows"]
                aggregate["parquet_files_scanned"] += 1
            scanned[split] = aggregate

        train_speakers = scanned["train"]["speaker_hmacs"]
        valid_speakers = scanned["valid"]["speaker_hmacs"]
        overlap_count = len(train_speakers & valid_speakers)
        missing_speakers = (
            scanned["train"]["missing_speaker_rows"]
            + scanned["valid"]["missing_speaker_rows"]
        )
        row_counts_match = all(
            scanned[split]["rows"] == EXPECTED_ROWS[language][split]
            for split in SPLITS
        )
        has_valid_duration = all(
            scanned[split]["duration_invalid_rows"] == 0
            and scanned[split]["duration_rows"] == scanned[split]["rows"]
            for split in SPLITS
        )
        speaker_disjoint = overlap_count == 0 and missing_speakers == 0
        disjoint_by_language[language] = speaker_disjoint
        results[language] = {
            "train": _safe_split_summary(scanned["train"], EXPECTED_ROWS[language]["train"]),
            "valid": _safe_split_summary(scanned["valid"], EXPECTED_ROWS[language]["valid"]),
            "train_valid_speaker_overlap_count": overlap_count,
            "train_valid_speaker_overlap_fraction_of_valid_unique": (
                round(overlap_count / len(valid_speakers), 6) if valid_speakers else None
            ),
            "speaker_disjoint": speaker_disjoint,
            "row_counts_match_pinned_readme": row_counts_match,
            "duration_metadata_valid": has_valid_duration,
        }
        # Do not retain speaker hashes beyond the per-language comparison.
        del train_speakers, valid_speakers, scanned

    complete = all(disjoint_by_language.values())
    data_checks = all(
        item["row_counts_match_pinned_readme"] and item["duration_metadata_valid"]
        for item in results.values()
    )
    summary = {
        "status": "PASS_METADATA_AUDIT" if complete and data_checks else "BLOCKED",
        "dataset": DATASET_ID,
        "revision": revision,
        "access_review_confirmed_by_operator": True,
        "languages": list(LANGUAGES),
        "split_inventory_audited": list(SPLITS),
        "results_by_language": results,
        "four_language_valid_is_speaker_disjoint_from_train": complete,
        "four_language_metadata_counts_and_durations_valid": data_checks,
        "cross_language_speaker_identity_scope": "not assessed; publisher speaker_id global uniqueness is not established by this audit",
        "data_access_method": "pinned raw Parquet at immutable commit; HTTP byte-range reads; PyArrow projection pushdown",
        "columns_projected": list(META_COLUMNS),
        "audio_columns_read": False,
        "transcript_columns_read": False,
        "audio_decoded": False,
        "raw_speaker_ids_written": False,
        "speaker_hmacs_written": False,
        "hmac_key_written": False,
        "full_parquet_files_downloaded": False,
        "limitations": [
            "A zero TRAIN/VALID speaker-ID intersection is evidence only for the publisher speaker_id field and this exact pinned revision.",
            "The audit does not establish that speaker_id is globally unique across languages.",
            "No ASR model inference, WER/CER evaluation, training, tuning or pseudo-labelling is performed.",
            "Publisher VALID remains a development split, not a final locked external test.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(output_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument(
        "--confirm-access-reviewed",
        action="store_true",
        help="Operator confirms they personally reviewed and accepted the current official gate terms.",
    )
    args = parser.parse_args()
    hf_token = os.environ.get("HF_TOKEN", "")
    hmac_text = os.environ.get("SOVEREIGN_SPEAKER_HMAC_KEY", "")
    try:
        result = run_audit(
            hf_token=hf_token,
            hmac_secret=hmac_text.encode("utf-8"),
            reviewed_access=args.confirm_access_reviewed,
            output_path=args.output,
            revision=args.revision,
        )
    except Exception as exc:
        # Do not echo URLs with signed query parameters or any credential material.
        print(f"AUDIT_ABORTED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": result["status"],
        "dataset": result["dataset"],
        "revision": result["revision"],
        "languages": result["languages"],
        "four_language_valid_is_speaker_disjoint_from_train":
            result["four_language_valid_is_speaker_disjoint_from_train"],
        "audio_columns_read": result["audio_columns_read"],
        "transcript_columns_read": result["transcript_columns_read"],
        "report": str(args.output),
    }, indent=2))
    return 0 if result["status"] == "PASS_METADATA_AUDIT" else 1


if __name__ == "__main__":
    raise SystemExit(main())
