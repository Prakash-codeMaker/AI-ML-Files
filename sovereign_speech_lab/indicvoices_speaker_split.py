#!/usr/bin/env python3
"""Build speaker-disjoint IndicVoices manifests from a reviewed local JSONL index.

This tool never downloads IndicVoices, accepts the Hub gate, reads audio, or
infers speaker identity. Raw speaker/source row IDs are pseudonymized with a
private HMAC key held in an environment variable and never written to output.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SPLIT_ALIASES = {"train": "train", "valid": "valid", "validation": "valid"}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def hmac_key(key: bytes, namespace: str, value: str) -> str:
    if len(key) < 32:
        raise ValueError("HMAC key must contain at least 32 bytes")
    payload = (namespace + "\0" + value).encode("utf-8")
    return hmac.new(key, payload, hashlib.sha256).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected JSON object")
            rows.append(row)
    return rows


def stable_speaker_key(
    dataset_id: str,
    language: str,
    speaker_id: str,
    scope: str,
    secret: bytes,
) -> str:
    if scope == "language":
        scoped_id = f"{dataset_id}\0{language}\0{speaker_id}"
    elif scope == "global":
        scoped_id = f"{dataset_id}\0{speaker_id}"
    else:
        raise ValueError("speaker scope must be global or language")
    return hmac_key(secret, "speaker", scoped_id)


def stable_partition(
    dataset_id: str,
    speaker_key: str,
    seed: int,
    test_fraction: float,
) -> str:
    digest = hashlib.sha256(
        f"{dataset_id}\0{seed}\0{speaker_key}".encode("utf-8")
    ).hexdigest()
    score = int(digest[:16], 16) / float(16**16)
    return "test" if score < test_fraction else "dev"


def normalize_source_split(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    try:
        return SPLIT_ALIASES[normalized]
    except KeyError as exc:
        raise ValueError(
            f"unsupported source_split={value!r}; expected train, valid or validation"
        ) from exc


def prepare_rows(
    rows: list[dict[str, Any]],
    *,
    dataset_id: str,
    dataset_revision: str,
    seed: int,
    test_fraction: float,
    speaker_scope: str,
    reference_field: str,
    license_attested: bool,
    min_speakers_per_language: int,
    speaker_hmac_key: bytes,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if not license_attested:
        raise ValueError(
            "Dataset access terms, per-row licences, attribution and intended use "
            "must be reviewed by the operator before staging."
        )
    if len(speaker_hmac_key) < 32:
        raise ValueError("speaker HMAC key must contain at least 32 bytes")
    if not 0.05 <= test_fraction <= 0.95:
        raise ValueError("test_fraction must be between 0.05 and 0.95")
    if min_speakers_per_language < 1:
        raise ValueError("min_speakers_per_language must be at least 1")

    required = (
        "source_row_id", "source_split", "language", "speaker_id",
        "audio_sha256", "license", "license_source",
    )
    seen_rows: set[str] = set()
    seen_audio: set[str] = set()
    normalized: list[dict[str, Any]] = []
    speakers_by_source_split = {"train": set(), "valid": set()}
    languages: set[str] = set()

    for index, original in enumerate(rows, 1):
        missing = [field for field in required if original.get(field) in (None, "")]
        if missing:
            raise ValueError(f"input row {index}: missing required fields {missing}")

        source_row_id = str(original["source_row_id"]).strip()
        if source_row_id in seen_rows:
            raise ValueError(
                "duplicate source_row_id; qualify IDs with config/language if "
                "the source only guarantees local uniqueness"
            )
        seen_rows.add(source_row_id)

        source_split = normalize_source_split(original["source_split"])
        language = str(original["language"]).strip().lower()
        speaker_id = str(original["speaker_id"]).strip()
        audio_hash = str(original["audio_sha256"]).strip().lower()
        license_value = str(original["license"]).strip()
        license_source = str(original["license_source"]).strip()

        if not language:
            raise ValueError(f"input row {index}: empty language")
        if not speaker_id:
            raise ValueError(f"input row {index}: empty speaker_id")
        if not license_value or not license_source:
            raise ValueError(f"input row {index}: license and license_source are required")
        if not SHA256_RE.fullmatch(audio_hash):
            raise ValueError(
                f"input row {index}: audio_sha256 must be a 64-character lowercase SHA-256"
            )
        if audio_hash in seen_audio:
            raise ValueError(
                f"duplicate audio content hash {audio_hash}; remove duplicate/repacked "
                "rows before split assignment"
            )
        seen_audio.add(audio_hash)

        transcript = original.get(reference_field)
        if transcript is None or not str(transcript).strip():
            raise ValueError(
                f"input row {index}: missing non-empty reference field {reference_field!r}"
            )

        speaker_key = stable_speaker_key(
            dataset_id, language, speaker_id, speaker_scope, speaker_hmac_key
        )
        speakers_by_source_split[source_split].add(speaker_key)
        languages.add(language)

        try:
            duration = (
                float(original["duration_seconds"])
                if original.get("duration_seconds") not in (None, "")
                else None
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(f"input row {index}: invalid duration_seconds") from exc
        if duration is not None and (duration <= 0 or not (duration < float("inf"))):
            raise ValueError(f"input row {index}: duration_seconds must be finite and positive")

        normalized.append({
            "source_row_id": source_row_id,
            "source_split": source_split,
            "language": language,
            "speaker_key_hmac_sha256": speaker_key,
            "audio_sha256": audio_hash,
            "reference": str(transcript),
            "reference_field": reference_field,
            "audio_path": str(original.get("audio_path", "")).strip() or None,
            "duration_seconds": duration,
            "scenario": (
                str(original.get("scenario")).strip()
                if original.get("scenario") not in (None, "")
                else None
            ),
            "license": license_value,
            "license_source": license_source,
        })

    if not speakers_by_source_split["train"]:
        raise ValueError("No source_split=train rows were supplied")
    if not speakers_by_source_split["valid"]:
        raise ValueError(
            "No source_split=valid rows were supplied. Inspect the accepted "
            "dataset revision; do not silently substitute another split."
        )

    train_speakers = speakers_by_source_split["train"]
    valid_speakers = speakers_by_source_split["valid"]
    overlapping_speakers = train_speakers & valid_speakers

    output: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    excluded_valid_rows = 0

    for row in normalized:
        speaker_key = row["speaker_key_hmac_sha256"]
        if row["source_split"] == "train":
            destination = "train"
        else:
            if speaker_key in overlapping_speakers:
                excluded_valid_rows += 1
                continue
            destination = stable_partition(
                dataset_id, speaker_key, seed, test_fraction
            )

        record = {
            "record_id": hmac_key(
                speaker_hmac_key,
                "record",
                f"{dataset_id}\0{dataset_revision}\0{row['source_row_id']}\0{row['audio_sha256']}",
            ),
            "dataset_id": dataset_id,
            "dataset_revision": dataset_revision,
            "language": row["language"],
            "audio_path": row["audio_path"],
            "audio_sha256": row["audio_sha256"],
            "reference": row["reference"],
            "reference_field": row["reference_field"],
            "speaker_key_hmac_sha256": speaker_key,
            "source_row_key_hmac_sha256": hmac_key(
                speaker_hmac_key, "source-row", row["source_row_id"]
            ),
            "split": destination,
            "source_split": row["source_split"],
            "split_derivation": (
                "publisher_train"
                if destination == "train"
                else "speaker_hash_partition_of_publisher_valid"
            ),
            "duration_seconds": row["duration_seconds"],
            "scenario": row["scenario"],
            "license": row["license"],
            "license_source": row["license_source"],
            "license_attestation": "operator_confirmed_access_terms_and_intended_use",
        }
        output[destination].append(record)

    speaker_sets: dict[str, set[str]] = {}
    language_speaker_counts: dict[str, dict[str, int]] = {}
    for split, split_rows in output.items():
        speaker_sets[split] = {r["speaker_key_hmac_sha256"] for r in split_rows}
        per_language: dict[str, set[str]] = defaultdict(set)
        for row in split_rows:
            per_language[row["language"]].add(row["speaker_key_hmac_sha256"])
        language_speaker_counts[split] = {
            language: len(per_language.get(language, set()))
            for language in sorted(languages)
        }

    pairs = (("train", "dev"), ("train", "test"), ("dev", "test"))
    for left, right in pairs:
        if speaker_sets[left] & speaker_sets[right]:
            raise RuntimeError(f"speaker leakage detected between {left} and {right}")

    missing_coverage = []
    for language in sorted(languages):
        for split in ("train", "dev", "test"):
            count = language_speaker_counts[split][language]
            if count < min_speakers_per_language:
                missing_coverage.append(
                    f"{language}/{split}={count} speakers (minimum {min_speakers_per_language})"
                )
    if missing_coverage:
        raise ValueError(
            "Insufficient speaker coverage after leakage removal: "
            + "; ".join(missing_coverage)
            + ". Add reviewed data or narrow the predeclared language cohort; "
              "do not relax speaker isolation."
        )

    report = {
        "status": "PASS",
        "dataset_id": dataset_id,
        "dataset_revision": dataset_revision,
        "license_metadata": "per-row licence values preserved from reviewed input export",
        "licenses_in_export": sorted({r["license"] for r in normalized}),
        "license_sources_in_export": sorted({r["license_source"] for r in normalized}),
        "operator_attestation_required": True,
        "operator_attestation_supplied": True,
        "source_split_policy": {
            "train": "publisher_train kept intact",
            "dev": f"{1-test_fraction:.2f} fraction of eligible publisher_valid speakers (hash partition)",
            "test": f"{test_fraction:.2f} fraction of eligible publisher_valid speakers (hash partition)",
            "warning": (
                "dev/test are derived from publisher_valid; they are not an "
                "official publisher test split"
            ),
        },
        "speaker_scope": speaker_scope,
        "seed": seed,
        "reference_field": reference_field,
        "languages": sorted(languages),
        "input_rows": len(normalized),
        "excluded_valid_rows_due_to_train_speaker_overlap": excluded_valid_rows,
        "train_valid_overlap_speaker_count": len(overlapping_speakers),
        "excluded_valid_speaker_count": len(overlapping_speakers),
        "rows_by_split": {k: len(v) for k, v in output.items()},
        "speakers_by_split": {k: len(v) for k, v in speaker_sets.items()},
        "speakers_by_language_and_split": language_speaker_counts,
        "speaker_intersections": {"train_dev": 0, "train_test": 0, "dev_test": 0},
        "audio_hashes_unique_across_all_output_splits": True,
        "raw_speaker_ids_written": False,
        "raw_source_row_ids_written": False,
        "pseudonymization": "HMAC-SHA256 using operator-held secret; key is not written",
    }
    return output, report


def write_outputs(
    output: dict[str, list[dict[str, Any]]],
    report: dict[str, Any],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in output.items():
        path = output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output_dir / "split_audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-id", default="ai4bharat/IndicVoices")
    parser.add_argument("--dataset-revision", required=True,
                        help="Immutable HF dataset commit SHA, not main.")
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--test-fraction", type=float, default=0.5,
                        help="Fraction of eligible valid speakers assigned to derived test.")
    parser.add_argument("--speaker-scope", choices=("global", "language"), required=True,
                        help="Choose only after verifying whether speaker IDs are global or language-local.")
    parser.add_argument("--reference-field", required=True,
                        help="Exact transcript field verified from the accepted dataset schema.")
    parser.add_argument("--min-speakers-per-language", type=int, default=1)
    parser.add_argument("--speaker-hmac-env", default="SOVEREIGN_SPEAKER_HMAC_KEY",
                        help="Environment variable containing a private 32+ byte HMAC key.")
    parser.add_argument("--confirm-terms-and-provenance", action="store_true",
                        help="Operator attests access conditions, per-row licences, attribution and intended use were reviewed.")
    args = parser.parse_args()

    try:
        secret = os.environ.get(args.speaker_hmac_env)
        if not secret or len(secret.encode("utf-8")) < 32:
            raise ValueError(
                f"Set {args.speaker_hmac_env} to a private secret of at least 32 bytes"
            )
        rows = read_jsonl(Path(args.input_jsonl))
        output, report = prepare_rows(
            rows,
            dataset_id=args.dataset_id,
            dataset_revision=args.dataset_revision,
            seed=args.seed,
            test_fraction=args.test_fraction,
            speaker_scope=args.speaker_scope,
            reference_field=args.reference_field,
            license_attested=args.confirm_terms_and_provenance,
            min_speakers_per_language=args.min_speakers_per_language,
            speaker_hmac_key=secret.encode("utf-8"),
        )
        write_outputs(output, report, Path(args.output_dir))
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print(json.dumps({
        "status": report["status"],
        "output_dir": args.output_dir,
        "rows_by_split": report["rows_by_split"],
        "speakers_by_split": report["speakers_by_split"],
        "excluded_valid_rows_due_to_train_speaker_overlap":
            report["excluded_valid_rows_due_to_train_speaker_overlap"],
        "warning": report["source_split_policy"]["warning"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
