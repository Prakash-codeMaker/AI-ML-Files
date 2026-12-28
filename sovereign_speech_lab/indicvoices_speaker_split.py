#!/usr/bin/env python3
"""Build speaker-disjoint IndicVoices manifests from a locally exported JSONL file.

The input is metadata/audio-file references only; this script does not download
IndicVoices, accept dataset terms, or infer missing speaker identities.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SPLIT_ALIASES = {"train": "train", "valid": "valid", "validation": "valid"}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each row must be a JSON object")
            rows.append(row)
    return rows


def stable_speaker_key(
    dataset_id: str,
    language: str,
    speaker_id: str,
    scope: str,
) -> str:
    if scope == "language":
        scope_value = f"{dataset_id}\0{language}\0{speaker_id}"
    elif scope == "global":
        scope_value = f"{dataset_id}\0{speaker_id}"
    else:
        raise ValueError("speaker scope must be 'global' or 'language'")
    return sha256_text(scope_value)


def stable_partition(
    dataset_id: str,
    speaker_key: str,
    seed: int,
    dev_fraction: float,
) -> str:
    digest = hashlib.sha256(
        f"{dataset_id}\0{seed}\0{speaker_key}".encode("utf-8")
    ).hexdigest()
    score = int(digest[:16], 16) / float(16**16)
    return "test" if score < dev_fraction else "dev"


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
    dev_fraction: float,
    speaker_scope: str,
    reference_field: str,
    license_attested: bool,
    min_speakers_per_language: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if not license_attested:
        raise ValueError(
            "Dataset access/terms and intended use must be reviewed by the operator "
            "before staging. Re-run with --confirm-terms-and-provenance only after "
            "that review; this flag records the operator's attestation."
        )
    if not 0.05 <= dev_fraction <= 0.95:
        raise ValueError("dev_fraction must be between 0.05 and 0.95")

    required = ("source_row_id", "source_split", "language", "speaker_id", "audio_sha256")
    seen_rows: set[str] = set()
    seen_audio: set[str] = set()
    normalized: list[dict[str, Any]] = []
    speakers_by_source_split: dict[str, set[str]] = {
        "train": set(),
        "valid": set(),
    }
    languages: set[str] = set()

    for index, original in enumerate(rows, 1):
        missing = [field for field in required if original.get(field) in (None, "")]
        if missing:
            raise ValueError(f"input row {index}: missing required fields {missing}")

        source_row_id = str(original["source_row_id"]).strip()
        if source_row_id in seen_rows:
            raise ValueError(
                f"duplicate source_row_id={source_row_id!r}; qualify IDs with "
                "language/config if they are only locally unique"
            )
        seen_rows.add(source_row_id)

        source_split = normalize_source_split(original["source_split"])
        language = str(original["language"]).strip().lower()
        speaker_id = str(original["speaker_id"]).strip()
        audio_hash = str(original["audio_sha256"]).strip().lower()

        if not language:
            raise ValueError(f"input row {index}: empty language")
        if not speaker_id:
            raise ValueError(f"input row {index}: empty speaker_id")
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
            dataset_id, language, speaker_id, speaker_scope
        )
        speakers_by_source_split[source_split].add(speaker_key)
        languages.add(language)

        normalized.append({
            "source_row_id": source_row_id,
            "source_split": source_split,
            "language": language,
            "speaker_key_sha256": speaker_key,
            "audio_sha256": audio_hash,
            "reference": str(transcript),
            "reference_field": reference_field,
            "audio_path": str(original.get("audio_path", "")).strip() or None,
            "duration_seconds": (
                float(original["duration_seconds"])
                if original.get("duration_seconds") not in (None, "")
                else None
            ),
            "scenario": (
                str(original.get("scenario")).strip()
                if original.get("scenario") not in (None, "")
                else None
            ),
        })

    if not speakers_by_source_split["train"]:
        raise ValueError("No source_split=train rows were supplied")
    if not speakers_by_source_split["valid"]:
        raise ValueError(
            "No source_split=valid rows were supplied. The IndicVoices card "
            "documents a 'valid' split; do not silently substitute another split."
        )

    # Keep the publisher's train split intact. Speakers found in both source
    # splits are removed from evaluation rather than allowing speaker leakage.
    train_speakers = speakers_by_source_split["train"]
    valid_speakers = speakers_by_source_split["valid"]
    overlapping_speakers = train_speakers & valid_speakers

    output: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "dev": [],
        "test": [],
    }
    excluded_valid_rows = 0
    excluded_valid_speakers = 0

    for row in normalized:
        speaker_key = row["speaker_key_sha256"]
        if row["source_split"] == "train":
            destination = "train"
        else:
            if speaker_key in overlapping_speakers:
                excluded_valid_rows += 1
                continue
            destination = stable_partition(
                dataset_id, speaker_key, seed, dev_fraction
            )

        record = {
            "record_id": sha256_text(
                f"{dataset_id}\0{dataset_revision}\0{row['source_row_id']}\0{row['audio_sha256']}"
            ),
            "dataset_id": dataset_id,
            "dataset_revision": dataset_revision,
            "language": row["language"],
            "audio_path": row["audio_path"],
            "audio_sha256": row["audio_sha256"],
            "reference": row["reference"],
            "reference_field": row["reference_field"],
            "speaker_key_sha256": row["speaker_key_sha256"],
            "split": destination,
            "source_split": row["source_split"],
            "split_derivation": (
                "publisher_train"
                if destination == "train"
                else "speaker_hash_partition_of_publisher_valid"
            ),
            "source_row_id": row["source_row_id"],
            "duration_seconds": row["duration_seconds"],
            "scenario": row["scenario"],
            "license": "CC-BY-4.0",
            "license_attestation": "operator_confirmed_access_terms_and_intended_use",
        }
        output[destination].append(record)

    # Ensure language coverage and speaker-level isolation before writing.
    speaker_sets: dict[str, set[str]] = {}
    language_speaker_counts: dict[str, dict[str, int]] = {}
    for split, split_rows in output.items():
        speaker_sets[split] = {r["speaker_key_sha256"] for r in split_rows}
        per_language: dict[str, set[str]] = defaultdict(set)
        for r in split_rows:
            per_language[r["language"]].add(r["speaker_key_sha256"])
        language_speaker_counts[split] = {
            language: len(per_language.get(language, set()))
            for language in sorted(languages)
        }

    if speaker_sets["train"] & speaker_sets["dev"]:
        raise RuntimeError("speaker leakage detected between train and dev")
    if speaker_sets["train"] & speaker_sets["test"]:
        raise RuntimeError("speaker leakage detected between train and test")
    if speaker_sets["dev"] & speaker_sets["test"]:
        raise RuntimeError("speaker leakage detected between dev and test")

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
            + ". Add more licensed rows, restrict the language set explicitly, "
              "or revise the predeclared split design; do not relax speaker isolation."
        )

    report = {
        "status": "PASS",
        "dataset_id": dataset_id,
        "dataset_revision": dataset_revision,
        "license_metadata": "CC-BY-4.0 (dataset card)",
        "operator_attestation_required": True,
        "operator_attestation_supplied": True,
        "source_split_policy": {
            "train": "publisher_train kept intact",
            "dev": f"{1-dev_fraction:.2f} fraction of eligible publisher_valid speakers (hash partition)",
            "test": f"{dev_fraction:.2f} fraction of eligible publisher_valid speakers (hash partition)",
            "warning": (
                "dev/test are derived from the publisher's valid split; they are not "
                "an official publisher test split"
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
        "speaker_intersections": {
            "train_dev": 0,
            "train_test": 0,
            "dev_test": 0,
        },
        "audio_hashes_unique_across_all_output_splits": True,
        "raw_speaker_ids_written": False,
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
                        help="Immutable HF dataset commit SHA, not 'main'.")
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--dev-fraction", type=float, default=0.5,
                        help="Fraction of eligible valid speakers assigned to derived test.")
    parser.add_argument("--speaker-scope", choices=("global", "language"), default="global",
                        help="Use language scope only if IDs are documented as language-local.")
    parser.add_argument("--reference-field", default="text",
                        help="Input transcript field; preserve a fixed choice across all arms.")
    parser.add_argument("--min-speakers-per-language", type=int, default=1)
    parser.add_argument("--confirm-terms-and-provenance", action="store_true",
                        help="Operator attests HF access conditions, CC-BY attribution and intended use were reviewed.")
    args = parser.parse_args()

    try:
        rows = read_jsonl(Path(args.input_jsonl))
        output, report = prepare_rows(
            rows,
            dataset_id=args.dataset_id,
            dataset_revision=args.dataset_revision,
            seed=args.seed,
            dev_fraction=args.dev_fraction,
            speaker_scope=args.speaker_scope,
            reference_field=args.reference_field,
            license_attested=args.confirm_terms_and_provenance,
            min_speakers_per_language=args.min_speakers_per_language,
        )
        write_outputs(output, report, Path(args.output_dir))
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    print(json.dumps({
        "status": report["status"],
        "output_dir": args.output_dir,
        "rows_by_split": report["rows_by_split"],
        "speakers_by_split": report["speakers_by_split"],
        "excluded_valid_rows_due_to_train_speaker_overlap": report[
            "excluded_valid_rows_due_to_train_speaker_overlap"
        ],
        "warning": report["source_split_policy"]["warning"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
