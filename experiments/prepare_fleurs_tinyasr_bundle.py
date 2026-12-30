#!/usr/bin/env python3
"""Prepare a four-language, public FLEURS read-speech bundle for TinyASR Micro-v0.

This is a data-preparation gate only. It never opens publisher TEST, never uses
IndicVoices, never fabricates speaker IDs, and never launches model training.
The source materializer enforces the project's pinned hash-based exposure ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from prepare_fleurs14_manifest import materialize

LANGUAGES = ("assamese", "bengali", "hindi", "odia")
LANG_CODES = {"assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or"}
DATASET_ID = "google/fleurs"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LICENSE = "CC-BY-4.0"
EOU = '"'


def ensure_eou(text: str) -> str:
    """Collapse whitespace and append the TinyASR v5 EOU symbol exactly once."""
    value = " ".join(str(text).split())
    if not value:
        raise ValueError("FLEURS transcript is empty after whitespace normalization")
    return value if value.endswith(EOU) else value + EOU


def make_tinyasr_row(source: dict[str, Any], *, manifest_dir: Path, expected_split: str) -> dict[str, Any]:
    """Convert one already-materialized FLEURS row to the upstream JSONL contract."""
    if expected_split not in {"train", "validation"}:
        raise ValueError("Only FLEURS train and validation rows are permitted")
    if source.get("dataset") != DATASET_ID or source.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("Source row has the wrong immutable dataset revision")
    if source.get("license", "").lower().replace("_", "-") != "cc-by-4.0":
        raise ValueError("Source row does not declare CC BY 4.0")
    if source.get("source_split") != expected_split:
        raise ValueError("Source row crossed the expected FLEURS split boundary")
    language = str(source.get("lang") or "")
    if language not in set(LANG_CODES.values()):
        raise ValueError(f"Unexpected target language code: {language!r}")
    audio_path = Path(str(source.get("audio_filepath") or "")).resolve()
    if not audio_path.is_file():
        raise FileNotFoundError("Materialized FLEURS audio file is missing")
    relative_audio = os.path.relpath(audio_path, manifest_dir.resolve()).replace(os.sep, "/")
    if Path(manifest_dir, relative_audio).resolve() != audio_path:
        raise ValueError("TinyASR audio path does not resolve to the materialized source file")
    duration = float(source.get("duration") or 0.0)
    if not 0.2 <= duration <= 30.0:
        raise ValueError("Invalid FLEURS clip duration")
    text = ensure_eou(str(source.get("text") or ""))
    audio_hash = str(source.get("audio_sha256") or "").lower()
    if len(audio_hash) != 64 or any(ch not in "0123456789abcdef" for ch in audio_hash):
        raise ValueError("Source row is missing a valid staged-audio SHA-256")
    # FLEURS' numeric row IDs are not unique within a language split. Lhotse
    # requires unique cut IDs; derive a deterministic pseudonymous cut ID from
    # exact staged audio identity instead of forwarding the publisher row ID.
    cut_id = f"{language}-{audio_hash[:32]}"
    return {
        "audio": relative_audio,
        "text": text,
        "duration": round(duration, 6),
        "id": cut_id,
        "lang": language,
        "samples": int(round(duration * 16000)),
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "license": LICENSE,
        "source_split": expected_split,
    }


def assert_source_split_disjoint(train_rows: list[dict[str, Any]], dev_rows: list[dict[str, Any]], language: str) -> None:
    """Fail if exact source bytes, canonical waveforms, or staged WAVs cross TRAIN/DEV."""
    for field in ("audio_sha256", "source_audio_sha256", "source_waveform_sha256"):
        train_hashes = {str(row.get(field) or "") for row in train_rows}
        dev_hashes = {str(row.get(field) or "") for row in dev_rows}
        train_hashes.discard("")
        dev_hashes.discard("")
        overlap = train_hashes & dev_hashes
        if overlap:
            raise ValueError(f"{language}: TRAIN/DEV overlap detected in {field}")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def prepare_bundle(
    *,
    output_dir: Path,
    exclusion_ledger: Path,
    train_per_language: int = 512,
    dev_per_language: int = 128,
) -> dict[str, Any]:
    if not 1 <= train_per_language <= 10000 or not 1 <= dev_per_language <= 10000:
        raise ValueError("Per-language sample counts must be between 1 and 10,000")
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    staging = output_dir / "staged"
    materialized: dict[str, dict[str, Any]] = {}
    for split, limit in (("train", train_per_language), ("validation", dev_per_language)):
        materialized[split] = materialize(
            split=split,
            max_examples_per_language=limit,
            output_root=staging,
            exclusion_ledger_path=exclusion_ledger,
            languages=tuple(LANG_CODES.values()),
        )

    tinyasr_dir = output_dir / "tinyasr"
    tokenizer_text_dir = output_dir / "tokenizer_text"
    tinyasr_dir.mkdir()
    tokenizer_text_dir.mkdir()
    language_summary: dict[str, Any] = {}

    for language in LANGUAGES:
        lang_code = LANG_CODES[language]
        train_source = staging / "manifests" / "train" / f"{lang_code}.jsonl"
        dev_source = staging / "manifests" / "validation" / f"{lang_code}.jsonl"
        train_rows = read_jsonl(train_source)
        dev_rows = read_jsonl(dev_source)
        train_manifest = tinyasr_dir / f"train_{language}.jsonl"
        dev_manifest = tinyasr_dir / f"dev_{language}.jsonl"
        tokenizer_text = tokenizer_text_dir / f"{language}.txt"

        train_targets: list[dict[str, Any]] = []
        dev_targets: list[dict[str, Any]] = []
        with train_manifest.open("x", encoding="utf-8") as handle:
            for row in train_rows:
                target = make_tinyasr_row(row, manifest_dir=train_manifest.parent, expected_split="train")
                handle.write(json.dumps(target, ensure_ascii=False) + "\n")
                train_targets.append(target)
        with dev_manifest.open("x", encoding="utf-8") as handle:
            for row in dev_rows:
                target = make_tinyasr_row(row, manifest_dir=dev_manifest.parent, expected_split="validation")
                handle.write(json.dumps(target, ensure_ascii=False) + "\n")
                dev_targets.append(target)
        with tokenizer_text.open("x", encoding="utf-8") as handle:
            for row in train_targets:
                # Use human-gold TRAIN only. DEV is deliberately excluded.
                handle.write(row["text"] + "\n")

        assert_source_split_disjoint(train_rows, dev_rows, language)
        if len(train_targets) != train_per_language or len(dev_targets) != dev_per_language:
            raise ValueError(f"{language}: materialized sample count did not meet the request")
        language_summary[language] = {
            "language_code": lang_code,
            "train_examples": len(train_targets),
            "dev_examples": len(dev_targets),
            "train_audio_hours": round(sum(x["duration"] for x in train_targets) / 3600.0, 6),
            "dev_audio_hours": round(sum(x["duration"] for x in dev_targets) / 3600.0, 6),
            "tokenizer_text_lines": len(train_targets),
        }

    ledger_sha = hashlib.sha256(exclusion_ledger.read_bytes()).hexdigest()
    summary = {
        "status": "prepared",
        "purpose": "TinyASR Micro-v0 FLEURS read-speech data bundle; preparation only",
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": LICENSE,
        "attribution": "Google FLEURS, CC BY 4.0; retain dataset attribution",
        "languages": language_summary,
        "train_examples": sum(x["train_examples"] for x in language_summary.values()),
        "dev_examples": sum(x["dev_examples"] for x in language_summary.values()),
        "exclusion_ledger_sha256": ledger_sha,
        "historical_validation_and_test_exposures_excluded": True,
        "publisher_test_split_accessed": False,
        "publisher_test_audio_or_text_materialized": False,
        "speaker_metadata": "not exposed in this FLEURS row schema; do not fabricate speaker IDs",
        "split_separation": "FLEURS publisher documentation states train speakers differ from dev/test; no row-level speaker-HMAC audit is possible from this schema",
        "source_audio_exported_to_summary": False,
        "transcripts_exported_to_summary": False,
        "training_performed": False,
        "natural_speech_claim": False,
        "limitations": [
            "Read-speech only; not conversational or extempore training evidence.",
            "FLEURS does not expose usable row-level speaker IDs in this schema.",
            "This starter bundle does not replace a larger natural-speech corpus.",
        ],
    }
    (output_dir / "bundle_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--exclusion-ledger",
        type=Path,
        default=Path(__file__).with_name("fleurs14_exclusion_ledger_2026-12-29.json"),
    )
    parser.add_argument("--train-per-language", type=int, default=512)
    parser.add_argument("--dev-per-language", type=int, default=128)
    args = parser.parse_args()
    result = prepare_bundle(
        output_dir=args.output_dir,
        exclusion_ledger=args.exclusion_ledger,
        train_per_language=args.train_per_language,
        dev_per_language=args.dev_per_language,
    )
    print(json.dumps({
        "status": result["status"],
        "dataset": result["dataset"],
        "revision": result["revision"],
        "train_examples": result["train_examples"],
        "dev_examples": result["dev_examples"],
        "per_language": {
            k: {"train": v["train_examples"], "dev": v["dev_examples"]}
            for k, v in result["languages"].items()
        },
        "publisher_test_split_accessed": result["publisher_test_split_accessed"],
        "training_performed": result["training_performed"],
        "exclusion_ledger_sha256": result["exclusion_ledger_sha256"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
