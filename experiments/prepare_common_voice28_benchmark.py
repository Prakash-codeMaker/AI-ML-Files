#!/usr/bin/env python3
"""Convert locally staged Common Voice 28 manifests into benchmark-only inputs.

Reads only staging_report.json plus train.jsonl and dev.jsonl. It never opens
test.jsonl, never downloads data, and does not copy audio or raw speaker IDs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

LOCALE_NAMES = {
    "as": "assamese",
    "bn": "bengali",
    "hi": "hindi",
    "or": "odia",
}
DATASET_VERSION = "cv-corpus-28.0-2026-12-04"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_no}: expected JSON object")
                rows.append(value)
    return rows


def convert(staging_root: Path, output_dir: Path) -> dict[str, Any]:
    root = staging_root.expanduser().resolve()
    report_path = root / "staging_report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing Common Voice staging report: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("status") != "PASS":
        raise ValueError("staging_report status must be PASS")
    if report.get("dataset_version") != DATASET_VERSION:
        raise ValueError(f"Expected {DATASET_VERSION}; found {report.get('dataset_version')!r}")
    if report.get("operator_confirmed_current_mcd_terms_and_restrictions") is not True:
        raise ValueError("operator terms confirmation is absent from staging report")

    manifests = root / "manifests"
    train_path, dev_path = manifests / "train.jsonl", manifests / "dev.jsonl"
    if not train_path.is_file() or not dev_path.is_file():
        raise FileNotFoundError("Expected manifests/train.jsonl and manifests/dev.jsonl")
    # Deliberately never read manifests/test.jsonl.
    train = read_jsonl(train_path)
    dev = read_jsonl(dev_path)
    if not train or not dev:
        raise ValueError("TRAIN and DEV manifests must both contain records")

    def canonical(rows: list[dict[str, Any]], expected_split: str):
        output = []
        for i, row in enumerate(rows, 1):
            if str(row.get("split") or "").lower() != expected_split:
                raise ValueError(f"{expected_split} row {i}: unexpected split")
            if row.get("terms_reviewed_by_operator") is not True:
                raise ValueError(f"{expected_split} row {i}: operator terms attestation missing")
            if row.get("license") != "CC0-1.0":
                raise ValueError(f"{expected_split} row {i}: unsupported licence {row.get('license')!r}")
            if row.get("license_status") != "operator_reviewed_cc0_and_dataset_restrictions":
                raise ValueError(f"{expected_split} row {i}: licence review status missing")
            locale = str(row.get("language") or "").lower()
            if locale not in LOCALE_NAMES:
                raise ValueError(f"{expected_split} row {i}: unsupported locale {locale!r}")
            for field in (
                "audio", "audio_sha256", "speaker_key_hmac_sha256", "text",
                "dataset_release_id", "dataset_version", "license_source",
            ):
                if not str(row.get(field) or "").strip():
                    raise ValueError(f"{expected_split} row {i}: missing {field}")
            if row["dataset_version"] != DATASET_VERSION:
                raise ValueError(f"{expected_split} row {i}: mixed dataset version")
            audio_path = (root / str(row["audio"])).resolve()
            if root != audio_path and root not in audio_path.parents:
                raise ValueError(f"{expected_split} row {i}: staged audio path escapes staging root")
            output.append({
                "audio_sha256": str(row["audio_sha256"]).lower(),
                "language": LOCALE_NAMES[locale],
                "audio_path": str(audio_path),
                "speaker_hmac": str(row["speaker_key_hmac_sha256"]).lower(),
                "transcript": str(row["text"]).strip(),
                "license": "CC0-1.0",
                "license_source": str(row["license_source"]),
                "dataset_id": str(row["dataset_release_id"]),
                "dataset_revision": DATASET_VERSION,
                "split": expected_split,
            })
        return output

    train_out = canonical(train, "train")
    dev_out = canonical(dev, "dev")
    train_speakers = sorted({row["speaker_hmac"] for row in train_out})
    if not train_speakers:
        raise ValueError("No TRAIN speaker keys found")
    if set(train_speakers) & {row["speaker_hmac"] for row in dev_out}:
        raise ValueError("TRAIN/DEV speaker overlap detected during conversion")
    for split, rows in (("train", train_out), ("dev", dev_out)):
        if {row["language"] for row in rows} != set(LOCALE_NAMES.values()):
            raise ValueError(f"{split} must contain all four target languages")

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = {
        "dev_manifest": output_dir / "dev.jsonl",
        "train_speaker_manifest": output_dir / "train_speakers.jsonl",
    }
    if any(path.exists() for path in targets.values()):
        raise FileExistsError("Refusing to overwrite an existing benchmark input file")
    with targets["dev_manifest"].open("w", encoding="utf-8") as handle:
        for row in dev_out:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with targets["train_speaker_manifest"].open("w", encoding="utf-8") as handle:
        for speaker in train_speakers:
            handle.write(json.dumps({"speaker_hmac": speaker, "split": "train"}) + "\n")

    return {
        "status": "prepared",
        "dataset_version": DATASET_VERSION,
        "dev_rows": len(dev_out),
        "train_speaker_clusters": len(train_speakers),
        "dev_speaker_clusters": len({row["speaker_hmac"] for row in dev_out}),
        "per_language_dev_rows": {
            language: sum(row["language"] == language for row in dev_out)
            for language in sorted(LOCALE_NAMES.values())
        },
        "dataset_release_ids": sorted({row["dataset_id"] for row in dev_out}),
        "terms_review_attested": True,
        "test_manifest_opened": False,
        "raw_speaker_ids_exported": False,
        "audio_copied": False,
        "outputs": {name: str(path) for name, path in targets.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = convert(args.staging_root, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
