#!/usr/bin/env python3
"""Build a private TinyASR bundle from CV28 Assamese/Odia TRAIN plus FLEURS Bengali replay.

The Common Voice input is the output of extract_common_voice_mdc.py. Only its
common_voice_28_train.jsonl and common_voice_28_dev.jsonl are read. The FLEURS
input must be a prepare_fleurs_tinyasr_bundle.py output; only Bengali train and
dev manifests are read. No data is downloaded or uploaded by this helper.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

CV_RELEASE = "cv-corpus-28.0-2026-12-04"
CV_DATASET_IDS = {
    "as": "cmxnuhwcn006w07o0jhw371t0",
    "or": "cmxnvg4oh00a707o0x782atby",
}
FLEURS_ID = "google/fleurs"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
FLEURS_LANG = "bn"
LANGUAGE_NAMES = {"as": "assamese", "bn": "bengali", "or": "odia"}
TRAIN_EOU = '"'
MIX_WEIGHTS = {"as": 1.0, "bn": 1.0, "or": 2.0}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected JSON object")
            rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_inside(root: Path, relative_or_absolute: str, *, base: Path | None = None) -> Path:
    candidate = Path(relative_or_absolute)
    if not candidate.is_absolute():
        candidate = (base or root) / candidate
    resolved = candidate.resolve(strict=True)
    allowed_root = root.resolve(strict=True)
    if resolved != allowed_root and allowed_root not in resolved.parents:
        raise ValueError("audio path escapes the authorized dataset root")
    if not resolved.is_file():
        raise ValueError("audio path is not a regular file")
    return resolved


def ensure_eou(value: str) -> str:
    text = " ".join(str(value).split())
    if not text:
        raise ValueError("empty transcript")
    return text if text.endswith(TRAIN_EOU) else text + TRAIN_EOU


def private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        path.chmod(0o700)
    except OSError:
        pass


def write_private_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    private_dir(path.parent)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    try:
        temporary.chmod(0o600)
    except OSError:
        pass
    temporary.replace(path)


def _select(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    if limit < 1:
        raise ValueError("per-language row limits must be positive")
    return sorted(
        rows,
        key=lambda row: hashlib.sha256(
            ("sovereign-cv28-tinyasr-v1|" + str(row["audio_sha256"])).encode()
        ).hexdigest(),
    )[:limit]


def _cv_source_rows(cv_root: Path, *, split: str) -> dict[str, list[dict[str, Any]]]:
    if split not in {"train", "dev"}:
        raise ValueError("only internal train/dev manifests are permitted")
    report = read_json(cv_root / "extraction_report.json")
    if report.get("release") != CV_RELEASE or report.get("license") != "CC0-1.0":
        raise ValueError("Common Voice release/license does not match the pinned CV28 contract")
    if report.get("raw_client_ids_or_demographics_persisted") is not False:
        raise ValueError("Common Voice privacy report is missing or failed")
    if report.get("source_dev_or_test_read") is not False:
        raise ValueError("Common Voice source DEV/TEST must not be read")
    rows = read_jsonl(cv_root / "manifests" / f"common_voice_28_{split}.jsonl")
    grouped = {language: [] for language in CV_DATASET_IDS}
    for index, row in enumerate(rows, 1):
        language = str(row.get("lang") or "").lower()
        if language not in CV_DATASET_IDS:
            raise ValueError(f"Common Voice {split} row {index}: unexpected language {language!r}")
        if row.get("source_split") != "train" or row.get("split") != split:
            raise ValueError(f"Common Voice {split} row {index}: source/internal split mismatch")
        if row.get("source_release") != CV_RELEASE:
            raise ValueError(f"Common Voice {split} row {index}: wrong release")
        if row.get("source_dataset_id") != CV_DATASET_IDS[language]:
            raise ValueError(f"Common Voice {split} row {index}: wrong locale dataset ID")
        if row.get("source_license") != "CC0-1.0":
            raise ValueError(f"Common Voice {split} row {index}: license is not CC0-1.0")
        speaker = str(row.get("speaker_group_hmac") or "").lower()
        digest = str(row.get("audio_sha256") or "").lower()
        if len(speaker) != 64 or any(c not in "0123456789abcdef" for c in speaker):
            raise ValueError(f"Common Voice {split} row {index}: invalid opaque speaker HMAC")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Common Voice {split} row {index}: invalid audio SHA-256")
        audio_path = resolve_inside(cv_root, str(row.get("audio_filepath") or ""))
        if sha256_file(audio_path) != digest:
            raise ValueError(f"Common Voice {split} row {index}: audio SHA-256 mismatch")
        text = str(row.get("text") or "").strip()
        if not text:
            raise ValueError(f"Common Voice {split} row {index}: empty transcript")
        duration = float(row.get("duration") or 0.0)
        if not 0.2 <= duration <= 30.0:
            raise ValueError(f"Common Voice {split} row {index}: invalid duration")
        grouped[language].append({
            "audio_path": audio_path,
            "audio_sha256": digest,
            "duration": duration,
            "text": text,
            "speaker_hmac": speaker,
            "dataset_id": CV_DATASET_IDS[language],
            "dataset_revision": CV_RELEASE,
            "license": "CC0-1.0",
            "source_split": "train",
        })
    for language, items in grouped.items():
        if not items:
            raise ValueError(f"Common Voice {split} is missing language {language}")
    return grouped


def _fleurs_bengali_rows(fleurs_root: Path, *, split: str) -> list[dict[str, Any]]:
    if split not in {"train", "dev"}:
        raise ValueError("only Bengali train/dev FLEURS manifests are permitted")
    summary = read_json(fleurs_root / "bundle_summary.json")
    if summary.get("dataset") != FLEURS_ID or summary.get("revision") != FLEURS_REVISION:
        raise ValueError("FLEURS bundle is not the pinned public revision")
    if summary.get("license") != "CC-BY-4.0":
        raise ValueError("FLEURS bundle license does not match the pinned contract")
    if summary.get("publisher_test_split_accessed") is not False:
        raise ValueError("FLEURS publisher TEST must remain inaccessible")
    if summary.get("publisher_test_audio_or_text_materialized") is not False:
        raise ValueError("FLEURS publisher TEST materialization is prohibited")
    if summary.get("training_performed") is not False:
        raise ValueError("expected a data-preparation-only FLEURS bundle")
    tinyasr_root = fleurs_root / "tinyasr"
    filename = f"{'train' if split == 'train' else 'dev'}_bengali.jsonl"
    rows = read_jsonl(tinyasr_root / filename)
    if not rows:
        raise ValueError(f"FLEURS Bengali {split} manifest is empty")
    expected_source_split = "train" if split == "train" else "validation"
    output = []
    seen_hashes = set()
    for index, row in enumerate(rows, 1):
        if row.get("dataset_id") != FLEURS_ID or row.get("dataset_revision") != FLEURS_REVISION:
            raise ValueError(f"FLEURS Bengali {split} row {index}: wrong source revision")
        if row.get("lang") != FLEURS_LANG or row.get("source_split") != expected_source_split:
            raise ValueError(f"FLEURS Bengali {split} row {index}: language/split mismatch")
        if row.get("license") != "CC-BY-4.0":
            raise ValueError(f"FLEURS Bengali {split} row {index}: wrong license")
        audio_path = resolve_inside(fleurs_root, str(row.get("audio") or ""), base=tinyasr_root)
        digest = sha256_file(audio_path)
        if digest in seen_hashes:
            raise ValueError(f"FLEURS Bengali {split}: duplicate audio")
        seen_hashes.add(digest)
        duration = float(row.get("duration") or 0.0)
        if not 0.2 <= duration <= 30.0:
            raise ValueError(f"FLEURS Bengali {split} row {index}: invalid duration")
        output.append({
            "audio_path": audio_path,
            "audio_sha256": digest,
            "duration": duration,
            "text": str(row.get("text") or "").strip(),
            "dataset_id": FLEURS_ID,
            "dataset_revision": FLEURS_REVISION,
            "license": "CC-BY-4.0",
            "source_split": expected_source_split,
        })
    return output


def _tinyasr_row(source: dict[str, Any], *, language: str, manifest_dir: Path) -> dict[str, Any]:
    audio_path = Path(source["audio_path"]).resolve(strict=True)
    relative_audio = os.path.relpath(audio_path, manifest_dir.resolve()).replace(os.sep, "/")
    duration = float(source["duration"])
    digest = str(source["audio_sha256"])
    return {
        "audio": relative_audio,
        "text": ensure_eou(source["text"]),
        "duration": round(duration, 6),
        "id": f"{language}-{digest[:32]}",
        "lang": language,
        "samples": int(round(duration * 16000)),
        "dataset_id": source["dataset_id"],
        "dataset_revision": source["dataset_revision"],
        "license": source["license"],
        "source_split": source["source_split"],
    }


def prepare_bundle(
    *,
    common_voice_root: Path,
    fleurs_bundle: Path,
    output_dir: Path,
    cv_train_per_language: int = 512,
    cv_dev_per_language: int = 64,
) -> dict[str, Any]:
    cv_root = common_voice_root.expanduser().resolve(strict=True)
    fleurs_root = fleurs_bundle.expanduser().resolve(strict=True)
    output = output_dir.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("refusing to overwrite a non-empty TinyASR bundle output")
    if cv_train_per_language < 8 or cv_dev_per_language < 2:
        raise ValueError("CV caps must be at least 8 train and 2 dev rows per language")

    cv_train = _cv_source_rows(cv_root, split="train")
    cv_dev = _cv_source_rows(cv_root, split="dev")
    train_speakers = {
        row["speaker_hmac"] for items in cv_train.values() for row in items
    }
    dev_speakers = {
        row["speaker_hmac"] for items in cv_dev.values() for row in items
    }
    if train_speakers & dev_speakers:
        raise ValueError("Common Voice speaker HMAC leakage across internal TRAIN/DEV")

    fleurs_train = _fleurs_bengali_rows(fleurs_root, split="train")
    fleurs_dev = _fleurs_bengali_rows(fleurs_root, split="dev")
    used_hashes = {
        row["audio_sha256"]
        for group in list(cv_train.values()) + list(cv_dev.values())
        for row in group
    }
    if used_hashes & {
        row["audio_sha256"] for row in fleurs_train + fleurs_dev
    }:
        raise ValueError("duplicate audio bytes across Common Voice and FLEURS sources")

    output.mkdir(parents=True, exist_ok=True)
    tinyasr_dir = output / "tinyasr"
    text_dir = output / "tokenizer_text"
    private_dir(tinyasr_dir)
    private_dir(text_dir)
    counts: dict[str, dict[str, Any]] = {}
    cv_counts = {}
    for language in ("as", "or"):
        train_items = _select(cv_train[language], cv_train_per_language)
        dev_items = _select(cv_dev[language], cv_dev_per_language)
        if len(train_items) < 8 or len(dev_items) < 2:
            raise ValueError(f"Common Voice {language} does not meet minimum TRAIN/DEV sizes")
        cv_counts[language] = {"train": len(train_items), "dev": len(dev_items)}
        counts[language] = {"train": len(train_items), "dev": len(dev_items)}
        name = LANGUAGE_NAMES[language]
        train_rows = [_tinyasr_row(x, language=language, manifest_dir=tinyasr_dir) for x in train_items]
        dev_rows = [_tinyasr_row(x, language=language, manifest_dir=tinyasr_dir) for x in dev_items]
        write_private_jsonl(tinyasr_dir / f"train_{name}.jsonl", train_rows)
        write_private_jsonl(tinyasr_dir / f"dev_{name}.jsonl", dev_rows)
        with (text_dir / f"{name}.txt").open("x", encoding="utf-8") as handle:
            for row in train_rows:
                handle.write(row["text"] + "\n")
    train_rows = [_tinyasr_row(x, language="bn", manifest_dir=tinyasr_dir) for x in fleurs_train]
    dev_rows = [_tinyasr_row(x, language="bn", manifest_dir=tinyasr_dir) for x in fleurs_dev]
    write_private_jsonl(tinyasr_dir / "train_bengali.jsonl", train_rows)
    write_private_jsonl(tinyasr_dir / "dev_bengali.jsonl", dev_rows)
    with (text_dir / "bengali.txt").open("x", encoding="utf-8") as handle:
        for row in train_rows:
            handle.write(row["text"] + "\n")
    counts["bn"] = {"train": len(train_rows), "dev": len(dev_rows)}
    summary = {
        "status": "prepared",
        "purpose": "Odia-targeted TinyASR micro-adaptation with Assamese and Bengali replay",
        "common_voice_release": CV_RELEASE,
        "common_voice_locales": ["as", "or"],
        "common_voice_cv28_train_rows": cv_counts,
        "bengali_replay_source": FLEURS_ID,
        "bengali_replay_revision": FLEURS_REVISION,
        "bengali_replay_source_split": "train/validation only",
        "examples_by_language": counts,
        "training_mix_relative_weights": MIX_WEIGHTS,
        "training_examples_total": sum(x["train"] for x in counts.values()),
        "dev_examples_total": sum(x["dev"] for x in counts.values()),
        "common_voice_internal_speaker_overlap": 0,
        "common_voice_source_dev_test_read": False,
        "fleurs_publisher_test_accessed": False,
        "fleurs_publisher_test_materialized": False,
        "raw_client_ids_or_demographics_exported": False,
        "audio_uploaded_or_rehosted": False,
        "transcripts_uploaded": False,
        "training_performed": False,
        "promotion_eligible": False,
    }
    summary_path = output / "bundle_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        summary_path.chmod(0o600)
    except OSError:
        pass
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common-voice-root", type=Path, required=True)
    parser.add_argument("--fleurs-bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cv-train-per-language", type=int, default=512)
    parser.add_argument("--cv-dev-per-language", type=int, default=64)
    args = parser.parse_args()
    result = prepare_bundle(
        common_voice_root=args.common_voice_root,
        fleurs_bundle=args.fleurs_bundle,
        output_dir=args.output_dir,
        cv_train_per_language=args.cv_train_per_language,
        cv_dev_per_language=args.cv_dev_per_language,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
