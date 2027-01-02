#!/usr/bin/env python3
"""Create a deterministic, speaker-grouped DEV holdout from TRAIN-only JSONL.

Input and output contain transcripts, local paths and raw speaker IDs and must
remain on protected local storage. The summary exports aggregate counts only.
The same SOVEREIGN_SPEAKER_HMAC_KEY should be used later by the manifest auditor.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
from collections import defaultdict
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

from audit_indic_speech_manifest import (
    LANGUAGES,
    LANGUAGE_ALIASES,
    ManifestError,
    load_hmac_key,
    speaker_token,
)

def validate_paths(source: Path, output: Path, summary: Path) -> None:
    resolved = (source.resolve(), output.resolve(), summary.resolve())
    if len(set(resolved)) != 3:
        raise ManifestError("input, output and summary must be distinct files")
    for path in (output, summary):
        if path.is_symlink():
            raise ManifestError("output destinations must not be symbolic links")
    if source.exists():
        for path in (output, summary):
            if path.exists() and os.path.samefile(source, path):
                raise ManifestError("output destination refers to the input file")
    if output.exists() and summary.exists() and os.path.samefile(output, summary):
        raise ManifestError("output and summary destinations must be distinct files")

def parse_identity(row: dict[str, Any], line_number: int, key: bytes) -> tuple[str, str]:
    language_raw = str(row.get("language", "")).strip().lower()
    language = LANGUAGE_ALIASES.get(language_raw)
    if language not in LANGUAGES:
        raise ManifestError(f"line {line_number}: unsupported or missing target language")
    dataset_id = str(row.get("dataset_id", "")).strip()
    speaker_id = str(row.get("speaker_id", "")).strip()
    if not dataset_id or not speaker_id:
        raise ManifestError(f"line {line_number}: dataset_id and speaker_id are required")
    split = str(row.get("split", "")).strip().lower()
    if split == "test":
        raise ManifestError(f"line {line_number}: publisher TEST rows are forbidden")
    if split not in {"train", "training"}:
        raise ManifestError(f"line {line_number}: this builder accepts TRAIN rows only")
    namespace_raw = row.get("speaker_namespace")
    namespace = str(namespace_raw).strip() if namespace_raw is not None else dataset_id
    if not namespace:
        raise ManifestError(f"line {line_number}: speaker_namespace must be non-empty")
    token = speaker_token(key, dataset_id, language, speaker_id, namespace)
    return language, token

def holdout_score(key: bytes, language: str, speaker_token_value: str) -> str:
    message = f"SOVEREIGN-SPEAKER-DEV-HOLDOUT-v1\0{language}\0{speaker_token_value}".encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).hexdigest()

def build_holdout(input_path: Path, output_path: Path, summary_path: Path,
                  *, key: bytes, dev_fraction: float = 0.10) -> dict[str, Any]:
    if not math.isfinite(dev_fraction) or not 0.01 <= dev_fraction <= 0.40:
        raise ManifestError("dev_fraction must be between 0.01 and 0.40")
    validate_paths(input_path, output_path, summary_path)

    scores: dict[str, dict[str, str]] = {language: {} for language in LANGUAGES}
    source_rows = {language: 0 for language in LANGUAGES}
    with input_path.open("r", encoding="utf-8") as source:
        for line_number, raw in enumerate(source, start=1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ManifestError(f"line {line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ManifestError(f"line {line_number}: each JSONL row must be an object")
            language, token = parse_identity(row, line_number, key)
            scores[language].setdefault(token, holdout_score(key, language, token))
            source_rows[language] += 1

    missing = [language for language in LANGUAGES if not scores[language]]
    if missing:
        raise ManifestError("missing TRAIN language coverage: " + ", ".join(missing))
    dev_tokens: dict[str, set[str]] = {}
    for language in LANGUAGES:
        tokens = list(scores[language])
        if len(tokens) < 2:
            raise ManifestError(
                f"{language}: at least two distinct TRAIN speakers are required to create TRAIN and DEV"
            )
        dev_count = max(1, int(math.floor(len(tokens) * dev_fraction + 0.5)))
        dev_count = min(dev_count, len(tokens) - 1)
        ordered = sorted(tokens, key=lambda token: scores[language][token])
        dev_tokens[language] = set(ordered[:dev_count])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    staged_output = None
    staged_summary = None
    row_counts = {language: {"train": 0, "dev": 0} for language in LANGUAGES}
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=f".{output_path.name}.", suffix=".tmp", delete=False,
        ) as temp:
            staged_output = Path(temp.name)
        with input_path.open("r", encoding="utf-8") as source, staged_output.open("w", encoding="utf-8") as target:
            for line_number, raw in enumerate(source, start=1):
                if not raw.strip():
                    continue
                row = json.loads(raw)
                language, token = parse_identity(row, line_number, key)
                split = "dev" if token in dev_tokens[language] else "train"
                row["split"] = split
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
                row_counts[language][split] += 1

        languages = {}
        for language in LANGUAGES:
            dev_speakers = len(dev_tokens[language])
            train_speakers = len(scores[language]) - dev_speakers
            languages[language] = {
                "source_train_rows": source_rows[language],
                "distinct_speakers": len(scores[language]),
                "train_rows": row_counts[language]["train"],
                "dev_rows": row_counts[language]["dev"],
                "train_speakers": train_speakers,
                "dev_speakers": dev_speakers,
                "train_dev_speaker_overlap": 0,
            }
        summary = {
            "status": "passed",
            "method": "keyed HMAC-ranked deterministic holdout at whole-speaker granularity",
            "method_version": "SOVEREIGN-SPEAKER-DEV-HOLDOUT-v1",
            "dev_fraction_target": dev_fraction,
            "languages": languages,
            "publisher_test_rows_loaded": False,
            "raw_speaker_ids_or_hmac_values_emitted": False,
            "hmac_key_written": False,
            "output_contains_transcripts_local_paths_and_raw_speaker_ids": True,
            "notice": "Keep source and split manifests on protected local storage. Run audit_indic_speech_manifest.py next; do not upload row-level files to CI.",
        }
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=summary_path.parent,
            prefix=f".{summary_path.name}.", suffix=".tmp", delete=False,
        ) as temp:
            staged_summary = Path(temp.name)
            temp.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        os.replace(staged_output, output_path)
        staged_output = None
        os.replace(staged_summary, summary_path)
        staged_summary = None
        return summary
    finally:
        if staged_output is not None:
            staged_output.unlink(missing_ok=True)
        if staged_summary is not None:
            staged_summary.unlink(missing_ok=True)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Protected local TRAIN-only JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Protected local JSONL with deterministic train/dev assignment")
    parser.add_argument("--summary", type=Path, required=True, help="Aggregate counts only")
    parser.add_argument("--dev-fraction", type=float, default=0.10)
    parser.add_argument("--key-env", default="SOVEREIGN_SPEAKER_HMAC_KEY")
    args = parser.parse_args()
    try:
        result = build_holdout(
            args.input, args.output, args.summary,
            key=load_hmac_key(args.key_env),
            dev_fraction=args.dev_fraction,
        )
    except (OSError, ManifestError) as exc:
        print(f"SPLIT BUILD FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
