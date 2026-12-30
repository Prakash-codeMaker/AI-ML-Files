#!/usr/bin/env python3
"""Read-only Common Voice 19 test-split preflight for SOVEREIGN.

The dataset mirror's legacy loader schema is stale relative to its TSV files,
so this script reads only the pinned test TSV and the corresponding test TAR
for each target language directly. No transcripts or speaker IDs are written
to output. No model inference or training is performed.
"""
from __future__ import annotations

import csv
import json
import tarfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import hf_hub_download

DATASET_ID = "fsicoli/common_voice_19_0"
DATASET_REVISION = "590c8abec6cf7c8d06e650f1438e60332a796e11"
LANGUAGES = ("as", "bn", "hi", "or")
MIN_UNIQUE_SPEAKERS = 8


def load_metadata(language: str) -> dict[str, dict[str, str]]:
    path = Path(hf_hub_download(
        repo_id=DATASET_ID,
        filename=f"transcript/{language}/test.tsv",
        revision=DATASET_REVISION,
        repo_type="dataset",
        token=False,
    ))
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        filename = Path(str(row.get("path") or "")).name
        if not filename:
            continue
        result[filename] = {
            "client_id": str(row.get("client_id") or "").strip(),
            "sentence": str(row.get("sentence") or "").strip(),
        }
    if not result:
        raise RuntimeError(f"{language}: test TSV contained no usable rows")
    return result


def inspect_test_archive(language: str, metadata: dict[str, dict[str, str]]) -> dict[str, int]:
    path = Path(hf_hub_download(
        repo_id=DATASET_ID,
        filename=f"audio/{language}/test/{language}_test_0.tar",
        revision=DATASET_REVISION,
        repo_type="dataset",
        token=False,
    ))
    seen = set()
    speakers = Counter()
    matched = 0
    bytes_total = 0
    with tarfile.open(path, mode="r:") as archive:
        for member in archive:
            if not member.isfile():
                continue
            name = Path(member.name).name
            row = metadata.get(name)
            if row is None:
                continue
            if not row["sentence"] or not row["client_id"]:
                raise RuntimeError(f"{language}: missing reference or speaker ID for {name}")
            seen.add(name)
            speakers[row["client_id"]] += 1
            matched += 1
            bytes_total += member.size

    if matched < 32:
        raise RuntimeError(
            f"{language}: only {matched} TSV rows matched audio files; expected at least 32"
        )
    if len(speakers) < MIN_UNIQUE_SPEAKERS:
        raise RuntimeError(
            f"{language}: only {len(speakers)} speakers in matched test audio; "
            f"expected at least {MIN_UNIQUE_SPEAKERS}"
        )
    if matched != len(metadata):
        raise RuntimeError(
            f"{language}: TSV rows ({len(metadata)}) and matched audio files ({matched}) differ"
        )
    return {
        "test_rows": len(metadata),
        "matched_audio_members": matched,
        "unique_speakers": len(speakers),
        "max_clips_from_one_speaker": max(speakers.values()),
        "audio_payload_bytes": bytes_total,
    }


def main() -> int:
    output = {
        "status": "completed",
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": "cc0-1.0",
        "provenance": "unofficial Hugging Face mirror of Mozilla Common Voice 19.0",
        "split": "test",
        "languages": {},
        "limitations": [
            "This is a data-access preflight only; it is not an ASR benchmark.",
            "Common Voice is prompted/read speech, not spontaneous conversation.",
            "Possible overlap between this public corpus and ASR model training data is unknown.",
            "The mirror's legacy loader schema is inconsistent with TSV columns; preflight reads the pinned TSV and matching audio TAR directly.",
            "The dataset source is an unofficial mirror; provenance and split mapping must be reviewed before formal benchmark claims.",
        ],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    for language in LANGUAGES:
        metadata = load_metadata(language)
        output["languages"][language] = inspect_test_archive(language, metadata)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
