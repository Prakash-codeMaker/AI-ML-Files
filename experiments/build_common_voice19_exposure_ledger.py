#!/usr/bin/env python3
"""Build a private hash-only exclusion ledger for SOVEREIGN's consumed CV19 TEST sample.

This command does not score, train on, pseudo-label from, or tune on CV19 TEST.
It recreates only the exact deterministic 454-clip exposure sample, hashes the
original audio TAR members, and HMACs opaque contributor tokens for later
exclusion from Common Voice 28 TRAIN. Never upload or commit the output.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import os
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Callable

from huggingface_hub import hf_hub_download

DATASET_ID = "fsicoli/common_voice_19_0"
DATASET_REVISION = "590c8abec6cf7c8d06e650f1438e60332a796e11"
DEFAULT_SEED = 20261230
SPEAKER_TARGET_CAP_PER_LANGUAGE = 100
MAX_CLIPS_PER_SPEAKER = 2
LANGUAGES = {"as": "assamese", "bn": "bengali", "hi": "hindi", "or": "odia"}
EXPECTED_SAMPLE_COUNTS = {
    "as": (68, 36),
    "bn": (123, 100),
    "hi": (182, 100),
    "or": (81, 51),
}


def hmac_hex(secret: bytes, namespace: str, value: str) -> str:
    if len(secret) < 32:
        raise ValueError("HMAC secret must contain at least 32 bytes")
    return hmac.new(secret, (namespace + "\0" + value).encode("utf-8"), hashlib.sha256).hexdigest()


def stable_key(seed: int, language: str, value: str) -> str:
    return hashlib.sha256(f"{seed}:{language}:{value}".encode("utf-8")).hexdigest()


def select_balanced_rows(rows: list[dict[str, str]], language: str, *, seed: int = DEFAULT_SEED) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        speaker = str(row.get("client_id") or "").strip()
        filename = Path(str(row.get("path") or "")).name
        sentence = str(row.get("sentence") or "").strip()
        if speaker and filename and sentence:
            grouped[speaker].append({**row, "_filename": filename, "_speaker_id": speaker})
    target = min(SPEAKER_TARGET_CAP_PER_LANGUAGE, len(grouped))
    if target < 30:
        raise ValueError(f"{language}: only {target} speakers; expected at least 30")
    chosen = sorted(grouped, key=lambda speaker: stable_key(seed, language, "speaker:" + speaker))[:target]
    selected: list[dict[str, str]] = []
    for speaker in chosen:
        candidates = sorted(
            grouped[speaker],
            key=lambda row: stable_key(seed, language, "clip:" + row["_filename"]),
        )
        selected.extend(candidates[:MAX_CLIPS_PER_SPEAKER])
    if len({row["_filename"] for row in selected}) != len(selected):
        raise ValueError(f"{language}: duplicate clip filenames in deterministic sample")
    if len({row["_speaker_id"] for row in selected}) != target:
        raise ValueError(f"{language}: selected speaker count does not match target")
    return selected


def build_ledger(
    secret: bytes,
    output_path: Path,
    *,
    download_fn: Callable[..., str] = hf_hub_download,
    languages: dict[str, str] | None = None,
    expected_sample_counts: dict[str, tuple[int, int]] | None = EXPECTED_SAMPLE_COUNTS,
    seed: int = DEFAULT_SEED,
) -> dict:
    if len(secret) < 32:
        raise ValueError("HMAC secret must contain at least 32 bytes")
    selected_clip_hashes: set[str] = set()
    excluded_speaker_hmacs: set[str] = set()
    selected_clip_rows_total = 0
    counts: dict[str, dict] = {}
    for code, language in (languages or LANGUAGES).items():
        metadata_path = Path(download_fn(
            repo_id=DATASET_ID,
            filename=f"transcript/{code}/test.tsv",
            revision=DATASET_REVISION,
            repo_type="dataset",
            token=False,
        ))
        with metadata_path.open("r", encoding="utf-8", newline="") as handle:
            metadata_rows = list(csv.DictReader(handle, delimiter="\t"))
        selected = select_balanced_rows(metadata_rows, language, seed=seed)
        selected_speakers = len({row["_speaker_id"] for row in selected})
        expected = (expected_sample_counts or {}).get(code)
        if expected is not None and (len(selected), selected_speakers) != expected:
            raise RuntimeError(
                f"{language}: reconstructed CV19 TEST selection is "
                f"{len(selected)} clips/{selected_speakers} speakers; "
                f"expected {expected[0]} clips/{expected[1]} speakers"
            )
        selected_by_name = {row["_filename"]: row for row in selected}

        archive_path = Path(download_fn(
            repo_id=DATASET_ID,
            filename=f"audio/{code}/test/{code}_test_0.tar",
            revision=DATASET_REVISION,
            repo_type="dataset",
            token=False,
        ))
        found: set[str] = set()
        language_speakers: set[str] = set()
        selected_clip_rows_total += len(selected)
        with tarfile.open(archive_path, mode="r:") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                filename = Path(member.name).name
                row = selected_by_name.get(filename)
                if row is None:
                    continue
                source = archive.extractfile(member)
                if source is None:
                    raise RuntimeError(f"{language}: cannot read selected archive member")
                payload = source.read()
                if not payload:
                    raise RuntimeError(f"{language}: selected audio member is empty")
                selected_clip_hashes.add(hashlib.sha256(payload).hexdigest())
                speaker_hmac = hmac_hex(secret, "cv28-client-group", row["_speaker_id"])
                language_speakers.add(speaker_hmac)
                excluded_speaker_hmacs.add(speaker_hmac)
                found.add(filename)
        missing = set(selected_by_name) - found
        if missing:
            raise RuntimeError(f"{language}: {len(missing)} selected TEST audio members were not found")
        counts[code] = {
            "language": language,
            "selected_clips": len(found),
            "selected_speakers": len(language_speakers),
        }

    if not selected_clip_hashes or not excluded_speaker_hmacs:
        raise RuntimeError("Exposure ledger would be empty")
    ledger = {
        "schema_version": "1.0",
        "ledger_type": "sovereign_historical_exposure_exclusion",
        "dataset_id": DATASET_ID,
        "revision": DATASET_REVISION,
        "split": "test",
        "source_provenance": "unofficial Hugging Face mirror of Mozilla Common Voice 19.0",
        "selection": {
            "seed": seed,
            "speaker_target_cap_per_language": SPEAKER_TARGET_CAP_PER_LANGUAGE,
            "max_clips_per_speaker": MAX_CLIPS_PER_SPEAKER,
            "algorithm": "same deterministic SHA-256 selection as run_common_voice_speaker_test.py",
        },
        "selected_by_language": counts,
        "selected_clip_row_count": selected_clip_rows_total,
        "selected_unique_audio_hash_count": len(selected_clip_hashes),
        "excluded_speaker_count": len(excluded_speaker_hmacs),
        "selected_clip_sha256": sorted(selected_clip_hashes),
        "excluded_speaker_key_hmac_sha256": sorted(excluded_speaker_hmacs),
        "hmac_namespace": "cv28-client-group",
        "hmac_key_check": hmac_hex(secret, "ledger-key-check", "sovereign-cv19-exposure-v1"),
        "raw_client_ids_written": False,
        "raw_clip_filenames_written": False,
        "transcripts_written": False,
        "audio_written": False,
        "model_inference_performed": False,
        "training_or_tuning_performed": False,
        "purpose": "exclusion_only; never reuse this consumed TEST sample for evaluation or training",
    }
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(ledger, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    return {
        "status": "PASS",
        "output": str(output_path),
        "selected_clip_count": ledger["selected_clip_row_count"],
        "selected_unique_audio_hash_count": ledger["selected_unique_audio_hash_count"],
        "excluded_speaker_count": ledger["excluded_speaker_count"],
        "languages": counts,
        "raw_ids_transcripts_or_audio_written": False,
        "test_data_used_for_anything_other_than_exclusion": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speaker-hmac-env", default="SOVEREIGN_SPEAKER_HMAC_KEY")
    args = parser.parse_args()
    secret_text = os.environ.get(args.speaker_hmac_env, "")
    if len(secret_text.encode("utf-8")) < 32:
        parser.error(f"Set {args.speaker_hmac_env} to a private secret of at least 32 bytes")
    try:
        result = build_ledger(secret_text.encode("utf-8"), args.output)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
