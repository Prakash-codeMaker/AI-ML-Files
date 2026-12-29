#!/usr/bin/env python3
"""Prepare a speaker-disjoint Common Voice 28 Tamil pilot manifest.

Only train.tsv, dev.tsv, and other.tsv are read. test.tsv is deliberately never
opened. The client_id is used only as an opaque grouping key and is immediately
HMACed; this script never attempts to identify a contributor or write client_id
to an output file. For Common Voice, do not re-host or redistribute the source
audio and do not use it for voice cloning/identity inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import os
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

DATASET_ID_DEFAULT = "cmxnvx9ma00cr06mnmt6qopxz"
DATASET_REVISION_DEFAULT = "cv-corpus-28.0-2026-12-04"
DATASET_URL_DEFAULT = f"https://mozilladatacollective.com/datasets/{DATASET_ID_DEFAULT}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required Common Voice metadata file is missing: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"{path} has no TSV header")
        return [dict(row) for row in reader]


def opaque_speaker_hmac(client_id: str, key: bytes) -> str:
    value = client_id.strip()
    if not value:
        raise ValueError("client_id is empty")
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).hexdigest()


def safe_audio(root: Path, raw_path: str) -> tuple[Path, str]:
    value = raw_path.strip()
    if not value or "\\" in value:
        raise ValueError(f"Invalid Common Voice audio path: {raw_path!r}")
    relative = PurePosixPath(value)
    if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
        raise ValueError(f"Unsafe Common Voice audio path: {raw_path!r}")

    candidate = (root / Path(*relative.parts)).resolve()
    if root != candidate and root not in candidate.parents:
        raise ValueError(f"Audio path escapes corpus root: {raw_path!r}")
    if not candidate.is_file():
        # Some archives put the TSV at the corpus root but audio under clips/.
        candidate = (root / "clips" / Path(*relative.parts)).resolve()
    if root != candidate and root not in candidate.parents:
        raise ValueError(f"Audio path escapes corpus root: {raw_path!r}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Audio file referenced by TSV was not found: {raw_path!r}")
    return candidate, candidate.relative_to(root).as_posix()


def _votes_ok(row: dict[str, str], min_upvotes: int, max_downvotes: int) -> bool:
    try:
        up = int(row.get("up_votes") or 0)
        down = int(row.get("down_votes") or 0)
    except ValueError as exc:
        raise ValueError("Common Voice up_votes/down_votes must be integers") from exc
    return up >= min_upvotes and down <= max_downvotes


def _speaker_split(speaker_hmacs: set[str], dev_percent: float, seed: int) -> set[str]:
    if not 0.0 < dev_percent < 50.0:
        raise ValueError("--dev-percent must be greater than 0 and less than 50")
    if len(speaker_hmacs) < 2:
        raise ValueError("At least two distinct labelled speakers are required for a speaker-disjoint DEV split")
    ranked = sorted(
        speaker_hmacs,
        key=lambda value: hashlib.sha256(f"{seed}:{value}".encode("ascii")).hexdigest(),
    )
    dev_count = max(1, round(len(ranked) * dev_percent / 100.0))
    dev_count = min(dev_count, len(ranked) - 1)
    return set(ranked[:dev_count])


def prepare(
    corpus_root: Path,
    language: str,
    locale: str,
    dataset_id: str,
    dataset_revision: str,
    license_source: str,
    hmac_key: bytes,
    dev_percent: float = 10.0,
    seed: int = 29,
    min_upvotes: int = 1,
    max_downvotes: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    root = corpus_root.resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    for field, value in (("language", language), ("locale", locale), ("dataset_id", dataset_id),
                         ("dataset_revision", dataset_revision), ("license_source", license_source)):
        if not value.strip():
            raise ValueError(f"{field} must be non-empty")

    labelled_sources = [("train.tsv", "publisher_train"), ("dev.tsv", "publisher_dev")]
    labelled_rows: list[tuple[dict[str, str], str]] = []
    speakers: set[str] = set()
    publisher_train_speakers: set[str] = set()
    publisher_dev_speakers: set[str] = set()
    counts: Counter[str] = Counter()
    for filename, source_name in labelled_sources:
        rows = read_tsv(root / filename)
        for line_no, row in enumerate(rows, 2):
            client_id = str(row.get("client_id") or "").strip()
            raw_audio_path = str(row.get("path") or "").strip()
            transcript = str(row.get("sentence") or "").strip()
            if not client_id or not raw_audio_path:
                counts[f"{source_name}_missing_speaker_or_path"] += 1
                continue
            if not transcript or not _votes_ok(row, min_upvotes, max_downvotes):
                counts[f"{source_name}_quality_filtered"] += 1
                continue
            speaker = opaque_speaker_hmac(client_id, hmac_key)
            speakers.add(speaker)
            (publisher_train_speakers if source_name == "publisher_train" else publisher_dev_speakers).add(speaker)
            labelled_rows.append(({
                "speaker_hmac": speaker, "audio_path_raw": raw_audio_path,
                "transcript": transcript, "source_bucket": source_name,
                "source_line": line_no,
            }, source_name))
    # Preserve every publisher DEV speaker as held out. Add a deterministic\n    # sample of additional publisher TRAIN speakers to strengthen DEV without\n    # ever moving publisher DEV clips into the training pool.\n    eligible_train_speakers = publisher_train_speakers - publisher_dev_speakers\n    additional_dev_speakers = _speaker_split(eligible_train_speakers, dev_percent, seed)\n    dev_speakers = publisher_dev_speakers | additional_dev_speakers\n
    # Other is an unlabeled audio pool: sentence/transcript text is intentionally
    # not copied into any record or used for target generation.
    other_rows = read_tsv(root / "other.tsv")
    unlabelled_records: list[dict[str, str]] = []
    for line_no, row in enumerate(other_rows, 2):
        client_id = str(row.get("client_id") or "").strip()
        raw_audio_path = str(row.get("path") or "").strip()
        if not client_id or not raw_audio_path:
            counts["other_missing_speaker_or_path"] += 1
            continue
        speaker = opaque_speaker_hmac(client_id, hmac_key)
        if speaker in dev_speakers:
            counts["other_dev_speakers_excluded"] += 1
            continue
        unlabelled_records.append({
            "speaker_hmac": speaker, "audio_path_raw": raw_audio_path,
            "source_bucket": "other_unlabelled", "source_line": line_no,
        })

    # Materialize audio metadata only after the speaker split is fixed.
    by_audio: dict[str, dict[str, Any]] = {}

    def add_record(record: dict[str, Any], split: str) -> None:
        audio_path, relative_path = safe_audio(root, str(record["audio_path_raw"]))
        digest = sha256_file(audio_path)
        row = {
            "audio_sha256": digest, "language": language, "split": split,
            "speaker_hmac": record["speaker_hmac"],
            "license": "CC0-1.0", "license_source": license_source,
            "dataset_id": dataset_id, "dataset_revision": dataset_revision,
            "audio_path": relative_path, "source_bucket": record["source_bucket"],
        }
        if "transcript" in record:
            row["transcript"] = record["transcript"]
        previous = by_audio.get(digest)
        if previous is None:
            by_audio[digest] = row
            return
        if previous["speaker_hmac"] != row["speaker_hmac"] or previous["split"] != row["split"]:
            raise ValueError(f"Duplicate audio hash crosses speaker/split boundaries: {digest}")
        old_text, new_text = previous.get("transcript"), row.get("transcript")
        if old_text and new_text and old_text != new_text:
            raise ValueError(f"Duplicate audio has conflicting validated transcripts: {digest}")
        # Prefer a validated transcript if an audio file appears in both the
        # labelled and other buckets.
        if not old_text and new_text:
            row["source_bucket"] = f"{row['source_bucket']}+validated"
            by_audio[digest] = row
        counts["duplicate_audio_collapsed"] += 1

    for record, _source in labelled_rows:
        split = "dev" if record["speaker_hmac"] in dev_speakers else "train"
        add_record(record, split)
    for record in unlabelled_records:
        # DEV speakers were excluded while reading other.tsv. Every remaining
        # unlabeled clip is assigned to TRAIN, including speakers absent from
        # the labelled publisher train/dev buckets.
        add_record(record, "train")

    manifest = sorted(by_audio.values(), key=lambda row: (row["split"], row["language"], row["audio_sha256"]))
    train_rows = [row for row in manifest if row["split"] == "train"]
    dev_rows = [row for row in manifest if row["split"] == "dev"]
    train_speakers_out = {row["speaker_hmac"] for row in train_rows}
    dev_speakers_out = {row["speaker_hmac"] for row in dev_rows}
    overlap = train_speakers_out & dev_speakers_out
    if overlap:
        raise RuntimeError(f"Internal error: {len(overlap)} speaker HMACs cross TRAIN/DEV")
    if not any("transcript" in row for row in train_rows):
        raise ValueError("No validated TRAIN transcripts remain after speaker split")
    if not any("transcript" not in row for row in train_rows):
        raise ValueError("No unlabeled TRAIN clips remain in other.tsv; S1/S2 cannot be compared")
    if not dev_rows or not all("transcript" in row for row in dev_rows):
        raise ValueError("DEV must contain only labelled recordings from speaker-held-out groups")

    stats = {
        "status": "prepared", "dataset": "Mozilla Common Voice Scripted Speech 28.0",
        "dataset_id": dataset_id, "dataset_revision": dataset_revision,
        "language": language, "locale": locale, "license": "CC0-1.0",
        "license_source": license_source, "train_rows": len(train_rows), "dev_rows": len(dev_rows),
        "train_speakers": len(train_speakers_out), "dev_speakers": len(dev_speakers_out),
        "train_ground_truth_rows": sum("transcript" in row for row in train_rows),
        "train_unlabelled_rows_for_teacher_targets": sum("transcript" not in row for row in train_rows),
        "train_dev_speaker_overlap": 0, "publisher_dev_speakers_heldout": len(publisher_dev_speakers),\n        "additional_train_speakers_heldout": len(additional_dev_speakers), "test_tsv_opened": False,
        "other_sentence_text_used": False, "raw_client_ids_exported": False,
        "source_counts_and_filters": dict(counts),
        "speaker_split": {"method": "stable SHA-256 ordering of private HMAC speaker keys",
                          "dev_percent_target": dev_percent, "seed": seed,
                          "min_upvotes": min_upvotes, "max_downvotes": max_downvotes},
        "terms_guardrails": ["CC0-1.0", "Do not attempt to identify contributors",
                             "Do not clone or imitate speaker voices", "Do not re-host or re-share the source dataset"],
    }
    return manifest, stats


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare speaker-disjoint Common Voice 28 Tamil train/dev manifests.")
    parser.add_argument("--corpus-root", type=Path, required=True,
                        help="Extracted CV28 Tamil directory containing train.tsv, dev.tsv, other.tsv and clips/.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--language", default="Tamil")
    parser.add_argument("--locale", default="ta")
    parser.add_argument("--dataset-id", default=DATASET_ID_DEFAULT)
    parser.add_argument("--dataset-revision", default=DATASET_REVISION_DEFAULT)
    parser.add_argument("--license-source", default=DATASET_URL_DEFAULT)
    parser.add_argument("--hmac-key-env", default="SOVEREIGN_SPEAKER_HMAC_KEY")
    parser.add_argument("--dev-percent", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--min-upvotes", type=int, default=1)
    parser.add_argument("--max-downvotes", type=int, default=0)
    args = parser.parse_args()
    secret = os.environ.get(args.hmac_key_env, "")
    if len(secret.encode("utf-8")) < 32:
        raise SystemExit(f"Environment variable {args.hmac_key_env} must contain at least 32 UTF-8 bytes; never put the key in a file or command line")
    manifest, stats = prepare(
        args.corpus_root, args.language, args.locale, args.dataset_id,
        args.dataset_revision, args.license_source, secret.encode("utf-8"),
        args.dev_percent, args.seed, args.min_upvotes, args.max_downvotes,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "canonical_manifest.jsonl", manifest)
    (args.out_dir / "inventory.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
