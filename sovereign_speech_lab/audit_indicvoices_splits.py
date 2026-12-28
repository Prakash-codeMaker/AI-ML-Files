#!/usr/bin/env python3
"""Independent audit for train/dev/test IndicVoices split manifests."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def read_jsonl(path: Path):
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


def audit_split_dir(directory: Path):
    expected = ("train", "dev", "test")
    loaded = {split: read_jsonl(directory / f"{split}.jsonl") for split in expected}
    speaker_sets = {}
    audio_sets = {}
    record_ids = set()
    source_rows = set()
    languages = sorted({
        str(row.get("language", "")).lower()
        for rows in loaded.values() for row in rows
    })
    by_language = defaultdict(lambda: defaultdict(lambda: {"rows": 0, "speakers": set()}))

    for split, rows in loaded.items():
        speakers = set()
        audio_hashes = set()
        for index, row in enumerate(rows, 1):
            for field in ("record_id", "source_row_key_hmac_sha256", "language",
                          "speaker_key_hmac_sha256", "audio_sha256", "split",
                          "license", "license_source"):
                if row.get(field) in (None, ""):
                    raise ValueError(f"{split}.jsonl row {index}: missing {field}")
            if row["split"] != split:
                raise ValueError(
                    f"{split}.jsonl row {index}: row.split={row['split']!r}"
                )
            if not SHA256_RE.fullmatch(str(row["record_id"])):
                raise ValueError(f"{split}.jsonl row {index}: invalid record_id HMAC")
            if not SHA256_RE.fullmatch(str(row["source_row_key_hmac_sha256"])):
                raise ValueError(f"{split}.jsonl row {index}: invalid source-row HMAC")
            if not SHA256_RE.fullmatch(str(row["speaker_key_hmac_sha256"])):
                raise ValueError(f"{split}.jsonl row {index}: invalid speaker hash")
            if not SHA256_RE.fullmatch(str(row["audio_sha256"])):
                raise ValueError(f"{split}.jsonl row {index}: invalid audio hash")
            if row.get("speaker_id") is not None or row.get("source_row_id") is not None:
                raise ValueError(
                    f"{split}.jsonl row {index}: raw speaker/source IDs must not be exported"
                )
            expected_source = "train" if split == "train" else "valid"
            if row.get("source_split") != expected_source:
                raise ValueError(
                    f"{split}.jsonl row {index}: expected source_split={expected_source!r}"
                )
            record_id = str(row["record_id"])
            source_row_id = str(row["source_row_key_hmac_sha256"])
            if record_id in record_ids:
                raise ValueError(f"duplicate record_id: {record_id}")
            if source_row_id in source_rows:
                raise ValueError(f"duplicate source_row_id: {source_row_id}")
            record_ids.add(record_id)
            source_rows.add(source_row_id)
            audio_hash = str(row["audio_sha256"])
            if audio_hash in audio_hashes:
                raise ValueError(f"{split}.jsonl row {index}: duplicate audio hash {audio_hash}")
            speakers.add(str(row["speaker_key_hmac_sha256"]))
            audio_hashes.add(audio_hash)
            stat = by_language[str(row["language"]).lower()][split]
            stat["rows"] += 1
            stat["speakers"].add(str(row["speaker_key_hmac_sha256"]))
        speaker_sets[split] = speakers
        audio_sets[split] = audio_hashes

    intersections = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        overlap = speaker_sets[a] & speaker_sets[b]
        if overlap:
            raise ValueError(f"speaker leakage between {a} and {b}: {len(overlap)}")
        audio_overlap = audio_sets[a] & audio_sets[b]
        if audio_overlap:
            raise ValueError(f"audio leakage between {a} and {b}: {len(audio_overlap)}")
        intersections[f"{a}_{b}"] = {"speakers": 0, "audio_hashes": 0}

    report = {
        "status": "PASS",
        "raw_speaker_ids_exported": False,
        "raw_source_row_ids_exported": False,
        "files": {split: str(directory / f"{split}.jsonl") for split in expected},
        "rows": {split: len(loaded[split]) for split in expected},
        "speakers": {split: len(speaker_sets[split]) for split in expected},
        "speaker_intersections": intersections,
        "audio_intersections": {k: {"speakers": 0, "audio_hashes": 0} for k in intersections},
        "languages": languages,
        "counts_by_language": {
            lang: {
                split: {
                    "rows": by_language[lang][split]["rows"],
                    "speakers": len(by_language[lang][split]["speakers"]),
                }
                for split in expected
            }
            for lang in languages
        },
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", required=True)
    parser.add_argument("--report", default="split_audit_recheck.json")
    args = parser.parse_args()
    report = audit_split_dir(Path(args.split_dir))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
