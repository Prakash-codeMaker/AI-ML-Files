#!/usr/bin/env python3
"""Generate split-separated Pravega/SraVaani hypotheses for a canonical manifest.

The script emits TRAIN predictions only for unlabeled TRAIN rows and DEV
predictions only for labelled DEV rows. It rejects TEST entirely, re-hashes
audio before inference, and never exports references, audio paths or speaker IDs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from sovereign_fast.transcribe import (
    FLEURS_LANGUAGES,
    PRAVEGA_REV,
    SRAVAANI_LANGUAGES,
    SRAVAANI_REV,
    load_pravega,
    load_sravaani,
    normalize_language,
    read_audio,
    transcribe_one,
)

TEACHERS = ("pravega_beam", "pravega_greedy", "sravaani_int8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_hex64(value: Any) -> bool:
    text = str(value or "").lower()
    return len(text) == 64 and all(ch in "0123456789abcdef" for ch in text)


def validate_manifest(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Reject TEST, malformed provenance, duplicate audio and speaker leakage."""
    if not rows:
        raise ValueError("Canonical manifest is empty")
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "dev": []}
    seen_audio: set[str] = set()
    speaker_splits: dict[str, set[str]] = defaultdict(set)
    dataset_revisions: set[tuple[str, str]] = set()
    for i, row in enumerate(rows, 1):
        split = str(row.get("split") or "").strip().lower()
        if split == "test":
            raise ValueError("TEST rows are forbidden in teacher inference")
        if split not in splits:
            raise ValueError(f"manifest row {i}: split must be train or dev")
        for field in ("audio_sha256", "language", "audio_path", "speaker_hmac",
                      "license", "license_source", "dataset_id", "dataset_revision"):
            if not str(row.get(field) or "").strip():
                raise ValueError(f"manifest row {i}: missing {field}")
        digest = str(row["audio_sha256"]).lower()
        speaker = str(row["speaker_hmac"]).lower()
        if not _valid_hex64(digest) or not _valid_hex64(speaker):
            raise ValueError(f"manifest row {i}: invalid audio SHA or speaker HMAC")
        if digest in seen_audio:
            raise ValueError(f"duplicate audio hash in manifest: {digest}")
        seen_audio.add(digest)
        speaker_splits[speaker].add(split)
        dataset_revisions.add((str(row["dataset_id"]), str(row["dataset_revision"])))
        language = normalize_language(str(row["language"]))
        if language not in FLEURS_LANGUAGES:
            raise ValueError(f"manifest row {i}: unsupported SOVEREIGN language {language}")
        if split == "dev" and not str(row.get("transcript") or "").strip():
            raise ValueError(f"DEV manifest row {i} must include a reference transcript")
        # Preserve the exact canonical label for exporter/target joins; keep a
        # normalized key only for selecting the backend model.
        splits[split].append(dict(row, _normalized_language=language, split=split,
                                  audio_sha256=digest, speaker_hmac=speaker))
    overlap = {speaker for speaker, assigned in speaker_splits.items() if len(assigned) > 1}
    if overlap:
        raise ValueError(f"speaker HMAC leakage across TRAIN/DEV: {len(overlap)} speakers")
    if len(dataset_revisions) != 1:
        raise ValueError("manifest must use one dataset_id and one immutable dataset_revision")
    if not any(not str(row.get("transcript") or "").strip() for row in splits["train"]):
        raise ValueError("TRAIN manifest has no unlabeled rows for teacher pseudo-labeling")
    if not splits["dev"]:
        raise ValueError("manifest has no labelled DEV rows for teacher calibration")
    return splits


def resolve_audio(audio_root: Path, relative_path: str, expected_sha256: str) -> Path:
    root = audio_root.resolve()
    raw = Path(relative_path)
    path = (raw if raw.is_absolute() else root / raw).resolve()
    if path != root and root not in path.parents:
        raise ValueError(f"audio_path escapes --audio-root: {relative_path!r}")
    if not path.is_file():
        raise FileNotFoundError(f"audio file missing: {path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"audio SHA-256 mismatch for {path}")
    return path


def load_teacher(teacher: str, language: str, threads: int, offline: bool):
    if teacher == "pravega_beam":
        model, model_path = load_pravega(language, "beam", threads, offline)
        route = {"backend": "pravega", "decoder": "beam", "language": language}
        revision = PRAVEGA_REV
    elif teacher == "pravega_greedy":
        model, model_path = load_pravega(language, "greedy", threads, offline)
        route = {"backend": "pravega", "decoder": "greedy", "language": language}
        revision = PRAVEGA_REV
    elif teacher == "sravaani_int8":
        if language not in SRAVAANI_LANGUAGES:
            raise ValueError(f"SraVaani INT8 does not declare support for {language}")
        model, model_path = load_sravaani(threads, offline)
        route = {"backend": "sravaani_int8", "decoder": "greedy", "language": language}
        revision = SRAVAANI_REV
    else:
        raise ValueError(f"unknown teacher: {teacher}")
    return model, model_path, route, revision


def generate_predictions(
    manifest_rows: list[dict[str, Any]],
    audio_root: Path,
    out_dir: Path,
    teachers: list[str],
    splits_to_run: list[str],
    threads: int = 4,
    offline: bool = False,
    limit_per_split: int | None = None,
) -> dict[str, Any]:
    splits = validate_manifest(manifest_rows)
    audio_root = audio_root.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths = {split: out_dir / f"teacher_predictions_{split}.jsonl" for split in splits_to_run}
    summary_path = out_dir / "teacher_predictions_summary.json"
    existing = [str(path) for path in [*out_paths.values(), summary_path] if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing output files: {existing}")

    selected: dict[str, list[dict[str, Any]]] = {}
    for split in splits_to_run:
        rows = splits[split]
        if split == "train":
            rows = [row for row in rows if not str(row.get("transcript") or "").strip()]
        if limit_per_split is not None:
            rows = rows[:limit_per_split]
        if not rows:
            raise ValueError(f"No eligible {split} rows to transcribe")
        selected[split] = rows

    by_language: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for split, rows in selected.items():
        for row in rows:
            by_language.setdefault(row["_normalized_language"], {}).setdefault(split, []).append(row)

    temp_paths = {split: path.with_suffix(path.suffix + ".tmp") for split, path in out_paths.items()}
    counts: dict[str, dict[str, int]] = defaultdict(dict)
    handles = {}
    try:
        for split, path in temp_paths.items():
            handles[split] = path.open("w", encoding="utf-8")
        for teacher in teachers:
            for language, language_splits in sorted(by_language.items()):
                model, _model_path, route, revision = load_teacher(
                    teacher, language, threads, offline
                )
                try:
                    for split, rows in language_splits.items():
                        handle = handles[split]
                        for row in rows:
                            path = resolve_audio(audio_root, row["audio_path"], row["audio_sha256"])
                            audio, duration, _meta = read_audio(path)
                            hypothesis, elapsed, _partial = transcribe_one(
                                model, route, audio, duration
                            )
                            output = {
                                "audio_sha256": row["audio_sha256"],
                                "language": row["language"],
                                "split": split,
                                "model": teacher,
                                "hypothesis": hypothesis,
                                "latency_seconds": elapsed,
                                "model_revision": revision,
                                "decoder": route["decoder"],
                            }
                            handle.write(json.dumps(output, ensure_ascii=False, sort_keys=True) + "\n")
                            handle.flush()
                            counts.setdefault(split, {}).setdefault(teacher, 0)
                            counts[split][teacher] += 1
                finally:
                    del model
        for handle in handles.values():
            handle.close()
        handles.clear()
        for split, path in temp_paths.items():
            os.replace(path, out_paths[split])
    finally:
        for handle in handles.values():
            handle.close()

    return {
        "status": "completed",
        "outputs": {split: str(path) for split, path in out_paths.items()},
        "counts": dict(counts),
        "teachers": teachers,
        "splits": splits_to_run,
        "test_accessed": False,
        "audio_exported": False,
        "references_exported": False,
        "speaker_ids_exported": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate split-separated teacher predictions for SOVEREIGN.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--teachers", nargs="+", choices=TEACHERS,
                        default=["pravega_beam", "sravaani_int8"])
    parser.add_argument("--splits", nargs="+", choices=("train", "dev"), default=["train", "dev"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--limit-per-split", type=int, default=None,
                        help="Optional smoke-test cap per split; do not use capped DEV predictions for final calibration.")
    args = parser.parse_args()
    if args.threads < 1 or args.threads > 64:
        raise SystemExit("--threads must be between 1 and 64")
    if args.limit_per_split is not None and args.limit_per_split < 1:
        raise SystemExit("--limit-per-split must be positive")
    if len(set(args.teachers)) != len(args.teachers) or len(set(args.splits)) != len(args.splits):
        raise SystemExit("--teachers and --splits must not contain duplicates")
    manifest = read_jsonl(args.manifest)
    result = generate_predictions(manifest, args.audio_root, args.out_dir, args.teachers,
                                  args.splits, args.threads, args.offline, args.limit_per_split)
    (args.out_dir / "teacher_predictions_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
