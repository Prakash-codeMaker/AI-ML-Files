#!/usr/bin/env python3
"""Audit a local four-language speech manifest and replace raw speaker IDs with HMACs.

This utility never downloads data. Input JSONL and output files must stay on
protected local storage; do not upload manifests, transcripts, paths or speaker
HMACs to CI artifacts or public repositories.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import sys
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

LANGUAGES = ("assamese", "bengali", "hindi", "odia")
LANGUAGE_ALIASES = {
    "as": "assamese", "assamese": "assamese",
    "bn": "bengali", "bengali": "bengali",
    "hi": "hindi", "hindi": "hindi",
    "or": "odia", "odia": "odia", "oriya": "odia",
}
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MODEL_REVISION_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
ALLOWED_SPLITS = {"train": "train", "dev": "dev", "valid": "dev", "validation": "dev"}
class ManifestError(ValueError):
    pass


def load_hmac_key(env_name: str) -> bytes:
    raw = os.environ.get(env_name, "")
    if not raw:
        raise ManifestError(f"required environment variable {env_name} is not set")
    try:
        key = bytes.fromhex(raw) if re.fullmatch(r"[0-9a-fA-F]{64,}", raw) else raw.encode("utf-8")
    except ValueError as exc:
        raise ManifestError(f"{env_name} must be UTF-8 text or hexadecimal key material") from exc
    if len(key) < 32:
        raise ManifestError(f"{env_name} must contain at least 32 bytes")
    return key


def speaker_token(key: bytes, dataset_id: str, language: str, speaker_id: str,
                  speaker_namespace: str | None = None) -> str:
    # Use dataset_id by default so unrelated source-local IDs never collide.
    # A caller may provide the same trusted namespace for IDs known to share
    # an identity registry across corpora; this enables cross-corpus leakage checks.
    namespace = (speaker_namespace or dataset_id).strip()
    message = f"{namespace}\0{language}\0{speaker_id}".encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).hexdigest()

def recording_token(key: bytes, recording_namespace: str, recording_id: str) -> str:
    """Create a stable, non-reversible token for source-recording group checks."""
    namespace = recording_namespace.strip()
    identity = recording_id.strip()
    if not namespace or not identity:
        raise ManifestError("recording namespace and recording ID must be non-empty")
    message = f"{namespace}\0{identity}".encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def validate_output_paths(input_path: Path, output_path: Path, summary_path: Path) -> None:
    paths = (input_path.expanduser().resolve(), output_path.expanduser().resolve(),
             summary_path.expanduser().resolve())
    if len(set(paths)) != 3:
        raise ManifestError("input, output and summary paths must be three distinct files")
    for destination in (output_path, summary_path):
        if destination.is_symlink():
            raise ManifestError("output and summary destinations must not be symbolic links")
    if input_path.exists():
        for destination in (output_path, summary_path):
            if destination.exists() and os.path.samefile(input_path, destination):
                raise ManifestError("output or summary destination refers to the input file")
    if output_path.exists() and summary_path.exists() and os.path.samefile(output_path, summary_path):
        raise ManifestError("output and summary destinations must not refer to the same file")


def safe_relative_path(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestError("audio_path must be a non-empty relative path")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ManifestError("audio_path must be relative and must not escape the local audio root")
    return path.as_posix()


def normalize_record(row: dict[str, Any], line_number: int, key: bytes) -> dict[str, Any]:
    required = (
        "dataset_id", "dataset_revision", "license", "license_source",
        "language", "split", "audio_path", "audio_sha256", "duration_seconds",
        "transcript", "transcript_source", "speaker_id",
    )
    missing = [field for field in required if field not in row or row[field] is None]
    if missing:
        raise ManifestError(f"line {line_number}: missing required field(s): {', '.join(missing)}")

    dataset_id = str(row["dataset_id"]).strip()
    revision = str(row["dataset_revision"]).strip().lower()
    revision_scheme = str(row.get("dataset_revision_scheme", "git-commit-sha1")).strip().lower()
    if revision_scheme not in {"git-commit-sha1", "source-object-manifest-sha1"}:
        raise ManifestError(f"line {line_number}: unsupported dataset_revision_scheme")
    license_id = str(row["license"]).strip()
    license_source = str(row["license_source"]).strip()
    if not dataset_id or not license_id or not license_source.startswith(("https://", "http://")):
        raise ManifestError(f"line {line_number}: dataset_id, license and license_source must be valid")
    if not REVISION_RE.fullmatch(revision):
        raise ManifestError(f"line {line_number}: dataset_revision must be a full 40-character commit SHA or source-object SHA-1 fingerprint")

    language_raw = str(row["language"]).strip().lower()
    language = LANGUAGE_ALIASES.get(language_raw)
    if language not in LANGUAGES:
        raise ManifestError(f"line {line_number}: unsupported target language {language_raw!r}")

    split_raw = str(row["split"]).strip().lower()
    if split_raw == "test":
        raise ManifestError(f"line {line_number}: TEST rows are forbidden in this development/training audit")
    if split_raw not in ALLOWED_SPLITS:
        raise ManifestError(f"line {line_number}: split must be TRAIN or DEV/VALIDATION")
    split = ALLOWED_SPLITS[split_raw]

    audio_path = safe_relative_path(row["audio_path"])
    recording_id = str(row.get("recording_id") or audio_path).strip()
    recording_namespace = str(row.get("recording_namespace") or dataset_id).strip()
    if not recording_id or not recording_namespace:
        raise ManifestError(f"line {line_number}: recording_id/recording_namespace must be non-empty")
    recording_hmac = recording_token(key, recording_namespace, recording_id)
    audio_sha256 = str(row["audio_sha256"]).strip().lower()
    if not SHA256_RE.fullmatch(audio_sha256):
        raise ManifestError(f"line {line_number}: audio_sha256 must be a clip-level SHA-256 digest")

    if isinstance(row["duration_seconds"], bool):
        raise ManifestError(f"line {line_number}: duration_seconds must be numeric")
    try:
        duration = float(row["duration_seconds"])
    except (TypeError, ValueError) as exc:
        raise ManifestError(f"line {line_number}: duration_seconds must be numeric") from exc
    if not math.isfinite(duration) or not (0.05 <= duration <= 3600.0):
        raise ManifestError(f"line {line_number}: duration_seconds outside the accepted finite (0.05, 3600] range")

    start_value = row.get("audio_start_seconds")
    if start_value is None:
        start_value = row.get("start_seconds")
    end_value = row.get("audio_end_seconds")
    if end_value is None:
        end_value = row.get("end_seconds")
    if (start_value is None) != (end_value is None):
        raise ManifestError(f"line {line_number}: both segment start and end seconds are required")
    segment_start = segment_end = None
    if start_value is not None:
        if isinstance(start_value, bool) or isinstance(end_value, bool):
            raise ManifestError(f"line {line_number}: segment offsets must be numeric")
        try:
            segment_start = float(start_value)
            segment_end = float(end_value)
        except (TypeError, ValueError) as exc:
            raise ManifestError(f"line {line_number}: segment offsets must be numeric") from exc
        if (not math.isfinite(segment_start) or not math.isfinite(segment_end)
                or segment_start < 0.0 or segment_end <= segment_start
                or segment_end > 3600.0):
            raise ManifestError(f"line {line_number}: invalid finite segment time range")
        segment_duration = segment_end - segment_start
        if segment_duration < 0.05:
            raise ManifestError(f"line {line_number}: segment duration must be at least 0.05 seconds")
        if abs(duration - segment_duration) > max(0.02, 0.01 * segment_duration):
            raise ManifestError(f"line {line_number}: duration_seconds does not match segment offsets")
        duration = segment_duration

    transcript = row["transcript"]
    if not isinstance(transcript, str) or not unicodedata.normalize("NFC", transcript).strip():
        raise ManifestError(f"line {line_number}: transcript must be non-empty text")

    transcript_source = str(row["transcript_source"]).strip().lower()
    if transcript_source not in {"gold", "pseudo"}:
        raise ManifestError(f"line {line_number}: transcript_source must be 'gold' or 'pseudo'")
    teacher_id = ""
    teacher_revision = ""
    if transcript_source == "pseudo":
        if split != "train":
            raise ManifestError(f"line {line_number}: pseudo transcripts are TRAIN-only; DEV must remain human gold")
        teacher_id = str(row.get("teacher_id", "")).strip()
        teacher_revision = str(row.get("teacher_revision", "")).strip().lower()
        if not teacher_id:
            raise ManifestError(f"line {line_number}: pseudo transcript requires teacher_id")
        if not MODEL_REVISION_RE.fullmatch(teacher_revision):
            raise ManifestError(
                f"line {line_number}: pseudo transcript requires an immutable 40-character commit SHA "
                "or 64-character SHA-256 teacher_revision"
            )

    speaker_id = str(row["speaker_id"]).strip()
    if not speaker_id:
        raise ManifestError(f"line {line_number}: speaker_id must be non-empty")
    speaker_namespace_raw = row.get("speaker_namespace")
    speaker_namespace = str(speaker_namespace_raw).strip() if speaker_namespace_raw is not None else dataset_id
    if not speaker_namespace:
        raise ManifestError(f"line {line_number}: speaker_namespace must be non-empty when supplied")
    speaker_hmac = speaker_token(key, dataset_id, language, speaker_id, speaker_namespace)

    normalized_transcript = unicodedata.normalize("NFC", transcript)
    clean = {
        # These aliases make human-gold rows directly consumable by the
        # downstream local hypothesis generator without hand-editing rows.
        "clip_id": audio_sha256,
        "reference_gold": normalized_transcript,
        "reference_source": transcript_source,
        "dataset_id": dataset_id,
        "speaker_namespace": speaker_namespace,
        "dataset_revision": revision,
        "dataset_revision_scheme": revision_scheme,
        "license": license_id,
        "license_source": license_source,
        "language": language,
        "split": split,
        "audio_path": audio_path,
        "audio_sha256": audio_sha256,
        "recording_hmac": recording_hmac,
        "duration_seconds": round(duration, 6),
        "transcript": normalized_transcript,
        "transcript_source": transcript_source,
        "task_name": str(row.get("task_name", "")).strip(),
        "scenario": str(row.get("scenario", "")).strip(),
        "speaker_hmac": speaker_hmac,
    }
    if segment_start is not None:
        clean["audio_start_seconds"] = round(segment_start, 6)
        clean["audio_end_seconds"] = round(segment_end, 6)
    if transcript_source == "pseudo":
        clean["teacher_id"] = teacher_id
        clean["teacher_revision"] = teacher_revision
    return clean


def audit_manifest(input_path: Path, output_path: Path, summary_path: Path,
                   *, key: bytes, require_all_languages: bool = True) -> dict[str, Any]:
    validate_output_paths(input_path, output_path, summary_path)
    speaker_sets: dict[str, dict[str, set[str]]] = defaultdict(lambda: {"train": set(), "dev": set()})
    audio_hashes: dict[str, tuple[str, str, int]] = {}
    recording_splits: dict[str, tuple[str, int]] = {}
    audio_path_splits: dict[str, tuple[str, int]] = {}
    recording_sets = {"train": set(), "dev": set()}
    counts = {lang: {"train": 0, "dev": 0} for lang in LANGUAGES}
    seconds = {lang: {"train": 0.0, "dev": 0.0} for lang in LANGUAGES}
    transcript_sources = {
        lang: {split: {"gold": 0, "pseudo": 0} for split in ("train", "dev")}
        for lang in LANGUAGES
    }
    dataset_revisions: set[tuple[str, str, str, str]] = set()
    seen_rows = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    temp_output: Path | None = None
    temp_summary: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=f".{output_path.name}.", suffix=".tmp", delete=False,
        ) as staged_output:
            temp_output = Path(staged_output.name)
        with input_path.open("r", encoding="utf-8") as source, temp_output.open("w", encoding="utf-8") as cleaned:
            for line_number, raw in enumerate(source, start=1):
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ManifestError(f"line {line_number}: invalid JSON: {exc.msg}") from exc
                if not isinstance(row, dict):
                    raise ManifestError(f"line {line_number}: each JSONL row must be an object")
                clean = normalize_record(row, line_number, key)
                revision_scheme = clean.pop("dataset_revision_scheme")
                lang, split = clean["language"], clean["split"]
                digest = clean["audio_sha256"]
                prior = audio_hashes.get(digest)
                if prior is not None:
                    prior_lang, prior_split, prior_line = prior
                    raise ManifestError(
                        f"line {line_number}: duplicate clip audio hash already seen on line {prior_line} "
                        f"({prior_lang}/{prior_split}); deduplicate before training"
                    )
                audio_hashes[digest] = (lang, split, line_number)

                recording_hmac = clean["recording_hmac"]
                prior_recording = recording_splits.get(recording_hmac)
                if prior_recording is not None and prior_recording[0] != split:
                    raise ManifestError(
                        f"line {line_number}: source recording leakage between TRAIN and DEV "
                        f"(first seen on line {prior_recording[1]})"
                    )
                recording_splits.setdefault(recording_hmac, (split, line_number))
                recording_sets[split].add(recording_hmac)

                # A shared source path is also a recording identity guard. This
                # catches split errors even when an input accidentally assigns
                # different recording IDs to segments from the same local file.
                audio_path = clean["audio_path"]
                prior_path = audio_path_splits.get(audio_path)
                if prior_path is not None and prior_path[0] != split:
                    raise ManifestError(
                        f"line {line_number}: source audio path leakage between TRAIN and DEV "
                        f"(first seen on line {prior_path[1]})"
                    )
                audio_path_splits.setdefault(audio_path, (split, line_number))

                speaker_sets[lang][split].add(clean["speaker_hmac"])
                counts[lang][split] += 1
                seconds[lang][split] += clean["duration_seconds"]
                transcript_sources[lang][split][clean["transcript_source"]] += 1
                dataset_revisions.add((clean["dataset_id"], clean["dataset_revision"], clean["license"], revision_scheme))
                cleaned.write(json.dumps(clean, ensure_ascii=False, sort_keys=True) + "\n")
                seen_rows += 1

        if seen_rows == 0:
            raise ManifestError("input manifest contains no rows")
        missing = [
            f"{lang}/{split}" for lang in LANGUAGES for split in ("train", "dev")
            if counts[lang][split] == 0
        ]
        if require_all_languages and missing:
            raise ManifestError("missing required language/split coverage: " + ", ".join(missing))

        overlap = {
            lang: len(speaker_sets[lang]["train"] & speaker_sets[lang]["dev"])
            for lang in LANGUAGES
        }
        leaking = {lang: count for lang, count in overlap.items() if count > 0}
        if leaking:
            details = ", ".join(f"{lang}={count}" for lang, count in leaking.items())
            raise ManifestError("speaker leakage between TRAIN and DEV; overlap counts: " + details)

        summary = {
            "status": "passed",
            "rows": seen_rows,
            "languages": {
                lang: {
                    "train_clips": counts[lang]["train"],
                    "dev_clips": counts[lang]["dev"],
                    "train_speakers": len(speaker_sets[lang]["train"]),
                    "dev_speakers": len(speaker_sets[lang]["dev"]),
                    "train_hours": round(seconds[lang]["train"] / 3600.0, 4),
                    "dev_hours": round(seconds[lang]["dev"] / 3600.0, 4),
                    "train_dev_speaker_overlap": overlap[lang],
                    "transcript_sources": transcript_sources[lang],
                } for lang in LANGUAGES
            },
            "dataset_revisions": [
                {"dataset_id": a, "revision": b, "license": c, "revision_scheme": d}
                for a, b, c, d in sorted(dataset_revisions)
            ],
            "unique_clip_hashes": len(audio_hashes),
            "recording_integrity": {
                "train_unique_recordings": len(recording_sets["train"]),
                "dev_unique_recordings": len(recording_sets["dev"]),
                "train_dev_recording_overlap": len(recording_sets["train"] & recording_sets["dev"]),
                "source_audio_path_train_dev_overlap": 0,
                "recording_hmacs_not_raw_ids": True,
            },
            "cross_corpus_speaker_linking": "enabled only for rows with a shared trusted speaker_namespace",
            "test_split_accessed_by_this_tool": False,
            "raw_speaker_ids_written": False,
            "speaker_hmac_key_written": False,
            "output_manifest_contains_transcripts_and_local_paths": True,
            "notice": "Keep both output files on protected local storage; do not upload them or their rows to CI.",
        }
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=summary_path.parent,
            prefix=f".{summary_path.name}.", suffix=".tmp", delete=False,
        ) as staged_summary:
            temp_summary = Path(staged_summary.name)
            staged_summary.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")

        # Publish only after all schema, duplicate, coverage and speaker checks pass.
        os.replace(temp_output, output_path)
        temp_output = None
        os.replace(temp_summary, summary_path)
        temp_summary = None
        return summary
    finally:
        # Existing successful outputs are preserved when a new audit fails.
        if temp_output is not None:
            temp_output.unlink(missing_ok=True)
        if temp_summary is not None:
            temp_summary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Local canonical source JSONL with raw speaker_id")
    parser.add_argument("--output", type=Path, required=True, help="Protected local cleaned JSONL with speaker_hmac")
    parser.add_argument("--summary", type=Path, required=True, help="Protected local aggregate JSON summary")
    parser.add_argument("--key-env", default="SOVEREIGN_SPEAKER_HMAC_KEY")
    parser.add_argument("--allow-partial-coverage", action="store_true",
                        help="Allow a source-specific audit that does not contain every target language/split")
    args = parser.parse_args()
    try:
        summary = audit_manifest(
            args.input, args.output, args.summary,
            key=load_hmac_key(args.key_env),
            require_all_languages=not args.allow_partial_coverage,
        )
    except (OSError, ManifestError) as exc:
        print(f"PREFLIGHT FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
