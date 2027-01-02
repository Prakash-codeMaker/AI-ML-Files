#!/usr/bin/env python3
"""Validate private IndicVoices archive sample manifests/audio before Lhotse conversion.

This validator reports aggregate metadata only. It never prints or uploads transcript
values, local audio paths, or speaker HMAC values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import wave
from pathlib import Path
from typing import Any

LANGUAGES = {
    "assamese": "as",
    "bengali": "bn",
    "hindi": "hi",
    "odia": "or",
}
ARCHIVE_REVISION = re.compile(r"^archive-v[1-5]$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
TINYASR_FIELDS = {
    "audio", "text", "duration", "lang", "samples",
    "speaker_id", "scenario", "task_name", "id",
}
GOLD_FIELDS = {
    "audio_path", "audio_sha256", "language", "speaker_hmac", "split",
    "dataset_id", "dataset_revision", "license", "license_source",
    "duration_seconds", "scenario", "task_name", "text", "source_text",
    "eou_marker_added", "cut_id",
}


class SampleValidationError(ValueError):
    """Raised when a private sample manifest violates the agreed contract."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SampleValidationError(f"{path.name}:{line_no}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise SampleValidationError(f"{path.name}:{line_no}: each line must be an object")
            rows.append(row)
    return rows


def _inside_root(path: Path, root: Path, *, label: str) -> Path:
    resolved = path.resolve(strict=True)
    if resolved == root or root not in resolved.parents:
        raise SampleValidationError(f"{label} escapes the sample output directory")
    if not resolved.is_file():
        raise SampleValidationError(f"{label} is not a file")
    return resolved


def validate_sample(
    sample_dir: Path,
    *,
    expected_languages: tuple[str, ...] = tuple(LANGUAGES),
    require_all_archive_versions: bool = False,
) -> dict[str, Any]:
    root = sample_dir.resolve(strict=True)
    if not root.is_dir():
        raise SampleValidationError("sample directory must be a directory")
    if not expected_languages or len(set(expected_languages)) != len(expected_languages):
        raise SampleValidationError("expected_languages must be non-empty and unique")
    for language in expected_languages:
        if language not in LANGUAGES:
            raise SampleValidationError(f"unsupported language: {language}")

    summary_path = root / "summary.json"
    if not summary_path.is_file():
        raise SampleValidationError("summary.json is missing")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "archive_sample_materialized":
        raise SampleValidationError("summary status is not archive_sample_materialized")
    selection = summary.get("selection") or {}
    privacy = summary.get("privacy") or {}
    if selection.get("source_split") != "train_only":
        raise SampleValidationError("sample summary does not declare TRAIN-only source")
    if privacy.get("valid_or_test_directories_scanned") is not False:
        raise SampleValidationError("sample summary must affirm no valid/test traversal")
    if privacy.get("raw_speaker_ids_written") is not False:
        raise SampleValidationError("sample summary must affirm no raw speaker IDs written")

    seen_audio_hashes: set[str] = set()
    seen_cut_ids: set[str] = set()
    total_duration = 0.0
    total_rows = 0
    language_summaries: dict[str, Any] = {}

    for language in expected_languages:
        tiny_path = root / f"train_{language}.jsonl"
        gold_path = root / f"gold_train_{language}.jsonl"
        if not tiny_path.is_file() or not gold_path.is_file():
            raise SampleValidationError(f"missing paired manifests for {language}")
        tiny_rows = _read_jsonl(tiny_path)
        gold_rows = _read_jsonl(gold_path)
        if not tiny_rows or len(tiny_rows) != len(gold_rows):
            raise SampleValidationError(f"empty or unpaired manifests for {language}")
        declared = (summary.get("languages") or {}).get(language) or {}
        versions = set(declared.get("archive_versions_seen") or [])
        if require_all_archive_versions and versions != {"v1", "v2", "v3", "v4", "v5"}:
            raise SampleValidationError(f"{language} is missing one or more archive versions")

        language_duration = 0.0
        language_speakers: set[str] = set()
        for row_number, (tiny, gold) in enumerate(zip(tiny_rows, gold_rows), 1):
            if set(tiny) != TINYASR_FIELDS:
                raise SampleValidationError(f"{language} row {row_number}: wrong TinyASR manifest fields")
            if set(gold) != GOLD_FIELDS:
                raise SampleValidationError(f"{language} row {row_number}: wrong gold manifest fields")
            if tiny.get("lang") != LANGUAGES[language] and tiny.get("lang") != language:
                # Dataset-derived language labels can be either full language name or
                # upstream ISO code; the producer currently writes ISO code.
                if tiny.get("lang") != LANGUAGES[language][:2].lower():
                    raise SampleValidationError(f"{language} row {row_number}: wrong TinyASR language")
            if gold.get("language") != language or gold.get("split") != "train":
                raise SampleValidationError(f"{language} row {row_number}: wrong language or split")
            if gold.get("dataset_id") != "ai4bharat/IndicVoices":
                raise SampleValidationError(f"{language} row {row_number}: wrong dataset ID")
            if not ARCHIVE_REVISION.fullmatch(str(gold.get("dataset_revision") or "")):
                raise SampleValidationError(f"{language} row {row_number}: invalid archive version")
            if gold.get("license") != "CC-BY-4.0" or not str(gold.get("license_source") or "").startswith("https://"):
                raise SampleValidationError(f"{language} row {row_number}: missing license provenance")

            cut_id = str(tiny.get("id") or "")
            if not cut_id or cut_id != gold.get("cut_id") or cut_id in seen_cut_ids:
                raise SampleValidationError(f"{language} row {row_number}: missing, mismatched or duplicate cut ID")
            seen_cut_ids.add(cut_id)

            speaker_hmac = str(gold.get("speaker_hmac") or "").lower()
            if not HEX64.fullmatch(speaker_hmac) or tiny.get("speaker_id") != speaker_hmac:
                raise SampleValidationError(f"{language} row {row_number}: speaker HMAC mismatch")
            language_speakers.add(speaker_hmac)
            if "speaker_id" in gold or "speaker_hmac" not in gold:
                raise SampleValidationError(f"{language} row {row_number}: gold manifest leaked raw speaker ID")

            source_text = str(gold.get("source_text") or "")
            normalized_source_text = " ".join(
                source_text.replace("\r", " ").replace("\n", " ").split()
            )
            transcript = str(gold.get("text") or "")
            eou_marker_added = not normalized_source_text.endswith('"')
            expected_target = (
                normalized_source_text
                if not eou_marker_added
                else normalized_source_text + '"'
            )
            if (
                not normalized_source_text
                or transcript != expected_target
                or bool(gold.get("eou_marker_added")) != eou_marker_added
                or transcript != tiny.get("text")
                or not transcript.endswith('"')
            ):
                raise SampleValidationError(
                    f"{language} row {row_number}: transcript/EoU target mismatch"
                )
            duration = float(tiny.get("duration") or 0.0)
            gold_duration = float(gold.get("duration_seconds") or 0.0)
            if duration <= 0 or abs(duration - gold_duration) > 0.001:
                raise SampleValidationError(f"{language} row {row_number}: duration mismatch")
            samples = int(tiny.get("samples") or 0)
            if samples != round(duration * 16000):
                raise SampleValidationError(f"{language} row {row_number}: sample-count mismatch")

            relative_audio = Path(str(gold.get("audio_path") or ""))
            tiny_audio_relative = Path(str(tiny.get("audio") or ""))
            if (
                relative_audio.is_absolute()
                or ".." in relative_audio.parts
                or tiny_audio_relative.is_absolute()
                or ".." in tiny_audio_relative.parts
            ):
                raise SampleValidationError(f"{language} row {row_number}: unsafe relative audio path")
            audio_path = _inside_root(root / relative_audio, root, label="gold audio_path")
            tiny_audio = _inside_root(root / tiny_audio_relative, root, label="TinyASR audio")
            if audio_path != tiny_audio or relative_audio != tiny_audio_relative:
                raise SampleValidationError(f"{language} row {row_number}: manifest audio paths differ")

            audio_hash = str(gold.get("audio_sha256") or "").lower()
            if not HEX64.fullmatch(audio_hash) or audio_hash in seen_audio_hashes:
                raise SampleValidationError(f"{language} row {row_number}: missing or duplicate audio hash")
            seen_audio_hashes.add(audio_hash)
            if _sha256(audio_path) != audio_hash:
                raise SampleValidationError(f"{language} row {row_number}: audio SHA-256 mismatch")

            try:
                with wave.open(str(audio_path), "rb") as audio:
                    channels = audio.getnchannels()
                    sample_rate = audio.getframerate()
                    sample_width = audio.getsampwidth()
                    frames = audio.getnframes()
            except (wave.Error, OSError) as exc:
                raise SampleValidationError(f"{language} row {row_number}: invalid WAV audio") from exc
            if channels != 1 or sample_rate != 16000 or sample_width != 2:
                raise SampleValidationError(f"{language} row {row_number}: audio is not mono 16 kHz PCM16")
            actual_duration = frames / sample_rate
            if abs(actual_duration - duration) > 0.15:
                raise SampleValidationError(f"{language} row {row_number}: decoded WAV duration mismatch")

            language_duration += duration
            total_duration += duration
            total_rows += 1

        language_summaries[language] = {
            "rows": len(tiny_rows),
            "unique_speakers": len(language_speakers),
            "audio_hours": round(language_duration / 3600.0, 6),
            "archive_versions_seen": sorted(versions),
        }

    return {
        "status": "indicvoices_sample_valid",
        "languages": language_summaries,
        "totals": {
            "rows": total_rows,
            "unique_audio_hashes": len(seen_audio_hashes),
            "audio_hours": round(total_duration / 3600.0, 6),
        },
        "transcript_values_printed": False,
        "speaker_identifiers_printed": False,
        "audio_paths_printed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--languages", default="assamese,bengali,hindi,odia")
    parser.add_argument("--require-all-archive-versions", action="store_true")
    args = parser.parse_args()
    languages = tuple(item.strip().lower() for item in args.languages.split(",") if item.strip())
    try:
        result = validate_sample(
            args.sample_dir,
            expected_languages=languages,
            require_all_archive_versions=args.require_all_archive_versions,
        )
    except Exception as exc:
        raise SystemExit(f"indicvoices-sample-validation: {exc}") from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
