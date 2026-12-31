#!/usr/bin/env python3
"""Convert an audited, whole-speaker IndicVoices TRAIN/DEV manifest to TinyASR inputs.

The source sample and its raw manifest remain private. This tool verifies the
aggregate audit gate, source hashes, split policy and HMAC-only identities,
normalizes clips to mono 16 kHz PCM16 when needed, and writes per-language
TinyASR JSONL plus TRAIN-only tokenizer text. It never accesses publisher
VALID or TEST and never launches model training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
import wave
from pathlib import Path
from typing import Any

LANGUAGES = ("assamese", "bengali", "hindi", "odia")
LANG_CODES = {"assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or"}
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
TARGET_RATE = 16_000
TARGET_WIDTH = 2
TARGET_CHANNELS = 1


class BundleError(ValueError):
    """Raised when a private source or training bundle fails validation."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _target_text(value: Any) -> str:
    if not isinstance(value, str):
        raise BundleError("gold transcript must be text")
    normalized = unicodedata.normalize("NFC", value)
    normalized = " ".join(normalized.replace("\r", " ").replace("\n", " ").split())
    if not normalized:
        raise BundleError("gold transcript is empty after whitespace normalization")
    return normalized if normalized.endswith('"') else normalized + '"'


def _safe_audio(root: Path, raw_path: Any) -> Path:
    relative = Path(str(raw_path or ""))
    if not str(raw_path or "").strip() or relative.is_absolute() or ".." in relative.parts:
        raise BundleError("audio_path must be a non-empty safe relative path")
    source = root / relative
    if source.is_symlink():
        raise BundleError("source audio must not be a symbolic link")
    resolved = source.resolve(strict=True)
    if root not in resolved.parents or not resolved.is_file():
        raise BundleError("source audio is missing or escapes the private sample directory")
    return resolved


def _wave_info(path: Path) -> tuple[int, int, int, int, float]:
    try:
        with wave.open(str(path), "rb") as handle:
            channels = handle.getnchannels()
            sample_rate = handle.getframerate()
            sample_width = handle.getsampwidth()
            frames = handle.getnframes()
            if handle.getcomptype() != "NONE":
                raise BundleError("compressed WAV is not accepted")
    except (wave.Error, EOFError, OSError) as exc:
        raise BundleError(f"invalid PCM WAV ({type(exc).__name__})") from exc
    if channels <= 0 or sample_rate <= 0 or sample_width not in (1, 2, 3, 4) or frames <= 0:
        raise BundleError("invalid source WAV metadata")
    return channels, sample_rate, sample_width, frames, frames / sample_rate


def _normalized_audio(
    source: Path,
    *,
    language: str,
    digest: str,
    root: Path,
    staging: Path,
    ffmpeg: str,
    timeout: int,
) -> tuple[str, float, int, bool]:
    channels, rate, width, frames, duration = _wave_info(source)
    if channels == TARGET_CHANNELS and rate == TARGET_RATE and width == TARGET_WIDTH:
        relative = source.relative_to(root).as_posix()
        return relative, duration, frames, False

    ffmpeg_path = shutil.which(ffmpeg)
    if not ffmpeg_path:
        raise BundleError("FFmpeg is required to normalize non-mono/16-kHz/PCM16 source clips")
    destination = staging / "audio_16k" / language / f"{digest}.wav"
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg_path, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-vn", "-map_metadata", "-1", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(destination),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        destination.unlink(missing_ok=True)
        raise BundleError(f"FFmpeg normalization failed ({type(exc).__name__})") from exc
    out_channels, out_rate, out_width, out_frames, out_duration = _wave_info(destination)
    if (out_channels, out_rate, out_width) != (TARGET_CHANNELS, TARGET_RATE, TARGET_WIDTH):
        raise BundleError("normalized clip is not mono 16-kHz PCM16")
    if abs(out_duration - duration) > max(0.15, 0.01 * duration):
        raise BundleError("normalized clip duration drift exceeds tolerance")
    return destination.relative_to(staging).as_posix(), out_duration, out_frames, True


def prepare_bundle(
    sample_dir: Path,
    manifest_path: Path,
    audit_summary_path: Path,
    *,
    ffmpeg: str = "ffmpeg",
    timeout: int = 120,
) -> dict[str, Any]:
    root = sample_dir.resolve(strict=True)
    if not root.is_dir():
        raise BundleError("sample_dir must be a directory")
    manifest = manifest_path.resolve(strict=True)
    audit_path = audit_summary_path.resolve(strict=True)
    if root not in manifest.parents or root not in audit_path.parents:
        raise BundleError("audited manifest and summary must be inside the private sample directory")

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("status") != "passed":
        raise BundleError("manifest audit status must be passed")
    if audit.get("test_split_accessed_by_this_tool") is not False:
        raise BundleError("audit must affirm publisher TEST was not accessed")
    recording = audit.get("recording_integrity") or {}
    if int(recording.get("train_dev_recording_overlap", -1)) != 0:
        raise BundleError("TRAIN/DEV source-recording overlap must be zero")
    if int(recording.get("source_audio_path_train_dev_overlap", -1)) != 0:
        raise BundleError("TRAIN/DEV source-audio-path overlap must be zero")

    expected = audit.get("languages") or {}
    for language in LANGUAGES:
        item = expected.get(language) or {}
        if int(item.get("train_dev_speaker_overlap", -1)) != 0:
            raise BundleError(f"{language}: TRAIN/DEV speaker overlap must be zero")
        if int(item.get("train_clips", 0)) <= 0 or int(item.get("dev_clips", 0)) <= 0:
            raise BundleError(f"{language}: both TRAIN and DEV must contain clips")

    destinations = [
        root / f"train_{language}.jsonl" for language in LANGUAGES
    ] + [
        root / f"dev_{language}.jsonl" for language in LANGUAGES
    ] + [root / "tokenizer_text", root / "tinyasr_bundle_summary.json"]
    if any(path.exists() or path.is_symlink() for path in destinations):
        raise BundleError("one or more TinyASR bundle outputs already exist; refusing overwrite")

    rows_by_language: dict[str, dict[str, list[dict[str, Any]]]] = {
        language: {"train": [], "dev": []} for language in LANGUAGES
    }
    speakers: dict[str, dict[str, set[str]]] = {
        language: {"train": set(), "dev": set()} for language in LANGUAGES
    }
    seen_ids: set[str] = set()
    source_hashes: set[str] = set()
    converted_hashes: dict[str, str] = {}
    source_seconds = {language: {"train": 0.0, "dev": 0.0} for language in LANGUAGES}
    resampled = {language: 0 for language in LANGUAGES}
    unchanged = {language: 0 for language in LANGUAGES}

    with tempfile.TemporaryDirectory(prefix=".tinyasr-bundle-", dir=root) as temp_name:
        staging = Path(temp_name)
        with manifest.open("r", encoding="utf-8") as stream:
            for line_number, raw in enumerate(stream, 1):
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise BundleError(f"manifest line {line_number}: invalid JSON") from exc
                if not isinstance(row, dict):
                    raise BundleError(f"manifest line {line_number}: expected an object")
                language = str(row.get("language", "")).strip().lower()
                split = str(row.get("split", "")).strip().lower()
                if language not in LANGUAGES or split not in {"train", "dev"}:
                    raise BundleError(f"manifest line {line_number}: only four-language TRAIN/DEV rows are allowed")
                if row.get("dataset_id") != "ai4bharat/IndicVoices" or row.get("license") != "CC-BY-4.0":
                    raise BundleError(f"manifest line {line_number}: dataset/license provenance mismatch")
                if row.get("transcript_source") != "gold":
                    raise BundleError(f"manifest line {line_number}: first bundle is human-gold only")
                if "speaker_id" in row:
                    raise BundleError(f"manifest line {line_number}: raw speaker ID must not appear in audited manifest")
                speaker_hmac = str(row.get("speaker_hmac", "")).lower()
                if not SHA256_RE.fullmatch(speaker_hmac):
                    raise BundleError(f"manifest line {line_number}: valid speaker_hmac required")
                speakers[language][split].add(speaker_hmac)
                audio_hash = str(row.get("audio_sha256", "")).lower()
                if not SHA256_RE.fullmatch(audio_hash) or audio_hash in source_hashes:
                    raise BundleError(f"manifest line {line_number}: missing or duplicate source audio hash")
                source_hashes.add(audio_hash)
                clip_id = str(row.get("clip_id") or audio_hash)
                if not clip_id or clip_id in seen_ids:
                    raise BundleError(f"manifest line {line_number}: missing or duplicate clip ID")
                seen_ids.add(clip_id)
                source = _safe_audio(root, row.get("audio_path"))
                if _sha256(source) != audio_hash:
                    raise BundleError(f"manifest line {line_number}: source audio SHA-256 mismatch")
                try:
                    duration_source = float(row.get("duration_seconds"))
                except (TypeError, ValueError) as exc:
                    raise BundleError(f"manifest line {line_number}: invalid duration") from exc
                if not math.isfinite(duration_source) or not 0.05 <= duration_source <= 60.0:
                    raise BundleError(f"manifest line {line_number}: duration is out of bounds")

                audio_relative, duration, samples, was_resampled = _normalized_audio(
                    source, language=language, digest=audio_hash, root=root,
                    staging=staging, ffmpeg=ffmpeg, timeout=timeout,
                )
                if abs(duration - duration_source) > max(0.15, 0.01 * duration_source):
                    raise BundleError(f"manifest line {line_number}: normalized audio duration mismatch")
                target_text = _target_text(row.get("transcript"))
                language_code = LANG_CODES[language]
                tiny_row = {
                    "audio": audio_relative,
                    "text": target_text,
                    "duration": round(duration, 6),
                    "lang": language_code,
                    "samples": int(samples),
                    "speaker_id": speaker_hmac,
                    "scenario": str(row.get("scenario") or ""),
                    "task_name": str(row.get("task_name") or ""),
                    "id": clip_id,
                }
                rows_by_language[language][split].append(tiny_row)
                source_seconds[language][split] += duration
                if was_resampled:
                    resampled[language] += 1
                    converted_hashes[clip_id] = _sha256(staging / audio_relative)
                else:
                    unchanged[language] += 1

        for language in LANGUAGES:
            train_speakers = speakers[language]["train"]
            dev_speakers = speakers[language]["dev"]
            if not train_speakers or not dev_speakers:
                raise BundleError(f"{language}: TRAIN and DEV speakers are both required")
            if train_speakers & dev_speakers:
                raise BundleError(f"{language}: TRAIN/DEV speaker leakage found in audited manifest")
            if len(rows_by_language[language]["train"]) != int(expected[language]["train_clips"]):
                raise BundleError(f"{language}: TRAIN rows do not match the audit summary")
            if len(rows_by_language[language]["dev"]) != int(expected[language]["dev_clips"]):
                raise BundleError(f"{language}: DEV rows do not match the audit summary")

        for split in ("train", "dev"):
            for language in LANGUAGES:
                output = staging / f"{split}_{language}.jsonl"
                with output.open("x", encoding="utf-8", newline="\n") as writer:
                    for item in rows_by_language[language][split]:
                        writer.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")

        text_dir = staging / "tokenizer_text"
        text_dir.mkdir()
        tokenizer_summary: dict[str, Any] = {}
        for language in LANGUAGES:
            lines = [item["text"] for item in rows_by_language[language]["train"]]
            output = text_dir / f"{language}.txt"
            with output.open("x", encoding="utf-8", newline="\n") as writer:
                for line in lines:
                    writer.write(line + "\n")
            tokenizer_summary[language] = {
                "training_lines": len(lines),
                "characters": sum(len(line) for line in lines),
            }

        bundle_summary = {
            "status": "tinyasr_indicvoices_bundle_ready",
            "dataset": "ai4bharat/IndicVoices",
            "license": "CC-BY-4.0",
            "source_split": "bounded-official-v1-train",
            "development_split": "speaker-grouped internal DEV drawn only from TRAIN",
            "target_audio": {"sample_rate_hz": TARGET_RATE, "channels": TARGET_CHANNELS, "sample_width_bytes": TARGET_WIDTH},
            "language_order": list(LANG_CODES.values()),
            "languages": {
                language: {
                    "train_examples": len(rows_by_language[language]["train"]),
                    "dev_examples": len(rows_by_language[language]["dev"]),
                    "train_hours": round(source_seconds[language]["train"] / 3600.0, 6),
                    "dev_hours": round(source_seconds[language]["dev"] / 3600.0, 6),
                    "train_speakers": len(speakers[language]["train"]),
                    "dev_speakers": len(speakers[language]["dev"]),
                    "resampled_audio_clips": resampled[language],
                    "already_compliant_audio_clips": unchanged[language],
                    "tokenizer_training_lines": tokenizer_summary[language]["training_lines"],
                } for language in LANGUAGES
            },
            "totals": {
                "train_examples": sum(len(rows_by_language[language]["train"]) for language in LANGUAGES),
                "dev_examples": sum(len(rows_by_language[language]["dev"]) for language in LANGUAGES),
                "train_hours": round(sum(source_seconds[language]["train"] for language in LANGUAGES) / 3600.0, 6),
                "dev_hours": round(sum(source_seconds[language]["dev"] for language in LANGUAGES) / 3600.0, 6),
                "unique_source_clip_hashes": len(source_hashes),
                "unique_tinyasr_ids": len(seen_ids),
                "resampled_clips": sum(resampled.values()),
            },
            "privacy": {
                "transcript_values_in_summary": False,
                "speaker_identifiers_in_summary": False,
                "audio_paths_in_summary": False,
                "audio_bytes_in_summary": False,
                "publisher_valid_accessed": False,
                "publisher_test_accessed": False,
                "pseudo_labels_used": False,
            },
        }
        (staging / "tinyasr_bundle_summary.json").write_text(
            json.dumps(bundle_summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        if (staging / "audio_16k").exists() and (root / "audio_16k").exists():
            raise BundleError("audio_16k destination unexpectedly exists; refusing partial publish")
        for language in LANGUAGES:
            for split in ("train", "dev"):
                os.replace(staging / f"{split}_{language}.jsonl", root / f"{split}_{language}.jsonl")
        os.replace(text_dir, root / "tokenizer_text")
        os.replace(staging / "tinyasr_bundle_summary.json", root / "tinyasr_bundle_summary.json")
        if (staging / "audio_16k").exists():
            target = root / "audio_16k"
            if target.exists():
                raise BundleError("audio_16k destination unexpectedly exists")
            os.replace(staging / "audio_16k", target)

    return bundle_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audit-summary", type=Path, required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    try:
        result = prepare_bundle(
            args.sample_dir,
            args.manifest,
            args.audit_summary,
            ffmpeg=args.ffmpeg,
            timeout=args.timeout,
        )
    except Exception as exc:
        raise SystemExit(f"prepare-indicvoices-tinyasr-bundle: {exc}") from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
