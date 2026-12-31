#!/usr/bin/env python3
"""Build private NeMo tarred-audio shards for SraVaani fine-tuning.

Input manifests are local and contain one row per clip. This tool accepts gold
labels only, validates exact audio hashes and 16 kHz mono PCM16 audio, checks
speaker disjointness across TRAIN/validation, and writes paired tar + JSONL
manifests. It never writes speaker IDs or source paths into the tar manifests
or aggregate summary. The output must remain local and private.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import tarfile
import tempfile
import wave
from collections import Counter
from pathlib import Path
from typing import Any

LANGUAGES = ("as", "bn", "hi", "or")
HEX64 = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)
IMMUTABLE_REVISION = re.compile(
    r"^(?:[0-9a-f]{8,64}|archive-v[1-5]|v?\d+(?:\.\d+){1,3}(?:[-+][a-z0-9.-]+)?)$",
    re.IGNORECASE,
)
REQUIRED = (
    "audio_path", "audio_sha256", "speaker_hmac", "language", "split",
    "text", "duration_seconds", "dataset_id", "dataset_revision",
    "license", "license_source", "label_type",
)


class BundleError(ValueError):
    """Raised when a local NeMo data bundle violates its data contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audio_info(path: Path) -> tuple[int, int, int, float]:
    """Return channels, sample rate, sample width, duration for mono PCM16 WAV."""
    if path.suffix.lower() != ".wav":
        raise BundleError(f"only validated PCM16 WAV input is accepted by this packer: {path.suffix}")
    try:
        with wave.open(str(path), "rb") as wav:
            channels = wav.getnchannels()
            sample_rate = wav.getframerate()
            sample_width = wav.getsampwidth()
            frames = wav.getnframes()
            compression = wav.getcomptype()
    except (wave.Error, OSError) as exc:
        raise BundleError(f"invalid WAV input: {path.name}") from exc
    if compression != "NONE":
        raise BundleError(f"compressed WAV is not supported: {path.name}")
    duration = frames / sample_rate if sample_rate else 0.0
    return channels, sample_rate, sample_width, duration


def _read_manifest(path: Path, expected_split: str, audio_root: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    seen_audio: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise BundleError(f"{path.name}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise BundleError(f"{path.name}:{line_number}: each line must be a JSON object")
            missing = [key for key in REQUIRED if not str(row.get(key) or "").strip()]
            if missing:
                raise BundleError(f"{path.name}:{line_number}: missing fields {missing}")
            split = str(row["split"]).strip().lower()
            if split != expected_split:
                raise BundleError(
                    f"{path.name}:{line_number}: expected split={expected_split!r}, got {split!r}; TEST is refused"
                )
            if str(row["label_type"]).strip().lower() != "gold":
                raise BundleError(f"{path.name}:{line_number}: first SraVaani fine-tune bundle must be gold-only")
            language = str(row["language"]).strip().lower()
            if language not in LANGUAGES:
                raise BundleError(f"{path.name}:{line_number}: unsupported language {language!r}")
            if not isinstance(row["text"], str) or not " ".join(row["text"].split()):
                raise BundleError(f"{path.name}:{line_number}: transcript is empty")
            if not HEX64.fullmatch(str(row["audio_sha256"]).strip()):
                raise BundleError(f"{path.name}:{line_number}: invalid audio_sha256")
            if not HEX64.fullmatch(str(row["speaker_hmac"]).strip()):
                raise BundleError(f"{path.name}:{line_number}: invalid speaker_hmac")
            if str(row["audio_sha256"]).lower() in seen_audio:
                raise BundleError(f"{path.name}:{line_number}: duplicate audio hash in split")
            seen_audio.add(str(row["audio_sha256"]).lower())
            if not IMMUTABLE_REVISION.fullmatch(str(row["dataset_revision"]).strip()):
                raise BundleError(f"{path.name}:{line_number}: dataset_revision is not immutable")
            if isinstance(row["duration_seconds"], bool) or not isinstance(row["duration_seconds"], (int, float)):
                raise BundleError(f"{path.name}:{line_number}: duration_seconds must be numeric")
            declared_duration = float(row["duration_seconds"])
            if not math.isfinite(declared_duration) or declared_duration <= 0:
                raise BundleError(f"{path.name}:{line_number}: duration_seconds must be positive and finite")

            raw_path = Path(str(row["audio_path"])).expanduser()
            audio_path = (raw_path if raw_path.is_absolute() else audio_root / raw_path).resolve(strict=True)
            if audio_path == audio_root or audio_root not in audio_path.parents:
                raise BundleError(f"{path.name}:{line_number}: audio_path escapes audio_root")
            if audio_path.is_symlink() or not audio_path.is_file():
                raise BundleError(f"{path.name}:{line_number}: audio_path must be a regular local file")
            if sha256_file(audio_path) != str(row["audio_sha256"]).lower():
                raise BundleError(f"{path.name}:{line_number}: audio SHA-256 mismatch")
            channels, sample_rate, sample_width, actual_duration = audio_info(audio_path)
            if channels != 1 or sample_rate != 16000 or sample_width != 2:
                raise BundleError(f"{path.name}:{line_number}: expected mono 16 kHz PCM16 WAV")
            if abs(actual_duration - declared_duration) > 0.15:
                raise BundleError(f"{path.name}:{line_number}: declared duration differs from WAV duration")

            rows.append({
                "audio_path": audio_path,
                "audio_sha256": str(row["audio_sha256"]).lower(),
                "speaker_hmac": str(row["speaker_hmac"]).lower(),
                "language": language,
                "split": split,
                "text": " ".join(row["text"].split()),
                "duration_seconds": actual_duration,
                "dataset_id": str(row["dataset_id"]).strip(),
                "dataset_revision": str(row["dataset_revision"]).strip(),
                "license": str(row["license"]).strip(),
                "license_source": str(row["license_source"]).strip(),
            })
    if not rows:
        raise BundleError(f"{path.name}: no examples")
    return rows


def _pack_split(rows: list[dict[str, Any]], split_dir: Path, split: str) -> dict[str, Any]:
    split_dir.mkdir(parents=True, exist_ok=False)
    tar_path = split_dir / "shard_0000.tar"
    manifest_path = split_dir / "shard_0000.json"
    counts = Counter()
    hours = Counter()
    with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as archive, manifest_path.open(
        "w", encoding="utf-8"
    ) as manifest:
        for index, row in enumerate(sorted(rows, key=lambda item: (item["language"], item["audio_sha256"]))):
            member = f"{split}_{index:07d}.wav"
            archive.add(row["audio_path"], arcname=member, recursive=False)
            manifest.write(json.dumps({
                "audio_filepath": member,
                "text": row["text"],
                "duration": round(row["duration_seconds"], 4),
            }, ensure_ascii=False, sort_keys=True) + "\n")
            counts[row["language"]] += 1
            hours[row["language"]] += row["duration_seconds"] / 3600.0
    return {
        "examples": len(rows),
        "speakers": len({row["speaker_hmac"] for row in rows}),
        "audio_hours": round(sum(row["duration_seconds"] for row in rows) / 3600.0, 6),
        "per_language": {
            language: {
                "examples": counts[language],
                "audio_hours": round(hours[language], 6),
            }
            for language in LANGUAGES
        },
        "tar_file": "shard_0000.tar",
        "manifest_file": "shard_0000.json",
    }


def pack_bundle(
    train_manifest: Path,
    validation_manifest: Path,
    audio_root: Path,
    output_dir: Path,
) -> dict[str, Any]:
    audio_root = audio_root.resolve(strict=True)
    if not audio_root.is_dir():
        raise BundleError("audio_root must be a directory")
    output_dir = output_dir.expanduser().resolve()
    repository_root = Path(__file__).resolve().parents[1]
    if output_dir == repository_root or repository_root in output_dir.parents:
        raise BundleError("refusing to write private transcripts/audio inside the Git repository")
    if output_dir == audio_root or audio_root in output_dir.parents or output_dir in audio_root.parents:
        raise BundleError("output_dir must be separate from audio_root")
    if output_dir.exists():
        raise FileExistsError(f"output_dir already exists: {output_dir}")

    train_rows = _read_manifest(train_manifest, "train", audio_root)
    validation_rows = _read_manifest(validation_manifest, "validation", audio_root)

    train_speakers = {row["speaker_hmac"] for row in train_rows}
    validation_speakers = {row["speaker_hmac"] for row in validation_rows}
    overlap = train_speakers & validation_speakers
    if overlap:
        raise BundleError(f"speaker overlap between TRAIN and validation: {len(overlap)} HMACs")
    train_audio_hashes = {row["audio_sha256"] for row in train_rows}
    validation_audio_hashes = {row["audio_sha256"] for row in validation_rows}
    audio_overlap = train_audio_hashes & validation_audio_hashes
    if audio_overlap:
        raise BundleError(f"audio hash overlap between TRAIN and validation: {len(audio_overlap)} hashes")

    for split, rows in (("train", train_rows), ("validation", validation_rows)):
        missing = sorted(set(LANGUAGES) - {row["language"] for row in rows})
        if missing:
            raise BundleError(f"{split}: missing required target languages {missing}")

    datasets = sorted({row["dataset_id"] for row in train_rows + validation_rows})
    revisions = sorted({row["dataset_revision"] for row in train_rows + validation_rows})
    licenses = sorted({row["license"] for row in train_rows + validation_rows})
    license_sources = sorted({row["license_source"] for row in train_rows + validation_rows})
    if not datasets or not revisions or not licenses or not license_sources:
        raise BundleError("dataset provenance and licence metadata are required")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix=output_dir.name + ".tmp.", dir=output_dir.parent))
    try:
        train_summary = _pack_split(train_rows, temp_dir / "train", "train")
        validation_summary = _pack_split(validation_rows, temp_dir / "validation", "validation")
        summary = {
            "status": "completed",
            "architecture": "SraVaani NeMo tarred-audio fine-tuning input",
            "languages": list(LANGUAGES),
            "train": train_summary,
            "validation": validation_summary,
            "provenance": {
                "dataset_ids": datasets,
                "immutable_revisions": revisions,
                "licenses": licenses,
                "license_sources": license_sources,
            },
            "privacy": {
                "train_validation_speaker_overlap": False,
                "raw_speaker_ids_written": False,
                "speaker_hmacs_written_to_tar_manifests": False,
                "source_paths_written_to_tar_manifests": False,
                "transcripts_in_summary": False,
                "audio_uploaded": False,
                "publisher_test_accessed": False,
            },
            "next_step": "Review the private tarred shards and configure the pinned SraVaani NeMo fine-tune script; do not upload this directory to CI.",
        }
        (temp_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temp_dir.rename(output_dir)
        return summary
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--validation-manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = pack_bundle(args.train_manifest, args.validation_manifest, args.audio_root, args.output_dir)
    print(json.dumps({
        "status": summary["status"],
        "train_examples": summary["train"]["examples"],
        "validation_examples": summary["validation"]["examples"],
        "languages": summary["languages"],
        "speaker_overlap": False,
        "audio_uploaded": False,
        "summary_path": str(args.output_dir.resolve() / "summary.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
