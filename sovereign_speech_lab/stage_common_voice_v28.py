#!/usr/bin/env python3
"""Stage only Common Voice 28 publisher-TRAIN audio for SOVEREIGN.

Publisher DEV and TEST files are never opened. The publisher TRAIN pool is
repartitioned by opaque contributor HMAC into new speaker-disjoint internal
TRAIN/DEV/held-out TEST groups. No download, API login, speaker identification,
voice cloning, re-hosting or re-sharing is performed. Run only after personally
reviewing/accepting the exact Mozilla Data Collective release terms.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import json
import os
import re
import shutil
import subprocess
import wave
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

DATASET_VERSION = "cv-corpus-28.0-2026-12-04"
RELEASES = {
    "as": {
        "name": "Assamese",
        "model_language_code": "asm",
        "dataset_id": "cmxnuhwcn006w07o0jhw371t0",
        "url": "https://mozilladatacollective.com/datasets/cmxnuhwcn006w07o0jhw371t0",
    },
    "bn": {
        "name": "Bengali",
        "model_language_code": "ben",
        "dataset_id": "cmxnx10l300fv07o00x3agpve",
        "url": "https://mozilladatacollective.com/datasets/cmxnx10l300fv07o00x3agpve",
    },
    "hi": {
        "name": "Hindi",
        "model_language_code": "hin",
        "dataset_id": "cmxnvf0jj00a107o0f9rcrwis",
        "url": "https://mozilladatacollective.com/datasets/cmxnvf0jj00a107o0f9rcrwis",
    },
    "or": {
        "name": "Odia",
        "model_language_code": "ory",
        "dataset_id": "cmxnvg4oh00a707o0x782atby",
        "url": "https://mozilladatacollective.com/datasets/cmxnvg4oh00a707o0x782atby",
    },
}
SPLITS = ("train", "dev", "test")
LICENSE = "CC0-1.0"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hmac_hex(secret: bytes, namespace: str, value: str) -> str:
    if len(secret) < 32:
        raise ValueError("HMAC secret must contain at least 32 bytes")
    payload = (namespace + "\0" + value).encode("utf-8")
    return hmac.new(secret, payload, hashlib.sha256).hexdigest()


def opaque_speaker_key(client_id: str, secret: bytes) -> str:
    """Treat client_id only as an opaque cross-locale grouping token."""
    token = client_id.strip()
    if not token:
        raise ValueError("Missing opaque client_id; cannot guarantee speaker-group split")
    return hmac_hex(secret, "cv28-client-group", token)




def load_historical_exposure_ledger(path: Path, secret: bytes) -> dict[str, Any]:
    """Load the private Common Voice 19 TEST exclusion ledger; fail closed."""
    if path is None:
        raise ValueError("A historical Common Voice 19 TEST exposure ledger is required")
    path = Path(path).expanduser().resolve(strict=True)
    raw = path.read_bytes()
    ledger = json.loads(raw.decode("utf-8"))
    expected_source = {
        "dataset_id": "fsicoli/common_voice_19_0",
        "revision": "590c8abec6cf7c8d06e650f1438e60332a796e11",
        "split": "test",
    }
    for field, expected in expected_source.items():
        if ledger.get(field) != expected:
            raise ValueError(f"Historical exposure ledger has unexpected {field}")
    if ledger.get("schema_version") != "1.0":
        raise ValueError("Unsupported historical exposure ledger schema")
    if ledger.get("ledger_type") != "sovereign_historical_exposure_exclusion":
        raise ValueError("File is not a SOVEREIGN historical exposure exclusion ledger")
    expected_check = hmac_hex(secret, "ledger-key-check", "sovereign-cv19-exposure-v1")
    supplied_check = str(ledger.get("hmac_key_check") or "")
    if not hmac.compare_digest(expected_check, supplied_check):
        raise ValueError(
            "Historical exposure ledger was built with a different speaker HMAC key; "
            "use the same private SOVEREIGN_SPEAKER_HMAC_KEY"
        )
    selection = ledger.get("selection")
    if not isinstance(selection, dict) or (
        selection.get("seed") != 20261230
        or selection.get("speaker_target_cap_per_language") != 100
        or selection.get("max_clips_per_speaker") != 2
    ):
        raise ValueError("Historical exposure ledger does not match the original CV19 sample selection")
    if ledger.get("hmac_namespace") != "cv28-client-group":
        raise ValueError("Historical exposure ledger uses an unexpected speaker HMAC namespace")
    clip_hashes = ledger.get("selected_clip_sha256")
    speaker_keys = ledger.get("excluded_speaker_key_hmac_sha256")
    if not isinstance(clip_hashes, list) or not isinstance(speaker_keys, list):
        raise ValueError("Historical exposure ledger is missing clip/speaker hash lists")
    digest_re = re.compile(r"^[0-9a-f]{64}$")
    if any(not isinstance(value, str) or not digest_re.fullmatch(value) for value in clip_hashes):
        raise ValueError("Historical ledger contains an invalid clip SHA-256")
    if any(not isinstance(value, str) or not digest_re.fullmatch(value) for value in speaker_keys):
        raise ValueError("Historical ledger contains an invalid speaker HMAC")
    if len(set(clip_hashes)) != len(clip_hashes) or len(set(speaker_keys)) != len(speaker_keys):
        raise ValueError("Historical ledger contains duplicate hashes")
    if not clip_hashes or not speaker_keys:
        raise ValueError("Historical exposure ledger is empty")
    row_count = ledger.get("selected_clip_row_count")
    unique_hash_count = ledger.get("selected_unique_audio_hash_count")
    speaker_count = ledger.get("excluded_speaker_count")
    if not isinstance(row_count, int) or row_count <= 0:
        raise ValueError("Historical ledger has an invalid selected clip row count")
    if unique_hash_count != len(clip_hashes) or row_count < unique_hash_count:
        raise ValueError("Historical ledger audio hash counts do not match its hash list")
    if speaker_count != len(speaker_keys):
        raise ValueError("Historical ledger speaker count does not match its HMAC list")
    return {
        "clip_hashes": set(clip_hashes),
        "speaker_keys": set(speaker_keys),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "source": expected_source,
        "selected_clip_row_count": row_count,
        "selected_unique_audio_hash_count": unique_hash_count,
        "excluded_speaker_count": speaker_count,
    }


def split_from_speaker_key(speaker_key: str, secret: bytes) -> str:
    bucket = int(hmac_hex(secret, "cv28-split", speaker_key)[:8], 16) % 10_000
    if bucket < 8_000:
        return "train"
    if bucket < 9_000:
        return "dev"
    return "test"


def safe_clip_path(clips_dir: Path, relative: str) -> Path:
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Unsafe clip path: {relative}")
    root = clips_dir.resolve()
    candidate = (root / rel).resolve(strict=True)
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Clip path escapes release clips directory: {relative}") from exc
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def read_publisher_train_rows(metadata: Path) -> list[dict[str, str]]:
    if not metadata.is_file():
        raise FileNotFoundError(f"Missing publisher train.tsv: {metadata}")
    rows: list[dict[str, str]] = []
    with metadata.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"client_id", "path", "sentence"}
        fields = set(reader.fieldnames or [])
        missing = sorted(required - fields)
        if missing:
            raise ValueError(f"train.tsv missing required columns: {missing}")
        seen_paths: set[str] = set()
        for line_number, row in enumerate(reader, 2):
            client_id = (row.get("client_id") or "").strip()
            relative = (row.get("path") or "").strip()
            sentence = (row.get("sentence") or "").strip()
            if not client_id or not relative or not sentence:
                raise ValueError(f"train.tsv line {line_number}: empty client_id/path/sentence")
            if relative in seen_paths:
                raise ValueError(f"train.tsv line {line_number}: duplicate clip path")
            seen_paths.add(relative)
            rows.append({
                "client_id": client_id,
                "path": relative,
                "sentence": sentence,
            })
    return rows


def validate_wav(path: Path) -> tuple[int, float]:
    with wave.open(str(path), "rb") as audio:
        channels = audio.getnchannels()
        width = audio.getsampwidth()
        rate = audio.getframerate()
        frames = audio.getnframes()
    if channels != 1 or width != 2 or rate != 16_000 or frames <= 0:
        raise ValueError(
            f"Expected non-empty 16 kHz mono PCM-16 WAV; got channels={channels}, "
            f"sample_width={width}, rate={rate}, frames={frames}"
        )
    return frames, frames / rate


def convert_to_wav(source: Path, destination: Path) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required; install it locally before staging")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".partial.wav")
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(source), "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", "-f", "wav", str(temporary),
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "ffmpeg conversion failed")
        validate_wav(temporary)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def parse_language_root(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use --language-root LOCALE=PATH, e.g. hi=/data/cv28/hi")
    locale, root = value.split("=", 1)
    locale = locale.strip().lower()
    if locale not in RELEASES:
        raise argparse.ArgumentTypeError(f"Unsupported locale {locale!r}; choose {', '.join(RELEASES)}")
    if not root.strip():
        raise argparse.ArgumentTypeError("Release directory path cannot be empty")
    return locale, Path(root.strip()).expanduser().resolve()


def select_rows(
    rows: list[dict[str, str]],
    *,
    locale: str,
    secret: bytes,
    max_clips: int,
    max_clips_per_speaker: int,
) -> list[dict[str, str]]:
    ranked = sorted(
        rows,
        key=lambda row: hmac_hex(secret, "cv28-sample", locale + "\0" + row["path"]),
    )
    if max_clips_per_speaker > 0:
        selected: list[dict[str, str]] = []
        per_speaker: Counter[str] = Counter()
        for row in ranked:
            key = opaque_speaker_key(row["client_id"], secret)
            if per_speaker[key] >= max_clips_per_speaker:
                continue
            selected.append(row)
            per_speaker[key] += 1
        ranked = selected
    if max_clips > 0:
        ranked = ranked[:max_clips]
    return ranked


def stage(
    language_roots: list[tuple[str, Path]],
    output_root: Path,
    *,
    secret: bytes,
    max_clips_per_language: int = 0,
    max_clips_per_speaker: int = 0,
    terms_reviewed: bool = False,
    historical_exposure_ledger: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    if not terms_reviewed:
        raise ValueError(
            "Review and accept the exact Mozilla Data Collective release terms first; "
            "then pass --confirm-mcd-terms-reviewed. The tool cannot accept terms for you."
        )
    if len(secret) < 32:
        raise ValueError("HMAC secret must contain at least 32 bytes")
    ledger = load_historical_exposure_ledger(historical_exposure_ledger, secret)
    if not language_roots:
        raise ValueError("Provide at least one --language-root")
    locales = [locale for locale, _ in language_roots]
    if len(locales) != len(set(locales)):
        raise ValueError("Each language locale may be supplied only once")
    output_root = output_root.expanduser().resolve()
    manifests_dir = output_root / "manifests"
    audio_root = output_root / "audio"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    audio_root.mkdir(parents=True, exist_ok=True)

    records_by_split: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    report_by_language: dict[str, Any] = {}
    global_audio_hashes: set[str] = set()
    global_speaker_split: dict[str, str] = {}
    excluded_speaker_keys: set[str] = set()
    excluded_speaker_rows: Counter[str] = Counter()
    excluded_clip_hash_rows: Counter[str] = Counter()

    for locale, release_root in language_roots:
        if locale not in RELEASES:
            raise ValueError(f"Unsupported locale: {locale}")
        release_root = release_root.resolve()
        metadata = release_root / "train.tsv"
        clips_dir = release_root / "clips"
        if not clips_dir.is_dir():
            raise FileNotFoundError(f"Missing clips directory for locale {locale}: {clips_dir}")
        source_rows = read_publisher_train_rows(metadata)

        # Audit every eligible publisher-TRAIN audio file before sampling. This
        # catches exact audio reuse even when an opaque contributor token differs.
        # Known CV19 TEST contributor tokens are excluded across all locales first.
        eligible_rows: list[dict[str, str]] = []
        for row in source_rows:
            speaker_key = opaque_speaker_key(row["client_id"], secret)
            if speaker_key in ledger["speaker_keys"]:
                excluded_speaker_keys.add(speaker_key)
                excluded_speaker_rows[locale] += 1
                continue
            source_audio = safe_clip_path(clips_dir, row["path"])
            source_hash = sha256_file(source_audio)
            if source_hash in ledger["clip_hashes"]:
                excluded_clip_hash_rows[locale] += 1
                continue
            eligible = dict(row)
            eligible["_source_audio_sha256"] = source_hash
            eligible_rows.append(eligible)

        selected_rows = select_rows(
            eligible_rows, locale=locale, secret=secret,
            max_clips=max_clips_per_language,
            max_clips_per_speaker=max_clips_per_speaker,
        )
        language_info = RELEASES[locale]
        metadata_hash = sha256_file(metadata)
        split_counts: Counter[str] = Counter()
        split_speakers: dict[str, set[str]] = {split: set() for split in SPLITS}
        split_seconds: Counter[str] = Counter()
        language_records: list[dict[str, Any]] = []
        seen_record_ids: set[str] = set()

        for row in selected_rows:
            speaker_key = opaque_speaker_key(row["client_id"], secret)
            split = split_from_speaker_key(speaker_key, secret)
            previous_split = global_speaker_split.setdefault(speaker_key, split)
            if previous_split != split:
                raise RuntimeError("An opaque client grouping key was assigned to multiple splits")

            source_audio = safe_clip_path(clips_dir, row["path"])
            source_hash = row["_source_audio_sha256"]
            if source_hash in ledger["clip_hashes"] or speaker_key in ledger["speaker_keys"]:
                raise RuntimeError("Historical CV19 TEST exposure escaped the pre-sampling filter")
            record_id = hmac_hex(
                secret, "cv28-record",
                locale + "\0" + DATASET_VERSION + "\0" + row["path"],
            )
            if record_id in seen_record_ids:
                raise ValueError(f"Duplicate record identifier in locale {locale}")
            seen_record_ids.add(record_id)
            wav_name = record_id[:32] + ".wav"
            wav_path = audio_root / locale / wav_name
            if wav_path.exists() and not overwrite:
                raise FileExistsError(
                    f"Refusing to reuse/overwrite an existing staged WAV: {wav_path}; "
                    "rerun with --overwrite only after checking the source release"
                )
            convert_to_wav(source_audio, wav_path)
            frames, duration = validate_wav(wav_path)
            audio_hash = sha256_file(wav_path)
            if audio_hash in global_audio_hashes:
                raise ValueError("Duplicate converted audio content found across staged languages")
            global_audio_hashes.add(audio_hash)

            language_record = {
                "record_id": record_id,
                "dataset": "Mozilla Common Voice Scripted Speech 28.0",
                "dataset_version": DATASET_VERSION,
                "dataset_release_id": language_info["dataset_id"],
                "dataset_release_url": language_info["url"],
                "language": locale,
                "language_name": language_info["name"],
                "model_language_code": language_info["model_language_code"],
                "audio": wav_path.relative_to(output_root).as_posix(),
                "audio_sha256": audio_hash,
                "source_audio_sha256": source_hash,
                "historical_exposure_ledger_sha256": ledger["sha256"],
                "text": row["sentence"],
                "speaker_key_hmac_sha256": speaker_key,
                "split": split,
                "source_split": "publisher_train_pool",
                "split_derivation": "opaque_client_id_hmac_partition_80_10_10",
                "license": LICENSE,
                "license_source": language_info["url"],
                "license_status": "operator_reviewed_cc0_and_dataset_restrictions",
                "terms_reviewed_by_operator": True,
                "audio_sample_rate_hz": 16_000,
                "audio_channels": 1,
                "audio_sample_width_bytes": 2,
                "duration_seconds": round(duration, 6),
                "source_metadata_sha256": metadata_hash,
                "source_clip_key_hmac_sha256": hmac_hex(secret, "cv28-source", locale + "\0" + row["path"]),
                "speaker_grouping": "opaque_hashed_client_id_only_no_identity_inference",
            }
            language_records.append(language_record)
            records_by_split[split].append(language_record)
            split_counts[split] += 1
            split_speakers[split].add(speaker_key)
            split_seconds[split] += duration

        report_by_language[locale] = {
            "language": language_info["name"],
            "dataset_release_id": language_info["dataset_id"],
            "publisher_metadata_sha256": metadata_hash,
            "publisher_train_rows_in_source_tsv": len(source_rows),
            "rows_excluded_by_historical_speaker": excluded_speaker_rows[locale],
            "rows_excluded_by_historical_audio_hash": excluded_clip_hash_rows[locale],
            "rows_after_historical_exclusion": len(eligible_rows),
            "rows_selected": len(selected_rows),
            "rows_staged": len(language_records),
            "rows_by_split": {s: split_counts[s] for s in SPLITS},
            "speakers_by_split": {s: len(split_speakers[s]) for s in SPLITS},
            "audio_hours_by_split": {s: round(split_seconds[s] / 3600, 6) for s in SPLITS},
            "sampling": {
                "max_clips_per_language": max_clips_per_language,
                "max_clips_per_speaker": max_clips_per_speaker,
                "selection": "deterministic HMAC ranking, not first-N row truncation",
            },
        }

    all_speakers = {
        split: {r["speaker_key_hmac_sha256"] for r in records_by_split[split]}
        for split in SPLITS
    }
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        overlap = all_speakers[left] & all_speakers[right]
        if overlap:
            raise RuntimeError(f"Cross-language speaker leakage between {left} and {right}: {len(overlap)}")

    for split, records in records_by_split.items():
        manifest = manifests_dir / f"{split}.jsonl"
        if manifest.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing manifest: {manifest}")
        temporary = manifest.with_suffix(".jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(manifest)

    summary = {
        "status": "PASS",
        "dataset_version": DATASET_VERSION,
        "licenses": [LICENSE],
        "operator_confirmed_current_mcd_terms_and_restrictions": True,
        "historical_exposure_ledger_sha256": ledger["sha256"],
        "historical_exposure_source": ledger["source"],
        "historical_cv19_selected_clip_rows": ledger["selected_clip_row_count"],
        "historical_cv19_unique_audio_hashes": ledger["selected_unique_audio_hash_count"],
        "historical_cv19_speakers_excluded_by_hmac": ledger["excluded_speaker_count"],
        "cv19_speaker_tokens_matched_in_cv28": len(excluded_speaker_keys),
        "cv19_speaker_rows_excluded_from_cv28": dict(excluded_speaker_rows),
        "cv19_audio_hash_rows_excluded_from_cv28": dict(excluded_clip_hash_rows),
        "output_root": str(output_root),
        "rows_by_split": {s: len(records_by_split[s]) for s in SPLITS},
        "speakers_by_split": {s: len(all_speakers[s]) for s in SPLITS},
        "languages": report_by_language,
        "speaker_intersections": {"train_dev": 0, "train_test": 0, "dev_test": 0},
        "audio_sha256_unique_across_outputs": True,
        "raw_client_ids_written": False,
        "raw_source_paths_written": False,
        "hmac_key_written": False,
        "source_audio_embedded_or_redistributed": False,
        "restrictions": [
            "Never attempt to determine speaker identity.",
            "Never clone or imitate a contributor's voice.",
            "Never re-host or re-share the dataset or staged audio.",
            "Keep source audio, derived WAVs and manifests local; do not commit them to GitHub.",
        ],
        "manifests": {s: f"manifests/{s}.jsonl" for s in SPLITS},
        "source_files_read": ["train.tsv"],
        "publisher_dev_or_test_files_opened": False,
    }
    report_path = output_root / "staging_report.json"
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language-root", action="append", type=parse_language_root, required=True,
                        help="Repeat for each extracted locale: as=/path/to/release")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--max-clips-per-language", type=int, default=0,
                        help="0 stages all validated rows; a positive value makes a deterministic pilot sample")
    parser.add_argument("--max-clips-per-speaker", type=int, default=0,
                        help="0 means no cap; useful for balanced smoke tests")
    parser.add_argument("--speaker-hmac-env", default="SOVEREIGN_SPEAKER_HMAC_KEY")
    parser.add_argument("--historical-exposure-ledger", type=Path, required=True,
                        help="Private CV19 TEST exposure ledger generated locally; never commit it")
    parser.add_argument("--confirm-mcd-terms-reviewed", action="store_true",
                        help="You personally reviewed/accepted the exact release terms and restrictions")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.max_clips_per_language < 0 or args.max_clips_per_speaker < 0:
        parser.error("clip caps must be zero or positive")
    secret_text = os.environ.get(args.speaker_hmac_env, "")
    if len(secret_text.encode("utf-8")) < 32:
        parser.error(f"Set {args.speaker_hmac_env} to a private secret of at least 32 bytes")
    try:
        report = stage(
            args.language_root, Path(args.output_root),
            secret=secret_text.encode("utf-8"),
            max_clips_per_language=args.max_clips_per_language,
            max_clips_per_speaker=args.max_clips_per_speaker,
            terms_reviewed=args.confirm_mcd_terms_reviewed,
            historical_exposure_ledger=args.historical_exposure_ledger,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
