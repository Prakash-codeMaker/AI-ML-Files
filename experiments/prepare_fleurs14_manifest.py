#!/usr/bin/env python3
"""Materialize a bounded FLEURS 14-language train/validation subset for NeMo.

The tool deliberately cannot read the publisher test split. It writes local
WAV files plus NeMo-compatible JSONL manifests containing a language key for
the multilingual tokenizer. Full transcripts/audio are never logged or
uploaded by the companion smoke workflow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from fleurs14_manifest_contract import (
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_REVISION,
    FLEURS14_CONFIGS,
    language_key,
    validate_row,
    validate_split,
)


def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return cleaned[:100] or "sample"


def _audio_filename(ordinal: int, sample_id: str) -> str:
    """Return a collision-safe staged WAV filename.

    Prefixing the ordinal prevents two distinct dataset IDs that sanitize to
    the same filesystem-safe string from overwriting each other.
    """
    if isinstance(ordinal, bool) or ordinal < 0:
        raise ValueError("ordinal must be a non-negative integer")
    return f"{ordinal:05d}_{_safe_id(sample_id)}.wav"

def source_audio_identity(
    audio: dict, fallback_waveform: np.ndarray | None = None
) -> tuple[str, str]:
    """Return a hash and its provenance; never mistake an archive path for a file.

    Prefer exact source-file bytes. Streaming datasets can expose relative archive
    paths that are not locally readable; in that case use the canonical mono 16-kHz
    waveform fingerprint also used by the exclusion ledger, and label it clearly.
    """
    raw = audio.get("bytes")
    if raw is not None:
        return hashlib.sha256(bytes(raw)).hexdigest(), "source_file_bytes"
    source_path = audio.get("path")
    if source_path:
        path = Path(str(source_path))
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            return digest.hexdigest(), "source_file_bytes"
    if fallback_waveform is not None:
        canonical = np.ascontiguousarray(fallback_waveform, dtype=np.float32)
        return hashlib.sha256(canonical.tobytes()).hexdigest(), "normalized_16khz_waveform"
    raise ValueError(
        "FLEURS audio has neither original bytes nor a source path; "
        "refusing to create an unverifiable leakage-prevention manifest"
    )


def source_audio_sha256(audio: dict) -> str:
    """Backward-compatible source-file-only hash helper for contract tests."""
    return source_audio_identity(audio)[0]


def _load_exclusion_ledger(
    path: Path,
) -> tuple[dict, dict[str, set[str]], dict[str, set[str]], set[str], set[str]]:
    ledger_path = path.expanduser().resolve()
    if not ledger_path.is_file():
        raise FileNotFoundError(f"FLEURS exclusion ledger not found: {ledger_path}")
    ledger_bytes = ledger_path.read_bytes()
    ledger = json.loads(ledger_bytes.decode("utf-8"))
    if ledger.get("schema_version") != "1.0":
        raise ValueError("Unsupported FLEURS exclusion ledger schema")
    if ledger.get("dataset_id") != DATASET_ID or ledger.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("Exclusion ledger dataset ID/revision does not match the pinned FLEURS materializer")

    def load_groups(field: str) -> dict[str, set[str]]:
        raw_groups = ledger.get(field)
        if not isinstance(raw_groups, dict):
            raise ValueError(f"Exclusion ledger field {field!r} must be an object")
        groups: dict[str, set[str]] = {}
        for language, values in raw_groups.items():
            if language not in set(FLEURS14_CONFIGS.values()):
                raise ValueError(f"Unknown language key in exclusion ledger: {language}")
            if not isinstance(values, list):
                raise ValueError(f"Exclusion hashes for {language} must be a list")
            checked = set()
            for value in values:
                digest = str(value).lower()
                if not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise ValueError(f"Invalid SHA-256 in exclusion ledger for {language}")
                checked.add(digest)
            groups[language] = checked
        return groups

    def load_global(field: str) -> set[str]:
        values = ledger.get(field)
        if not isinstance(values, list):
            raise ValueError(f"Exclusion ledger field {field!r} must be a list")
        checked: set[str] = set()
        for value in values:
            digest = str(value).lower()
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"Invalid global SHA-256 in exclusion ledger field {field!r}")
            checked.add(digest)
        return checked

    validation = load_groups("validation_exposed_audio_hashes_by_language")
    publisher_test = load_groups("publisher_test_exposed_audio_sha256_by_language")
    validation_global = load_global("validation_exposed_audio_hashes_global")
    publisher_test_global = load_global("publisher_test_exposed_audio_sha256_global")
    return ledger, validation, publisher_test, validation_global, publisher_test_global


def is_excluded_source_audio(
    source_hash: str,
    waveform_hash: str,
    previous_validation_hashes: set[str],
    publisher_test_hashes: set[str],
    previous_validation_global_hashes: set[str] | None = None,
    publisher_test_global_hashes: set[str] | None = None,
) -> str | None:
    """Match original-file or waveform hashes locally and across all FLEURS languages."""
    previous_global = previous_validation_global_hashes or set()
    test_global = publisher_test_global_hashes or set()
    if (
        source_hash in publisher_test_hashes
        or waveform_hash in publisher_test_hashes
        or source_hash in test_global
        or waveform_hash in test_global
    ):
        return "publisher_test"
    if (
        source_hash in previous_validation_hashes
        or waveform_hash in previous_validation_hashes
        or source_hash in previous_global
        or waveform_hash in previous_global
    ):
        return "previous_validation"
    return None


def _audio_16k(audio: dict) -> np.ndarray:
    samples = np.asarray(audio["array"], dtype=np.float32)
    if samples.ndim == 2:
        if samples.shape[0] <= 8:
            samples = samples.mean(axis=0)
        else:
            samples = samples.mean(axis=1)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Decoded audio must be a non-empty mono waveform")
    source_rate = int(audio["sampling_rate"])
    if source_rate != 16000:
        import math
        divisor = math.gcd(source_rate, 16000)
        samples = resample_poly(samples, 16000 // divisor, source_rate // divisor).astype(np.float32)
    if not np.isfinite(samples).all():
        raise ValueError("Decoded audio contains non-finite samples")
    return np.clip(samples, -1.0, 1.0)


def select_language_configs(languages: tuple[str, ...] | None = None) -> dict[str, str]:
    """Return an allowlisted config subset by language code; default keeps all 14."""
    if languages is None:
        return dict(FLEURS14_CONFIGS)
    requested = tuple(str(item).strip().lower() for item in languages if str(item).strip())
    if not requested or len(set(requested)) != len(requested):
        raise ValueError("languages must be a non-empty unique subset of the FLEURS14 codes")
    allowed_codes = set(FLEURS14_CONFIGS.values())
    unknown = sorted(set(requested) - allowed_codes)
    if unknown:
        raise ValueError(f"Unsupported FLEURS language codes: {unknown}")
    selected = {config: code for config, code in FLEURS14_CONFIGS.items() if code in set(requested)}
    if set(selected.values()) != set(requested):
        raise ValueError("Could not resolve every requested FLEURS language")
    return selected


def materialize(
    *,
    split: str,
    max_examples_per_language: int,
    output_root: Path,
    exclusion_ledger_path: Path,
    languages: tuple[str, ...] | None = None,
) -> dict:
    split = validate_split(split)
    selected_configs = select_language_configs(languages)
    if isinstance(max_examples_per_language, bool) or not 1 <= max_examples_per_language <= 10000:
        raise ValueError("max_examples_per_language must be in [1, 10000]")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install datasets before materializing FLEURS") from exc

    (
        ledger,
        validation_exposures,
        publisher_test_exposures,
        validation_exposure_hashes_global,
        publisher_test_exposure_hashes_global,
    ) = _load_exclusion_ledger(exclusion_ledger_path)
    ledger_path = exclusion_ledger_path.expanduser().resolve()
    ledger_sha256 = hashlib.sha256(ledger_path.read_bytes()).hexdigest()
    audio_root = output_root / "audio" / split
    manifest_root = output_root / "manifests" / split
    audio_root.mkdir(parents=True, exist_ok=True)
    manifest_root.mkdir(parents=True, exist_ok=True)

    report = {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": DATASET_LICENSE,
        "split": split,
        "max_examples_per_language": max_examples_per_language,
        "publisher_test_split_accessed": False,
        "publisher_test_split_materialized_or_audio_read": False,
        "historical_publisher_test_exclusion_hash_metadata_loaded": True,
        "historical_publisher_test_audio_or_text_read": False,
        "exclusion_ledger_sha256": ledger_sha256,
        "exclusion_ledger_counts": ledger.get("counts", {}),
        "global_validation_exposure_hash_count": len(validation_exposure_hashes_global),
        "global_publisher_test_exposure_hash_count": len(publisher_test_exposure_hashes_global),
        "exclusion_policy": (
            "Exclude prior validation and publisher TEST source-audio hashes from both TRAIN and DEV materialization."
        ),
        "languages": {},
    }

    for config_name, lang in selected_configs.items():
        dataset = load_dataset(
            DATASET_ID,
            config_name,
            split=split,
            streaming=True,
            revision=DATASET_REVISION,
        )
        language_audio = audio_root / lang
        language_audio.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_root / f"{lang}.jsonl"
        count = 0
        seconds = 0.0
        seen_source_hashes: set[str] = set()
        seen_waveform_hashes: set[str] = set()
        seen_wav_hashes: set[str] = set()
        excluded_previous_validation = 0
        excluded_publisher_test = 0
        previous_validation_hashes = validation_exposures.get(lang, set())
        publisher_test_hashes = publisher_test_exposures.get(lang, set())

        with manifest_path.open("w", encoding="utf-8") as manifest:
            for row in dataset:
                checked = validate_row(row, config_name, split)
                waveform = _audio_16k(row["audio"])
                source_hash, source_hash_kind = source_audio_identity(
                    row["audio"], fallback_waveform=waveform
                )
                waveform_hash = hashlib.sha256(
                    np.ascontiguousarray(waveform, dtype=np.float32).tobytes()
                ).hexdigest()
                exposure_class = is_excluded_source_audio(
                    source_hash,
                    waveform_hash,
                    previous_validation_hashes,
                    publisher_test_hashes,
                    validation_exposure_hashes_global,
                    publisher_test_exposure_hashes_global,
                )
                if exposure_class == "publisher_test":
                    excluded_publisher_test += 1
                    continue
                if exposure_class == "previous_validation":
                    excluded_previous_validation += 1
                    continue
                if source_hash in seen_source_hashes or waveform_hash in seen_waveform_hashes:
                    continue
                duration = len(waveform) / 16000.0
                if not (0.2 <= duration <= 30.0):
                    continue
                wav_path = language_audio / _audio_filename(count, checked["sample_id"])
                sf.write(wav_path, waveform, 16000, subtype="PCM_16")
                audio_sha = hashlib.sha256(wav_path.read_bytes()).hexdigest()
                if audio_sha in seen_wav_hashes:
                    wav_path.unlink(missing_ok=True)
                    continue
                seen_source_hashes.add(source_hash)
                seen_waveform_hashes.add(waveform_hash)
                seen_wav_hashes.add(audio_sha)
                item = {
                    "audio_filepath": str(wav_path),
                    "duration": round(duration, 6),
                    "text": checked["text"],
                    "lang": lang,
                    "id": checked["sample_id"],
                    "audio_sha256": audio_sha,
                    "source_audio_sha256": source_hash,
                    "source_audio_hash_kind": source_hash_kind,
                    "source_waveform_sha256": waveform_hash,
                    "exclusion_ledger_sha256": ledger_sha256,
                    "dataset": DATASET_ID,
                    "dataset_revision": DATASET_REVISION,
                    "source_split": split,
                    "license": DATASET_LICENSE,
                }
                manifest.write(json.dumps(item, ensure_ascii=False) + "\n")
                count += 1
                seconds += duration
                if count >= max_examples_per_language:
                    break

        if count == 0:
            raise RuntimeError(f"No valid FLEURS rows materialized for {config_name}")
        report["languages"][lang] = {
            "config": config_name,
            "examples": count,
            "audio_hours": round(seconds / 3600.0, 6),
            "manifest": str(manifest_path),
            "unique_audio_hashes": len(seen_wav_hashes),
            "unique_source_audio_hashes": len(seen_source_hashes),
            "unique_source_waveform_hashes": len(seen_waveform_hashes),
            "excluded_previous_validation_rows": excluded_previous_validation,
            "excluded_publisher_test_rows": excluded_publisher_test,
            "nemo_language_key": language_key(config_name),
        }

    report["total_examples"] = sum(x["examples"] for x in report["languages"].values())
    report["total_audio_hours"] = round(
        sum(x["audio_hours"] for x in report["languages"].values()), 6
    )
    report["total_excluded_previous_validation_rows"] = sum(
        x["excluded_previous_validation_rows"] for x in report["languages"].values()
    )
    report["total_excluded_publisher_test_rows"] = sum(
        x["excluded_publisher_test_rows"] for x in report["languages"].values()
    )
    report["nemo_manifest_contract"] = (
        "audio_filepath,duration,text,lang,audio_sha256,source_audio_sha256,source_waveform_sha256,exclusion_ledger_sha256"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "validation"), required=True)
    parser.add_argument("--max-examples-per-language", type=int, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--exclusion-ledger", type=Path, required=True)
    parser.add_argument("--languages", default=None, help="Comma-separated FLEURS language codes; defaults to all 14.")
    args = parser.parse_args()

    report = materialize(
        split=args.split,
        max_examples_per_language=args.max_examples_per_language,
        output_root=args.output_root,
        exclusion_ledger_path=args.exclusion_ledger,
        languages=tuple(x.strip() for x in args.languages.split(",")) if args.languages else None,
    )
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    args.summary_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "dataset": report["dataset"],
        "revision": report["revision"],
        "split": report["split"],
        "languages": {
            lang: {"examples": v["examples"], "audio_hours": v["audio_hours"]}
            for lang, v in report["languages"].items()
        },
        "total_examples": report["total_examples"],
        "total_audio_hours": report["total_audio_hours"],
        "total_excluded_previous_validation_rows": report["total_excluded_previous_validation_rows"],
        "total_excluded_publisher_test_rows": report["total_excluded_publisher_test_rows"],
        "exclusion_ledger_sha256": report["exclusion_ledger_sha256"],
        "publisher_test_split_accessed": False,
        "publisher_test_split_materialized_or_audio_read": False,
        "historical_publisher_test_exclusion_hash_metadata_loaded": True,
        "historical_publisher_test_audio_or_text_read": False,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
