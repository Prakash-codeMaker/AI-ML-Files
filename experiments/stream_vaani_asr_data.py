#!/usr/bin/env python3
"""Stream a bounded, privacy-minimized Vaani train subset for Indic ASR.

Requires Hugging Face access to ARTPARK-IISc/Vaani and an accepted CC-BY-4.0
dataset request. Only the three target configs are read. Speaker IDs are
converted to project-secret HMACs; geography, demographics, image fields and
raw speaker IDs are discarded. Labelled and unlabelled pools are written to
separate manifests so pseudo-labels cannot leak into the gold evaluation set.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import unicodedata


CONFIGS = {"as": "audio/Assamese", "bn": "audio/Bengali", "or": "audio/Odia"}
DATASET_ID = "ARTPARK-IISc/Vaani"
DATASET_LICENSE = "CC-BY-4.0"
REQUIRED_ROW_FIELDS = ("audio", "isTranscriptionAvailable", "transcript", "speakerID", "UtteranceSequenceID")


def transcription_available(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().casefold() in {"true", "1", "yes", "y", "available"}


def clean_transcript(value) -> str:
    text = unicodedata.normalize("NFC", str(value or "")).strip()
    if text.casefold() in {"", "nan", "none", "null", "n/a"}:
        return ""
    return " ".join(text.split())


def speaker_hmac(source_dataset: str, speaker_id: str, salt: str) -> str:
    if not speaker_id.strip() or not salt:
        raise ValueError("speaker_id and a non-empty project speaker salt are required")
    message = f"{source_dataset}:{speaker_id}".encode("utf-8")
    return hmac.new(salt.encode("utf-8"), message, hashlib.sha256).hexdigest()


def select_pool(row: dict) -> tuple[str, str]:
    transcript = clean_transcript(row.get("transcript"))
    available = transcription_available(row.get("isTranscriptionAvailable"))
    if available and transcript:
        return "labelled", transcript
    return "unlabelled", ""



def inspect_row_schema(row: dict) -> dict:
    """Validate required Vaani keys and report structure only, never row values."""
    missing = [key for key in REQUIRED_ROW_FIELDS if key not in row]
    if missing:
        raise ValueError(f"Vaani schema is missing required fields: {missing}")
    audio = row.get("audio")
    if not isinstance(audio, dict):
        raise ValueError("Vaani audio field is not a decoded audio mapping")
    audio_fields = sorted(str(key) for key in audio.keys())
    if not {"array", "sampling_rate"}.issubset(audio):
        raise ValueError(
            "Vaani audio is not decoded to array/sampling_rate; "
            f"observed audio fields: {audio_fields}"
        )
    waveform = audio.get("array")
    shape = getattr(waveform, "shape", None)
    if shape is None:
        try:
            shape = (len(waveform),)
        except Exception:
            shape = ()
    return {
        "required_fields_present": True,
        "required_row_fields": list(REQUIRED_ROW_FIELDS),
        "audio_fields": audio_fields,
        "audio_sample_rate": int(audio["sampling_rate"]),
        "waveform_shape": [int(x) for x in shape],
        "field_names_only": True,
        "row_values_logged": False,
    }


def inspect_dataset_schemas() -> dict:
    """Read one streamed TRAIN row per target config; save/transcribe no audio."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install datasets and huggingface_hub before inspecting Vaani") from exc
    schemas = {}
    for language, config in CONFIGS.items():
        dataset = load_dataset(
            DATASET_ID, config, split="train", streaming=True, token=True
        )
        first_row = next(iter(dataset), None)
        if first_row is None:
            raise RuntimeError(f"Vaani TRAIN config {config!r} returned no rows")
        schemas[language] = {
            "config": config,
            **inspect_row_schema(first_row),
        }
    return {
        "status": "schema_preflight_completed",
        "dataset": DATASET_ID,
        "source_split": "train",
        "languages": schemas,
        "audio_downloaded_to_disk": False,
        "transcripts_persisted": False,
        "speaker_ids_persisted": False,
        "row_values_logged": False,
    }


def validate_audio_record(row: dict) -> tuple[list, int]:
    audio = row.get("audio")
    if not isinstance(audio, dict) or "array" not in audio or "sampling_rate" not in audio:
        raise ValueError("Vaani row has no decoded audio array")
    rate = int(audio["sampling_rate"])
    samples = audio["array"]
    if rate <= 0 or samples is None:
        raise ValueError("Vaani audio sample rate/waveform is invalid")
    return samples, rate


def write_audio(samples, sample_rate: int, destination: Path) -> tuple[str, float]:
    try:
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise RuntimeError("Install numpy, scipy and soundfile to extract audio") from exc

    waveform = np.asarray(samples, dtype=np.float32)
    if waveform.ndim == 2:
        if waveform.shape[0] <= 8:
            waveform = waveform.mean(axis=0)
        else:
            waveform = waveform.mean(axis=1)
    if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("Vaani audio must be a finite non-empty waveform")
    if sample_rate != 16000:
        import math
        divisor = math.gcd(sample_rate, 16000)
        waveform = resample_poly(waveform, 16000 // divisor, sample_rate // divisor).astype(np.float32)
    waveform = np.clip(waveform, -1.0, 1.0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, waveform, 16000, subtype="PCM_16")
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    duration = len(waveform) / 16000.0
    return digest, duration


def extract(
    output_root: Path,
    *,
    max_labelled: int,
    max_unlabelled: int,
    speaker_salt: str,
) -> dict:
    if max_labelled < 0 or max_unlabelled < 0 or max_labelled + max_unlabelled == 0:
        raise ValueError("At least one positive per-language quota is required")
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install datasets and huggingface_hub before extracting Vaani") from exc

    output_root = output_root.expanduser().resolve()
    audio_root = output_root / "audio"
    manifests = {
        "labelled": output_root / "manifests" / "train_labelled.jsonl",
        "unlabelled": output_root / "manifests" / "train_unlabelled.jsonl",
    }
    for path in manifests.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": DATASET_ID,
        "license": DATASET_LICENSE,
        "source_split": "train",
        "languages": {},
        "raw_speaker_ids_persisted": False,
        "geography_or_demographics_persisted": False,
        "image_fields_persisted": False,
        "speaker_group_hash": "HMAC-SHA256(project secret; source dataset + speakerID)",
    }
    labelled_counts, unlabelled_counts = {}, {}
    schema_reports = {}
    seen_audio_hashes_global = set()
    seen_audio_hashes_by_language = {language: set() for language in CONFIGS}

    with manifests["labelled"].open("w", encoding="utf-8") as labelled_out, \
         manifests["unlabelled"].open("w", encoding="utf-8") as unlabelled_out:
        for language, config in CONFIGS.items():
            dataset = load_dataset(
                DATASET_ID, config, split="train", streaming=True, token=True
            )
            labelled_count = unlabelled_count = excluded = 0
            schema_checked = False
            for row in dataset:
                if not schema_checked:
                    schema_reports[language] = inspect_row_schema(row)
                    schema_checked = True
                pool, transcript = select_pool(row)
                if pool == "labelled" and labelled_count >= max_labelled:
                    if unlabelled_count >= max_unlabelled:
                        break
                    continue
                if pool == "unlabelled" and unlabelled_count >= max_unlabelled:
                    if labelled_count >= max_labelled:
                        break
                    continue
                audio_id, speaker = str(row.get("UtteranceSequenceID", "")), str(row.get("speakerID", ""))
                if not audio_id or not speaker:
                    excluded += 1
                    continue
                # Stable within a given extract, but never persist the original speaker ID.
                speaker_group = speaker_hmac(DATASET_ID, speaker, speaker_salt)
                try:
                    samples, source_rate = validate_audio_record(row)
                except ValueError:
                    excluded += 1
                    continue
                temp_name = hashlib.sha256(
                    f"{language}:{audio_id}:{speaker_group}".encode("utf-8")
                ).hexdigest()
                audio_path = audio_root / language / f"{temp_name}.wav"
                digest, duration = write_audio(samples, source_rate, audio_path)
                if digest in seen_audio_hashes_global:
                    audio_path.unlink(missing_ok=True)
                    excluded += 1
                    continue
                seen_audio_hashes_global.add(digest)
                seen_audio_hashes_by_language[language].add(digest)
                if not 0.2 <= duration <= 30.0:
                    audio_path.unlink(missing_ok=True)
                    excluded += 1
                    continue
                target = labelled_out if pool == "labelled" else unlabelled_out
                target_row = {
                    "audio_filepath": str(audio_path),
                    "duration": round(duration, 6),
                    "lang": language,
                    "audio_sha256": digest,
                    "source_dataset": DATASET_ID,
                    "source_config": config,
                    "source_split": "train",
                    "source_license": DATASET_LICENSE,
                    "source_row_id": audio_id,
                    "speaker_group_hmac": speaker_group,
                    "pool": pool,
                }
                if pool == "labelled":
                    target_row["text"] = transcript
                    labelled_count += 1
                else:
                    unlabelled_count += 1
                target.write(json.dumps(target_row, ensure_ascii=False, sort_keys=True) + "\n")

            if not schema_checked:
                raise RuntimeError(f"Vaani TRAIN config {config!r} returned no rows")
            if labelled_count < max_labelled or unlabelled_count < max_unlabelled:
                # The Vaani config may not contain enough rows in one pool; report partial
                # counts explicitly rather than claiming the requested quota was met.
                pass
            labelled_counts[language] = labelled_count
            unlabelled_counts[language] = unlabelled_count
            report["languages"][language] = {
                "config": config,
                "labelled_examples": labelled_count,
                "unlabelled_examples": unlabelled_count,
                "excluded_invalid_or_duplicate": excluded,
                "unique_audio_hashes": len(seen_audio_hashes_by_language[language]),
                "schema_preflight": schema_reports.get(language, {}),
                "labelled_manifest": str(manifests["labelled"]),
                "unlabelled_manifest": str(manifests["unlabelled"]),
            }

    report["total_labelled_examples"] = sum(labelled_counts.values())
    report["total_unlabelled_examples"] = sum(unlabelled_counts.values())
    report["quotas_met"] = all(
        labelled_counts[lang] >= max_labelled and unlabelled_counts[lang] >= max_unlabelled
        for lang in CONFIGS
    )
    report["note"] = (
        "This is a bounded stream of TRAIN records only. The dataset card's 2,122 transcribed hours "
        "is global across all languages and is not a target-language quota. Keep data and manifests private; "
        "remove location/demographic/image metadata; maintain source attribution for CC-BY-4.0."
    )
    (output_root / "extraction_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def self_test() -> None:
    assert transcription_available(True)
    assert transcription_available("Yes")
    assert not transcription_available(False)
    assert not transcription_available("No")
    assert select_pool({"isTranscriptionAvailable":"true","transcript":"  ଓଡ଼ିଆ   ଭାଷା "}) == ("labelled","ଓଡ଼ିଆ ଭାଷା")
    assert select_pool({"isTranscriptionAvailable":"false","transcript":""}) == ("unlabelled","")
    h1 = speaker_hmac("dataset","speaker-1","secret")
    h2 = speaker_hmac("dataset","speaker-1","secret")
    h3 = speaker_hmac("dataset","speaker-1","other")
    assert h1 == h2 and h1 != h3
    schema = inspect_row_schema({
        "audio": {"array": [0.0, 0.1], "sampling_rate": 16000},
        "isTranscriptionAvailable": True,
        "transcript": "test",
        "speakerID": "synthetic-speaker",
        "UtteranceSequenceID": "synthetic-row",
    })
    assert schema["required_fields_present"] and schema["row_values_logged"] is False
    print({"self_test":"passed","target_configs":list(CONFIGS),"raw_speaker_ids_persisted":False})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--max-labelled-per-language", type=int, default=1000)
    parser.add_argument("--max-unlabelled-per-language", type=int, default=10000)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--schema-only", action="store_true", help="Inspect one streamed TRAIN row per target config; write no audio or transcripts.")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.schema_only:
        print(json.dumps(inspect_dataset_schemas(), ensure_ascii=False, sort_keys=True))
        return
    if args.output_root is None:
        parser.error("--output-root is required unless --self-test is used")
    salt = os.environ.get("SOVEREIGN_SPEAKER_HASH_SALT", "")
    if len(salt) < 24:
        parser.error("Set SOVEREIGN_SPEAKER_HASH_SALT to a random secret of at least 24 characters")
    report = extract(
        args.output_root,
        max_labelled=args.max_labelled_per_language,
        max_unlabelled=args.max_unlabelled_per_language,
        speaker_salt=salt,
    )
    print(json.dumps({
        "status":"completed",
        "total_labelled_examples":report["total_labelled_examples"],
        "total_unlabelled_examples":report["total_unlabelled_examples"],
        "quotas_met":report["quotas_met"],
        "raw_speaker_ids_persisted":False,
    },sort_keys=True))


if __name__ == "__main__":
    main()
