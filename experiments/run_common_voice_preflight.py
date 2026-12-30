#!/usr/bin/env python3
"""Read-only Common Voice 19 test-split preflight for SOVEREIGN.

Resolves the public dataset repository to an immutable commit, then streams a
small sample from the Assamese, Bengali, Hindi and Odia test splits. Audio is
not decoded, transcripts/speaker IDs are never written to the artifact, and no
model inference or training is performed.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone

DATASET_ID = "fsicoli/common_voice_19_0"
LANGUAGES = ("as", "bn", "hi", "or")
SAMPLES_PER_LANGUAGE = 32


def main() -> int:
    try:
        from datasets import Audio, load_dataset
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise SystemExit(f"Missing preflight dependency: {exc}") from exc

    info = HfApi().dataset_info(DATASET_ID, repo_type="dataset")
    revision = info.sha
    if not revision or len(revision) != 40:
        raise RuntimeError(f"Could not resolve immutable dataset revision: {revision!r}")

    output = {
        "status": "completed",
        "dataset": DATASET_ID,
        "revision": revision,
        "license": "cc0-1.0",
        "split": "test",
        "streaming_sample_per_language": SAMPLES_PER_LANGUAGE,
        "languages": {},
        "limitations": [
            "This is a data-access preflight only; it is not an ASR benchmark.",
            "Only a bounded streaming sample is inspected.",
            "Common Voice is prompted/read speech, not spontaneous conversation.",
            "Possible training-data overlap for ASR models is unknown.",
            "The dataset mirror is unofficial; provenance and split mapping must be reviewed before a formal benchmark.",
        ],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    for language in LANGUAGES:
        stream = load_dataset(
            DATASET_ID,
            language,
            split="test",
            streaming=True,
            revision=revision,
            trust_remote_code=True,
        )
        if "audio" not in stream.features:
            raise RuntimeError(f"{language}: no audio feature in test split")
        stream = stream.cast_column("audio", Audio(decode=False))

        seen = 0
        speakers = Counter()
        missing_speaker = 0
        missing_audio = 0
        missing_text = 0
        audio_bytes = 0
        for row in stream:
            seen += 1
            speaker = str(row.get("client_id") or "").strip()
            if speaker:
                speakers[speaker] += 1
            else:
                missing_speaker += 1
            if not str(row.get("sentence") or "").strip():
                missing_text += 1
            audio = row.get("audio") or {}
            payload = audio.get("bytes") if isinstance(audio, dict) else None
            path = audio.get("path") if isinstance(audio, dict) else None
            if payload:
                audio_bytes += len(payload)
            elif not path:
                missing_audio += 1
            if seen >= SAMPLES_PER_LANGUAGE:
                break

        if seen < SAMPLES_PER_LANGUAGE:
            raise RuntimeError(
                f"{language}: test split yielded only {seen} rows; "
                f"expected at least {SAMPLES_PER_LANGUAGE}"
            )
        if missing_audio or missing_text or missing_speaker:
            raise RuntimeError(
                f"{language}: invalid sample rows: audio={missing_audio}, "
                f"text={missing_text}, speaker={missing_speaker}"
            )
        if len(speakers) < 8:
            raise RuntimeError(
                f"{language}: only {len(speakers)} distinct speakers in "
                f"{seen} streamed rows; not enough for speaker-aware sampling"
            )

        output["languages"][language] = {
            "sample_rows": seen,
            "unique_speakers_in_sample": len(speakers),
            "max_rows_from_one_speaker": max(speakers.values()),
            "rows_with_audio": seen - missing_audio,
            "rows_with_reference_text": seen - missing_text,
            "rows_with_speaker_id": seen - missing_speaker,
            "audio_bytes_materialized": audio_bytes,
            "speaker_id_feature": "client_id",
            "reference_feature": "sentence",
            "audio_feature": "audio",
        }

    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
