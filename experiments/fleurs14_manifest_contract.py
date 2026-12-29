"""Pinned, testable contract for a FLEURS 14-language ASR training pilot.

Only publisher train/validation splits are permitted here. The test split is
intentionally absent from this module and the materializer.
"""
from __future__ import annotations

DATASET_ID = "google/fleurs"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
DATASET_LICENSE = "cc-by-4.0"

# Config -> SOVEREIGN / NeMo multilingual tokenizer language key.
FLEURS14_CONFIGS: dict[str, str] = {
    "as_in": "as",
    "bn_in": "bn",
    "gu_in": "gu",
    "hi_in": "hi",
    "kn_in": "kn",
    "ml_in": "ml",
    "mr_in": "mr",
    "ne_np": "ne",
    "or_in": "or",
    "pa_in": "pa",
    "sd_in": "sd",
    "ta_in": "ta",
    "te_in": "te",
    "ur_pk": "ur",
}
ALLOWED_SPLITS = frozenset({"train", "validation"})


def validate_split(split: str) -> str:
    if split not in ALLOWED_SPLITS:
        raise ValueError(
            "FLEURS materializer only permits train or validation; "
            "the publisher test split is locked and cannot be staged."
        )
    return split


def language_key(config_name: str) -> str:
    try:
        return FLEURS14_CONFIGS[config_name]
    except KeyError as exc:
        raise ValueError(f"FLEURS config is not in the 14-language allowlist: {config_name}") from exc


def validate_row(row: dict, config_name: str, split: str) -> dict:
    validate_split(split)
    lang = language_key(config_name)
    if not isinstance(row, dict):
        raise ValueError("FLEURS row must be a mapping")
    if "audio" not in row or not isinstance(row["audio"], dict):
        raise ValueError("FLEURS row is missing decoded audio")
    audio = row["audio"]
    if "array" not in audio or "sampling_rate" not in audio:
        raise ValueError("FLEURS audio must include array and sampling_rate")
    text = row.get("transcription")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("FLEURS row has an empty transcription")
    sample_id = row.get("id")
    if sample_id is None:
        raise ValueError("FLEURS row is missing its id")
    sample_rate = audio["sampling_rate"]
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError("FLEURS sampling_rate must be a positive integer")
    return {
        "sample_id": str(sample_id),
        "language": lang,
        "text": text.strip(),
        "sampling_rate": sample_rate,
    }
