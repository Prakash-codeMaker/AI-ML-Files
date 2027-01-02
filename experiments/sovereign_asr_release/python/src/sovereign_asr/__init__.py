"""Offline-first speech recognition for Indian languages."""

from .engine import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    LANGUAGE_NAMES,
    SovereignASR,
    TranscriptionResult,
    list_languages,
)

__all__ = [
    "DEFAULT_MODEL_ID",
    "DEFAULT_MODEL_REVISION",
    "LANGUAGE_NAMES",
    "SovereignASR",
    "TranscriptionResult",
    "list_languages",
]

__version__ = "0.1.0"
