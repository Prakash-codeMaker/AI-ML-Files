#!/usr/bin/env python3
"""Minimal ctypes binding to TinyASR's official C API; no reimplementation."""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Any

import numpy as np


class TinyASRRuntimeError(RuntimeError):
    """Raised when the pinned native TinyASR runtime fails."""


class TinyASRPack:
    """One loaded quantized model pack. Instantiate one per language group."""

    API_VERSION = 10

    def __init__(
        self,
        library_path: str | Path,
        model_path: str | Path,
        vad_path: str | Path,
        *,
        threads: int = 4,
    ) -> None:
        if isinstance(threads, bool) or not 1 <= int(threads) <= 64:
            raise ValueError("threads must be between 1 and 64")
        self.library_path = Path(library_path).resolve()
        self.model_path = Path(model_path).resolve()
        self.vad_path = Path(vad_path).resolve()
        for path in (self.library_path, self.model_path, self.vad_path):
            if not path.is_file():
                raise FileNotFoundError(path)

        self.lib = ctypes.CDLL(str(self.library_path))
        self._bind()
        version = int(self.lib.sovereign_tinyasr_version())
        if version != self.API_VERSION:
            raise TinyASRRuntimeError(
                f"TinyASR C API version mismatch: expected {self.API_VERSION}, got {version}"
            )

        error = ctypes.create_string_buffer(1024)
        ptr = self.lib.sovereign_tinyasr_load(
            str(self.model_path).encode("utf-8"),
            str(self.vad_path).encode("utf-8"),
            int(threads),
            error,
            len(error),
        )
        if not ptr:
            detail = error.value.decode("utf-8", errors="replace").strip()
            raise TinyASRRuntimeError(detail or "TinyASR failed to load the model pack")
        self._model = ctypes.c_void_p(ptr)
        self._closed = False
        self.languages = self._read_languages()
        if not self.languages:
            self.close()
            raise TinyASRRuntimeError("TinyASR pack reports no language codes")

    def _bind(self) -> None:
        lib = self.lib
        lib.sovereign_tinyasr_version.argtypes = []
        lib.sovereign_tinyasr_version.restype = ctypes.c_uint32

        lib.sovereign_tinyasr_load.argtypes = [
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.sovereign_tinyasr_load.restype = ctypes.c_void_p

        lib.sovereign_tinyasr_lang_count.argtypes = [ctypes.c_void_p]
        lib.sovereign_tinyasr_lang_count.restype = ctypes.c_uint32
        lib.sovereign_tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.sovereign_tinyasr_lang.restype = ctypes.c_char_p
        lib.sovereign_tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.sovereign_tinyasr_free.restype = None

        lib.sovereign_tinyasr_file_new.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32,
            ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.sovereign_tinyasr_file_new.restype = ctypes.c_void_p
        lib.sovereign_tinyasr_file_push.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ]
        lib.sovereign_tinyasr_file_push.restype = None
        lib.sovereign_tinyasr_file_finish.argtypes = [ctypes.c_void_p]
        lib.sovereign_tinyasr_file_finish.restype = None
        lib.sovereign_tinyasr_file_next.argtypes = [ctypes.c_void_p]
        lib.sovereign_tinyasr_file_next.restype = ctypes.c_char_p
        lib.sovereign_tinyasr_file_free.argtypes = [ctypes.c_void_p]
        lib.sovereign_tinyasr_file_free.restype = None

    def _read_languages(self) -> tuple[str, ...]:
        count = int(self.lib.sovereign_tinyasr_lang_count(self._model))
        result = []
        for index in range(count):
            raw = self.lib.sovereign_tinyasr_lang(self._model, index)
            if raw:
                result.append(raw.decode("utf-8"))
        return tuple(result)

    @staticmethod
    def _drain(file_ptr: ctypes.c_void_p) -> list[str]:
        words: list[str] = []
        while True:
            raw = TinyASRPack._active_lib.sovereign_tinyasr_file_next(file_ptr)
            if raw is None:
                break
            try:
                events = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise TinyASRRuntimeError(f"Invalid JSON from TinyASR C API: {exc}") from exc
            if not isinstance(events, list):
                raise TinyASRRuntimeError("TinyASR file_next did not return a JSON array")
            for event in events:
                if not isinstance(event, dict) or not isinstance(event.get("text"), str):
                    raise TinyASRRuntimeError("TinyASR returned an unexpected file event")
                text = event["text"]
                if text:
                    words.append(text)
        return words

    # The native C API stores no per-file state in the model object. This
    # reference is used only while _drain is called synchronously.
    _active_lib: Any = None

    def transcribe(
        self,
        audio: np.ndarray,
        language: str,
        *,
        beam: int = 4,
        chunk_samples: int = 80_000,
    ) -> str:
        if self._closed or not self._model:
            raise TinyASRRuntimeError("TinyASR model pack is closed")
        language = str(language).strip()
        if language.lower() not in {x.lower() for x in self.languages}:
            raise ValueError(
                f"Language {language!r} is not in this TinyASR pack: {self.languages}"
            )
        if isinstance(beam, bool) or int(beam) not in (1, 2, 3, 4, 5, 6, 7, 8):
            raise ValueError("beam must be between 1 and 8 (4 is upstream default)")
        if chunk_samples < 1600:
            raise ValueError("chunk_samples must be at least 100 ms at 16 kHz")

        signal = np.asarray(audio, dtype=np.float32)
        if signal.ndim != 1 or signal.size == 0:
            raise ValueError("TinyASR expects a non-empty mono 1-D waveform")
        if not np.isfinite(signal).all():
            raise ValueError("TinyASR audio contains NaN or infinite samples")
        signal = np.ascontiguousarray(np.clip(signal, -1.0, 1.0), dtype=np.float32)

        error = ctypes.create_string_buffer(1024)
        file_value = self.lib.sovereign_tinyasr_file_new(
            self._model,
            language.encode("utf-8"),
            int(beam),
            error,
            len(error),
        )
        if not file_value:
            detail = error.value.decode("utf-8", errors="replace").strip()
            raise TinyASRRuntimeError(
                detail or f"TinyASR could not create a recognition for {language}"
            )
        file_ptr = ctypes.c_void_p(file_value)
        pieces: list[str] = []
        self.__class__._active_lib = self.lib
        try:
            for offset in range(0, signal.size, chunk_samples):
                chunk = np.ascontiguousarray(
                    signal[offset : offset + chunk_samples], dtype=np.float32
                )
                pointer = chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                self.lib.sovereign_tinyasr_file_push(
                    file_ptr, pointer, int(chunk.size)
                )
                pieces.extend(self._drain(file_ptr))
            self.lib.sovereign_tinyasr_file_finish(file_ptr)
            pieces.extend(self._drain(file_ptr))
        finally:
            self.lib.sovereign_tinyasr_file_free(file_ptr)
            self.__class__._active_lib = None

        # Upstream emits text segments/words. Joining with spaces preserves
        # word boundaries in Indic scripts; punctuation is normalized by the
        # shared SOVEREIGN evaluator in exactly the same way for all models.
        return " ".join(piece.strip() for piece in pieces if piece.strip()).strip()

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        if getattr(self, "_model", None):
            self.lib.sovereign_tinyasr_free(self._model)
            self._model = None
        self._closed = True

    def __enter__(self) -> "TinyASRPack":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
