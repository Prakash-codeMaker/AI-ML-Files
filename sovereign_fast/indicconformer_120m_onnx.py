"""CPU-only runtime for public per-language IndicConformer-120M CTC ONNX exports.

The model card specifies NeMo-compatible log-mel features and a native-script
BPE CTC decoder. Only one language model is resident at a time.
"""
from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
from typing import Any

REPO_ID = "sulabhkatiyar/indicconformer-120m-onnx"
REVISION = "16f1697d0631c9bb88e371fca24577efe0aa8617"
LANGUAGE_CODES = {
    "assamese": "as",
    "bengali": "bn",
    "gujarati": "gu",
    "hindi": "hi",
    "kannada": "kn",
    "malayalam": "ml",
    "marathi": "mr",
    "odia": "or",
    "punjabi": "pa",
    "tamil": "ta",
    "telugu": "te",
    "urdu": "ur",
}


def nemo_mel_spectrogram(audio: Any, librosa_module, np_module, sample_rate: int = 16000):
    """Return the exact [80, T] float32 preprocessing specified by the model card."""
    x = np_module.ascontiguousarray(np_module.asarray(audio, dtype=np_module.float32))
    if x.ndim != 1:
        raise ValueError("IndicConformer-120M expects mono one-dimensional audio")
    if x.size == 0:
        raise ValueError("IndicConformer-120M received empty audio")
    if not np_module.isfinite(x).all():
        raise ValueError("IndicConformer-120M audio contains non-finite samples")
    if x.size < 512:
        x = np_module.pad(x, (0, 512 - x.size))

    # NeMo pre-emphasis: retain the first sample, then x[t] - 0.97*x[t-1].
    emphasized = np_module.concatenate([
        x[:1],
        x[1:] - np_module.float32(0.97) * x[:-1],
    ]).astype(np_module.float32, copy=False)

    mel = librosa_module.feature.melspectrogram(
        y=emphasized,
        sr=sample_rate,
        n_fft=512,
        hop_length=160,
        win_length=400,
        n_mels=80,
        fmin=0,
        fmax=sample_rate / 2,
        norm="slaney",
        power=2.0,
    )
    log_mel = np_module.log(mel + 2 ** -24).astype(np_module.float32)
    mean = log_mel.mean(axis=1, keepdims=True)
    std = log_mel.std(axis=1, ddof=1, keepdims=True) + 1e-5
    normalized = ((log_mel - mean) / std).astype(np_module.float32)
    if normalized.ndim != 2 or normalized.shape[0] != 80:
        raise RuntimeError(f"Unexpected IndicConformer-120M feature shape: {normalized.shape}")
    if not np_module.isfinite(normalized).all():
        raise RuntimeError("IndicConformer-120M mel features are non-finite")
    return np_module.ascontiguousarray(normalized, dtype=np_module.float32)


def ctc_greedy_decode(logits: Any, vocab: list[str], np_module) -> str:
    """Greedy CTC decode; blank is the final id len(vocab), BPE ▁ marks spaces."""
    values = np_module.asarray(logits)
    if values.ndim == 3:
        if values.shape[0] != 1:
            raise ValueError("CTC greedy decoder expects batch size 1")
        values = values[0]
    if values.ndim != 2:
        raise ValueError(f"Expected [T,V] CTC logits, received {values.shape}")
    blank_id = len(vocab)
    if values.shape[-1] != blank_id + 1:
        raise ValueError(
            f"CTC output vocab dimension {values.shape[-1]} does not match "
            f"{blank_id} vocab items plus one blank"
        )
    token_ids = np_module.argmax(values, axis=-1)
    tokens: list[str] = []
    previous = -1
    for raw_id in token_ids:
        token_id = int(raw_id)
        if token_id != previous and token_id != blank_id:
            if token_id < 0 or token_id >= len(vocab):
                raise ValueError(f"CTC output contains out-of-range token id {token_id}")
            tokens.append(vocab[token_id])
        previous = token_id
    return "".join(tokens).replace("\u2581", " ").strip()


class IndicConformer120MCPU:
    """Lazy one-language-at-a-time ONNX Runtime backend, explicitly CPU-only."""

    def __init__(self, threads: int = 4, offline: bool = False):
        if not 1 <= int(threads) <= 64:
            raise ValueError("threads must be between 1 and 64")
        try:
            import numpy as np
            import librosa
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "IndicConformer-120M requires optional CPU dependencies: "
                "pip install -r sovereign_fast/requirements-indicconformer-120m.txt"
            ) from exc

        if "CPUExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX Runtime CPUExecutionProvider is unavailable")
        self._np = np
        self._librosa = librosa
        self._ort = ort
        self._hf_hub_download = hf_hub_download
        self.offline = bool(offline)
        self.threads = int(threads)
        self.session = None
        self.vocab: list[str] | None = None
        self.loaded_language: str | None = None
        self.model_path: str | None = None
        self.vocab_path: str | None = None
        self.model_load_seconds: dict[str, float] = {}
        self.model_file_bytes: dict[str, int] = {}
        self.session_options = ort.SessionOptions()
        self.session_options.intra_op_num_threads = self.threads
        self.session_options.inter_op_num_threads = 1
        self.session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self.session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    def load_language(self, language: str) -> str:
        language = str(language).strip().lower()
        code = LANGUAGE_CODES.get(language)
        if code is None:
            raise ValueError(
                f"IndicConformer-120M does not declare support for {language!r}; "
                f"choose one of {', '.join(LANGUAGE_CODES)}"
            )
        if self.session is not None and self.loaded_language == language:
            return str(self.model_path)

        # Keep at most one ~470 MB language-specific ONNX session resident.
        self.session = None
        self.vocab = None
        self.loaded_language = None
        self.model_path = None
        self.vocab_path = None
        gc.collect()

        started = time.perf_counter()
        model_path = self._hf_hub_download(
            repo_id=REPO_ID,
            filename=f"{code}/model.onnx",
            revision=REVISION,
            repo_type="model",
            local_files_only=self.offline,
        )
        vocab_path = self._hf_hub_download(
            repo_id=REPO_ID,
            filename=f"{code}/vocab.json",
            revision=REVISION,
            repo_type="model",
            local_files_only=self.offline,
        )
        with Path(vocab_path).open("r", encoding="utf-8") as handle:
            vocab = json.load(handle)
        if not isinstance(vocab, list) or not vocab or not all(isinstance(x, str) for x in vocab):
            raise ValueError(f"Invalid BPE vocabulary at {vocab_path}; expected a non-empty string list")

        session = self._ort.InferenceSession(
            str(model_path),
            sess_options=self.session_options,
            providers=["CPUExecutionProvider"],
        )
        providers = list(session.get_providers())
        if providers != ["CPUExecutionProvider"]:
            raise RuntimeError(f"IndicConformer-120M must use CPUExecutionProvider only; got {providers}")
        inputs = {item.name: item for item in session.get_inputs()}
        if not {"audio_signal", "length"}.issubset(inputs):
            raise RuntimeError(
                f"Unexpected IndicConformer-120M ONNX inputs: {sorted(inputs)}"
            )
        outputs = session.get_outputs()
        if not outputs:
            raise RuntimeError("IndicConformer-120M ONNX graph has no outputs")

        self.session = session
        self.vocab = vocab
        self.loaded_language = language
        self.model_path = str(model_path)
        self.vocab_path = str(vocab_path)
        self.model_load_seconds[language] = time.perf_counter() - started
        self.model_file_bytes[language] = Path(model_path).stat().st_size
        return self.model_path

    def transcribe(self, audio: Any, language: str) -> str:
        self.load_language(language)
        assert self.session is not None and self.vocab is not None
        mel = nemo_mel_spectrogram(audio, self._librosa, self._np, sample_rate=16000)
        mel_batch = mel[np_newaxis := None] if False else mel[None, :, :]
        mel_length = self._np.asarray([mel.shape[1]], dtype=self._np.int64)
        logits = self.session.run(
            None,
            {
                "audio_signal": self._np.ascontiguousarray(mel_batch, dtype=self._np.float32),
                "length": mel_length,
            },
        )[0]
        values = self._np.asarray(logits)
        if values.ndim != 3 or values.shape[0] != 1:
            raise RuntimeError(f"Unexpected CTC output shape from IndicConformer-120M: {values.shape}")
        # Model card documents approximately 4x time subsampling.
        valid_frames = min(values.shape[1], max(1, int(math.ceil(mel.shape[1] / 4))))
        return ctc_greedy_decode(values[:, :valid_frames, :], self.vocab, self._np)

    def close(self) -> None:
        self.session = None
        self.vocab = None
        self.loaded_language = None
        self.model_path = None
        self.vocab_path = None
        gc.collect()
