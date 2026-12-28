"""Low-level Odia IndicConformer CTC INT8 inference.

Model source: AI4Bharat IndicConformer CTC.
ONNX export: sulabhkatiyar/openflow-odia-asr-onnx.
INT8 conversion: sachinmallick/openflow-odia-asr-int8.
Feature extraction and CTC collapse follow the MIT-licensed Vaani reference.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400
N_MELS = 80


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _hz_to_mel(frequency):
    frequency = np.asarray(frequency, dtype=np.float64)
    linear = frequency / (200.0 / 3)
    log_region = frequency >= 1000.0
    return np.where(
        log_region,
        15.0 + np.log(np.maximum(frequency, 1e-10) / 1000.0) / (np.log(6.4) / 27.0),
        linear,
    )


def _mel_to_hz(mel):
    mel = np.asarray(mel, dtype=np.float64)
    linear = mel * (200.0 / 3)
    log_region = mel >= 15.0
    return np.where(
        log_region,
        1000.0 * np.exp((np.log(6.4) / 27.0) * (mel - 15.0)),
        linear,
    )


def _build_mel_filters():
    mel_points = np.linspace(_hz_to_mel(0.0), _hz_to_mel(8000.0), N_MELS + 2)
    hz_points = _mel_to_hz(mel_points)
    fft_frequencies = np.linspace(0.0, SAMPLE_RATE / 2, 1 + N_FFT // 2)
    ramps = hz_points[:, None] - fft_frequencies[None, :]
    differences = np.diff(hz_points)
    lower = -ramps[:-2] / differences[:-1, None]
    upper = ramps[2:] / differences[1:, None]
    return (
        np.maximum(0.0, np.minimum(lower, upper))
        * (2.0 / (hz_points[2:] - hz_points[:-2]))[:, None]
    ).astype(np.float32)


_FILTERS = _build_mel_filters()
_WINDOW = np.zeros(N_FFT, dtype=np.float32)
_window_slice = slice((N_FFT - WIN_LENGTH) // 2, (N_FFT - WIN_LENGTH) // 2 + WIN_LENGTH)
_WINDOW[_window_slice] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN_LENGTH) / WIN_LENGTH)


def extract_features(audio: np.ndarray) -> np.ndarray:
    """Compute the pinned export's 80-bin normalized log-mel features."""
    waveform = np.asarray(audio, dtype=np.float32).reshape(-1)
    if waveform.size == 0:
        raise ValueError("Odia audio waveform is empty")
    emphasized = np.empty_like(waveform)
    emphasized[0] = waveform[0]
    emphasized[1:] = waveform[1:] - 0.97 * waveform[:-1]
    padded = np.pad(emphasized, N_FFT // 2)
    frame_count = 1 + (len(padded) - N_FFT) // HOP_LENGTH
    indices = np.arange(N_FFT)[None, :] + HOP_LENGTH * np.arange(frame_count)[:, None]
    frames = padded[indices] * _WINDOW
    power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    log_mel = np.log(_FILTERS @ power.T + 2 ** -24)
    normalized = (log_mel - log_mel.mean(axis=1, keepdims=True)) / (
        log_mel.std(axis=1, ddof=1, keepdims=True) + 1e-5
    )
    return normalized.astype(np.float32)


def _ctc_greedy(token_ids, vocabulary: list[str]) -> str:
    blank_id = len(vocabulary)
    output = []
    previous = -1
    for item in token_ids:
        token = int(item)
        if token != previous and token < blank_id:
            output.append(vocabulary[token])
        previous = token
    return "".join(output).replace("▁", " ").strip()


def load_odia_model(
    *,
    threads: int,
    offline: bool,
    repo_id: str,
    revision: str,
    expected_sha256: dict[str, str],
) -> tuple[dict[str, Any], str]:
    import onnxruntime as ort
    from huggingface_hub import snapshot_download

    required = ["or/model.onnx", "or/vocab.json"]
    directory = Path(snapshot_download(
        repo_id=repo_id,
        revision=revision,
        allow_patterns=required,
        local_files_only=offline,
    ))
    for filename in required:
        expected = expected_sha256.get(filename)
        if not expected:
            raise RuntimeError(f"No SHA-256 pin configured for Odia asset {filename}")
        actual = _sha256(directory / filename)
        if actual != expected:
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: expected {expected}, got {actual}"
            )

    vocabulary = json.loads((directory / "or/vocab.json").read_text(encoding="utf-8"))
    if not isinstance(vocabulary, list) or not vocabulary or not all(
        isinstance(token, str) for token in vocabulary
    ):
        raise RuntimeError("Unexpected Odia CTC vocabulary format")

    allowed_tokens = [
        all(character == "▁" or 0x0B00 <= ord(character) <= 0x0B7F for character in piece)
        and piece != "<unk>"
        for piece in vocabulary
    ] + [True]
    token_mask = np.where(allowed_tokens, 0.0, -np.inf).astype(np.float32)

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(directory / "or/model.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return {
        "session": session,
        "vocabulary": vocabulary,
        "token_mask": token_mask,
    }, str(directory)


def transcribe_odia(model: dict[str, Any], audio: np.ndarray) -> str:
    features = extract_features(audio)
    outputs = model["session"].run(
        None,
        {
            "audio_signal": features[None, :, :],
            "length": np.asarray([features.shape[1]], dtype=np.int64),
        },
    )
    logits = np.asarray(outputs[0])[0] + model["token_mask"]
    return _ctc_greedy(logits.argmax(axis=-1), model["vocabulary"])
