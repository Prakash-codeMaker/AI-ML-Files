"""Local IndicConformer inference engine.

The model is downloaded from Hugging Face on first use and then loaded from
the local cache. Audio is decoded locally through SoundFile and resampled to
16 kHz. No audio is uploaded by this package.
"""
from __future__ import annotations

import os
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

DEFAULT_MODEL_ID = "DictionLabs/indic-conformer-600m-multilingual"
# Pinned revision used in the current reproducible FLEURS experiment.
DEFAULT_MODEL_REVISION = "29ffe9553e78231c2e6e1aff8760620ee15d75ac"
TARGET_SAMPLE_RATE = 16_000
LONG_AUDIO_WARNING_SECONDS = 15.0

LANGUAGE_NAMES: dict[str, str] = {
    "as": "Assamese",
    "bn": "Bengali",
    "brx": "Bodo",
    "doi": "Dogri",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "kok": "Konkani",
    "ks": "Kashmiri",
    "mai": "Maithili",
    "ml": "Malayalam",
    "mni": "Manipuri",
    "mr": "Marathi",
    "ne": "Nepali",
    "or": "Odia",
    "pa": "Punjabi",
    "sa": "Sanskrit",
    "sat": "Santali",
    "sd": "Sindhi",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
}

@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str
    language_name: str
    model_id: str
    model_revision: str
    decoder: str
    sample_rate: int
    duration_seconds: float
    inference_seconds: float
    device: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable result."""
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        return data


def list_languages() -> list[dict[str, str]]:
    """Return supported language codes and names."""
    return [{"code": code, "name": name} for code, name in LANGUAGE_NAMES.items()]


def validate_language(language: str) -> str:
    code = (language or "").strip().lower()
    if code not in LANGUAGE_NAMES:
        available = ", ".join(f"{k} ({v})" for k, v in LANGUAGE_NAMES.items())
        raise ValueError(
            f"Unsupported language code {language!r}. Choose one of: {available}"
        )
    return code


def resolve_device(requested: str, torch_module: Any) -> str:
    """Resolve auto/cpu/cuda/mps without silently selecting an unavailable device."""
    choice = requested.strip().lower()
    if choice == "auto":
        if torch_module.cuda.is_available():
            return "cuda"
        mps = getattr(getattr(torch_module, "backends", None), "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
        return "cpu"
    if choice == "cuda" and not torch_module.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    if choice == "mps":
        mps = getattr(getattr(torch_module, "backends", None), "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("MPS was requested but is not available in this PyTorch build.")
    if choice not in {"cpu", "cuda", "mps"}:
        raise ValueError("Device must be one of: auto, cpu, cuda, mps.")
    return choice


def load_audio_16khz_mono(audio_path: str | Path) -> tuple[np.ndarray, float]:
    """Load audio locally, convert to mono float32 and resample to 16 kHz."""
    path = Path(audio_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file does not exist: {path}")
    try:
        audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:
        raise RuntimeError(
            "Could not decode this audio file. Use WAV, FLAC or another "
            "format supported by SoundFile; convert MP3/AAC with ffmpeg first."
        ) from exc

    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {path}")
    if sample_rate <= 0:
        raise ValueError(f"Invalid audio sample rate: {sample_rate}")

    # SoundFile uses [frames, channels].
    mono = np.mean(audio, axis=1, dtype=np.float32)
    if sample_rate != TARGET_SAMPLE_RATE:
        # Polyphase resampling avoids a runtime torchaudio backend dependency.
        from math import gcd

        divisor = gcd(int(sample_rate), TARGET_SAMPLE_RATE)
        mono = resample_poly(
            mono,
            TARGET_SAMPLE_RATE // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32, copy=False)

    mono = np.ascontiguousarray(mono, dtype=np.float32)
    duration = len(mono) / TARGET_SAMPLE_RATE
    return mono, float(duration)


def extract_transcript(output: Any) -> str:
    """Normalize the model's public return shapes into a transcript string."""
    if isinstance(output, str):
        text = output
    elif isinstance(output, (list, tuple)):
        pieces = [extract_transcript(item) for item in output]
        text = " ".join(piece for piece in pieces if piece)
    elif isinstance(output, dict):
        candidate = (
            output.get("text")
            or output.get("transcription")
            or output.get("prediction")
        )
        if candidate is None:
            raise TypeError(
                "The model returned a dictionary without text/transcription/prediction."
            )
        text = extract_transcript(candidate)
    elif hasattr(output, "text") and isinstance(output.text, str):
        text = output.text
    else:
        raise TypeError(
            f"Unsupported IndicConformer output type: {type(output).__name__}"
        )
    return " ".join(text.split())


class SovereignASR:
    """Load one local model instance and reuse it for multiple audio files."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        revision: str = DEFAULT_MODEL_REVISION,
        device: str = "auto",
        decoder: str = "ctc",
        local_files_only: bool = False,
    ) -> None:
        if decoder not in {"ctc", "rnnt"}:
            raise ValueError("Decoder must be 'ctc' or 'rnnt'.")
        self.model_id = model_id
        self.revision = revision
        self.decoder = decoder

        # Avoid Hugging Face telemetry by default. This does not disable the
        # one-time model-weight download required on first use.
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")

        try:
            import torch
            from transformers import AutoModel
        except ImportError as exc:
            raise RuntimeError(
                'ASR dependencies missing. Install with: pip install -e ".[asr]"'
            ) from exc

        self.device = resolve_device(device, torch)
        self._torch = torch

        try:
            self.model = AutoModel.from_pretrained(
                model_id,
                revision=revision,
                trust_remote_code=True,
                local_files_only=local_files_only,
            )
            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            raise RuntimeError(
                f"Could not load {model_id}@{revision}: {type(exc).__name__}: {exc}. "
                "Check model access, internet/cache availability, and the pinned "
                "Transformers/PyTorch/ONNX Runtime versions. The upstream "
                "AI4Bharat model repository may require accepting its Hugging Face "
                "access conditions."
            ) from exc

    def transcribe(
        self,
        audio_path: str | Path,
        language: str,
        decoder: str | None = None,
    ) -> TranscriptionResult:
        code = validate_language(language)
        selected_decoder = decoder or self.decoder
        if selected_decoder not in {"ctc", "rnnt"}:
            raise ValueError("Decoder must be 'ctc' or 'rnnt'.")

        samples, duration = load_audio_16khz_mono(audio_path)
        audio_tensor = self._torch.from_numpy(samples).unsqueeze(0).to(self.device)

        result_warnings: list[str] = []
        if duration > LONG_AUDIO_WARNING_SECONDS:
            result_warnings.append(
                "Audio exceeds 15 seconds. The model publisher reports possible "
                "word drops on continuous speech around/above 18 seconds. This "
                "starter CLI does not perform VAD segmentation; split long files "
                "at natural pauses and transcribe each segment separately."
            )
            warnings.warn(result_warnings[-1], RuntimeWarning, stacklevel=2)

        start = time.perf_counter()
        try:
            with self._torch.inference_mode():
                output = self.model(audio_tensor, code, selected_decoder)
            transcript = extract_transcript(output)
        except Exception as exc:
            raise RuntimeError(
                f"IndicConformer inference failed for language={code}, "
                f"decoder={selected_decoder}: {type(exc).__name__}: {exc}"
            ) from exc
        elapsed = time.perf_counter() - start

        return TranscriptionResult(
            text=transcript,
            language=code,
            language_name=LANGUAGE_NAMES[code],
            model_id=self.model_id,
            model_revision=self.revision,
            decoder=selected_decoder,
            sample_rate=TARGET_SAMPLE_RATE,
            duration_seconds=duration,
            inference_seconds=elapsed,
            device=self.device,
            warnings=tuple(result_warnings),
        )
