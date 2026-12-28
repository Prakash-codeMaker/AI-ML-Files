#!/usr/bin/env python3
"""Real FLEURS audio smoke test for the fast IndicConformer CLI path."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

from transcribe import FLEURS_LANGUAGES, INDICCONFORMER_LANGUAGES, main

TEST_BACKENDS = {
    "assamese": "indicconformer_int8",
    "gujarati": "indicconformer_int8",
    "urdu": "indicconformer_int8",
    "odia": "odia_int8",
}
SEED_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"


def first_audio(language: str):
    config, _ = FLEURS_LANGUAGES[language]
    dataset = load_dataset(
        "google/fleurs", name=config, split="validation",
        revision=SEED_REVISION, streaming=True,
    )
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000, decode=False))
    for row in dataset:
        if not (row.get("transcription") or row.get("raw_transcription")):
            continue
        payload = row.get("audio")
        if not isinstance(payload, dict):
            continue
        import soundfile as sf
        if payload.get("array") is not None:
            audio = np.asarray(payload["array"], dtype=np.float32)
            rate = int(payload.get("sampling_rate", 16000))
        elif payload.get("bytes") is not None:
            audio, rate = sf.read(io.BytesIO(payload["bytes"]), dtype="float32")
        elif payload.get("path"):
            audio, rate = sf.read(payload["path"], dtype="float32")
        else:
            continue
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if rate != 16000:
            from scipy.signal import resample_poly
            import math
            divisor = math.gcd(rate, 16000)
            audio = resample_poly(audio, 16000 // divisor, rate // divisor)
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if len(audio):
            return audio
    raise RuntimeError(f"No eligible {language} FLEURS validation clip found")


def main_test():
    if set(INDICCONFORMER_LANGUAGES) != {"assamese", "gujarati", "urdu"}:
        raise RuntimeError("IndicConformer fast-route allowlist changed unexpectedly")
    records = []
    with tempfile.TemporaryDirectory(prefix="sovereign-fast-ctc-") as tmp:
        for language, expected_backend in TEST_BACKENDS.items():
            audio = first_audio(language)
            wav = Path(tmp) / f"{language}.wav"
            sf.write(wav, audio, 16000, subtype="PCM_16")
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = main([
                    str(wav), "--language", language, "--mode", "fast",
                    "--threads", "2", "--json",
                ])
            if code != 0:
                raise RuntimeError(f"CLI failed for {language}: exit={code}")
            payload = json.loads(stdout.getvalue())
            result = payload["results"][0]
            if payload["route"]["backend"] != expected_backend:
                raise RuntimeError(f"{language} routed to unexpected backend {payload['route']}")
            if not result["transcript"].strip():
                raise RuntimeError(f"{language} produced an empty transcript")
            records.append({
                "language": language,
                "backend": result["backend"],
                "audio_seconds": result["audio_seconds"],
                "inference_ms": result["inference_ms"],
                "real_time_factor": result["real_time_factor"],
                "model_load_seconds": result["model_load_seconds"],
                "transcript_nonempty": True,
            })
            print(json.dumps(records[-1], ensure_ascii=False), flush=True)
    print("[PASS] fast INT8 CLI produced non-empty output on all 4 real FLEURS clips")


if __name__ == "__main__":
    main_test()
