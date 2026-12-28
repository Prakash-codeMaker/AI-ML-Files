#!/usr/bin/env python3
"""Exercise the actual streaming CLI on a selected real FLEURS validation recording."""
from __future__ import annotations
import hashlib, io, json, os, random, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"

def choose_audio():
    import numpy as np
    import soundfile as sf
    from datasets import Audio, load_dataset

    ds = load_dataset("google/fleurs", name="hi_in", split="validation", revision=REVISION, streaming=True)
    try:
        ds = ds.cast_column("audio", Audio(sampling_rate=16000, decode=False))
    except Exception:
        pass
    rng = random.Random(20261228); reservoir = []; eligible = 0
    for idx, row in enumerate(ds):
        ref = row.get("transcription") or row.get("raw_transcription") or ""
        payload = row.get("audio")
        if not ref or not isinstance(payload, dict):
            continue
        item = {"row_index": idx, "audio": payload}
        if len(reservoir) < 8:
            reservoir.append(item)
        else:
            j = rng.randrange(eligible + 1)
            if j < 8:
                reservoir[j] = item
        eligible += 1
    candidates = []
    for item in reservoir:
        a = item["audio"]
        if a.get("array") is not None:
            audio, sr = np.asarray(a["array"], dtype=np.float32), int(a.get("sampling_rate", 16000))
        elif a.get("bytes") is not None:
            audio, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32", always_2d=False)
        elif a.get("path"):
            audio, sr = sf.read(a["path"], dtype="float32", always_2d=False)
        else:
            continue
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if sr != 16000:
            raise RuntimeError(f"Expected 16 kHz FLEURS audio, got {sr}")
        audio = np.ascontiguousarray(audio.reshape(-1), dtype=np.float32)
        candidates.append((len(audio), item, audio))
    if not candidates:
        raise RuntimeError("Could not decode a Hindi FLEURS validation clip")
    _, item, audio = max(candidates, key=lambda x: x[0])
    return item, audio

def main():
    import soundfile as sf

    item, audio = choose_audio()
    with tempfile.TemporaryDirectory(prefix="sovereign-stream-smoke-") as td:
        wav = Path(td) / "hindi_validation_sample.wav"
        sf.write(wav, audio, 16000, subtype="PCM_16")
        command = [sys.executable, str(ROOT / "sovereign_fast" / "transcribe.py"),
                   str(wav), "--language", "Hindi", "--mode", "streaming", "--threads", "4", "--json"]
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "HF_HUB_DISABLE_TELEMETRY": "1"})
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                                text=True, timeout=1200, check=False)
        if result.returncode != 0:
            raise RuntimeError(f"Streaming CLI exited {result.returncode}\nSTDOUT:\n{result.stdout[-5000:]}\nSTDERR:\n{result.stderr[-5000:]}")
        start = result.stdout.find("{")
        if start < 0:
            raise RuntimeError(f"CLI did not emit JSON: {result.stdout[-3000:]}")
        payload = json.loads(result.stdout[start:])
        record = payload["results"][0]
        if not record.get("transcript", "").strip():
            raise RuntimeError("Streaming CLI returned empty final transcript")
        if record.get("first_partial_ms") is None:
            raise RuntimeError("No non-empty partial transcript arrived before stream finish")
        print(json.dumps({
            "status": "passed", "dataset": "google/fleurs validation", "language": "Hindi",
            "dataset_row_index": item["row_index"],
            "audio_sha256": hashlib.sha256(audio.tobytes()).hexdigest(),
            "audio_duration_seconds": record["audio_seconds"],
            "first_partial_ms": record["first_partial_ms"],
            "inference_ms": record["inference_ms"],
            "real_time_factor": record["real_time_factor"],
            "model_load_seconds": record["model_load_seconds"],
            "transcript_nonempty": True, "source_audio_uploaded": False,
        }, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
