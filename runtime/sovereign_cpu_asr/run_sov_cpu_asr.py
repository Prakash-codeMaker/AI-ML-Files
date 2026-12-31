#!/usr/bin/env python3
"""Offline CPU speech recognition for Assamese, Bengali, Hindi and Odia."""
from __future__ import annotations
import argparse
import gzip
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from sovereign_fast.tinyasr_capi import TinyASRPack

PACKS = {
    "as": "gu-bn-pa-si-or-as",
    "bn": "gu-bn-pa-si-or-as",
    "or": "gu-bn-pa-si-or-as",
    "hi": "hi-mr-ur",
}

def _asset_path(name: str) -> Path:
    return ROOT / "models" / name

def _ensure_uncompressed(stem: str, suffix: str) -> Path:
    source = _asset_path(stem + suffix + ".gz")
    target = _asset_path(stem + suffix)
    if target.is_file() and target.stat().st_size > 0:
        return target
    if not source.is_file():
        raise FileNotFoundError(f"Missing model asset: {source}")
    temp = target.with_suffix(target.suffix + ".partial")
    try:
        with gzip.open(source, "rb") as src, temp.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1024 * 1024)
        if temp.stat().st_size == 0:
            raise RuntimeError(f"Decompression produced an empty asset: {source.name}")
        temp.replace(target)
    finally:
        if temp.exists():
            temp.unlink()
    return target

def _read_audio_16k_mono(path: Path) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("FFmpeg is required to decode and resample audio.")
    proc = subprocess.run(
        [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(path),
         "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-acodec", "pcm_f32le", "pipe:1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg could not decode {path}: {detail}")
    audio = np.frombuffer(proc.stdout, dtype="<f4").copy()
    if audio.size == 0:
        raise RuntimeError(f"No audio samples were decoded from {path}")
    if not np.isfinite(audio).all():
        raise RuntimeError(f"Audio contains non-finite samples: {path}")
    return np.ascontiguousarray(np.clip(audio, -1.0, 1.0), dtype=np.float32)

def main() -> int:
    parser = argparse.ArgumentParser(description="Offline TinyASR INT4 recognition on CPU; no GPU or network required.")
    parser.add_argument("--audio", required=True, type=Path, help="Input WAV/FLAC/MP3/M4A/OGG file (FFmpeg-supported formats)")
    parser.add_argument("--language", required=True, choices=tuple(PACKS), help="Known language: as, bn, hi or or")
    parser.add_argument("--threads", type=int, default=max(1, min(4, os.cpu_count() or 1)))
    parser.add_argument("--beam", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--chunk-samples", type=int, default=80000)
    args = parser.parse_args()
    audio_path = args.audio.expanduser().resolve()
    if not audio_path.is_file():
        parser.error(f"Audio file does not exist: {audio_path}")
    if not 1 <= args.threads <= 64:
        parser.error("--threads must be in [1, 64]")
    if args.chunk_samples < 1600:
        parser.error("--chunk-samples must be at least 1600")
    pack_name = PACKS[args.language]
    model_path = _ensure_uncompressed(pack_name, ".tzf")
    vad_path = _ensure_uncompressed("silero_vad", ".onnx")
    if os.name == "nt":
        library_name = "sovereign_tinyasr.dll"
    elif sys.platform == "darwin":
        library_name = "libsovereign_tinyasr.dylib"
    else:
        library_name = "libsovereign_tinyasr.so"
    library = ROOT / "lib" / library_name
    if not library.is_file():
        raise FileNotFoundError(f"Missing native runtime library: {library}")
    audio = _read_audio_16k_mono(audio_path)
    with TinyASRPack(library, model_path, vad_path, threads=args.threads) as model:
        if args.language not in {code.lower() for code in model.languages}:
            raise RuntimeError(f"Language {args.language} unavailable in loaded pack: {model.languages}")
        result = model.transcribe(audio, args.language, beam=args.beam, chunk_samples=args.chunk_samples)
    print(result)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
