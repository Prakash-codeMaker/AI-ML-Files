#!/usr/bin/env python3
"""On-device SOVEREIGN CPU ASR installation and real-audio diagnostic.

This tool runs locally. It does not call a hosted inference API and never
prints or writes the recognized transcript. The JSON report contains system
metadata, model/archive verification, audio duration/size and timing only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent

SUPPORTED_LANGUAGES = {
    "as": "Assamese",
    "bn": "Bengali",
    "gu": "Gujarati",
    "hi": "Hindi",
    "mr": "Marathi",
    "or": "Odia",
    "pa": "Punjabi",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model_manifest() -> list[dict[str, Any]]:
    manifest = ROOT / "SHA256SUMS"
    if not manifest.is_file():
        raise FileNotFoundError("Missing SHA256SUMS in the extracted SOVEREIGN bundle.")

    verified: list[dict[str, Any]] = []
    for number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            expected, relative_name = line.split("  ", 1)
        except ValueError as exc:
            raise ValueError(f"Invalid SHA256SUMS entry on line {number}.") from exc

        relative_path = Path(relative_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise ValueError(f"Unsafe path in SHA256SUMS on line {number}.")

        asset = (ROOT / relative_path).resolve()
        if ROOT.resolve() not in asset.parents:
            raise ValueError(f"Asset path escapes the bundle on line {number}.")
        if not asset.is_file():
            raise FileNotFoundError(f"Missing model asset: {relative_name}")

        actual = sha256_file(asset)
        if actual.lower() != expected.strip().lower():
            raise ValueError(f"Model checksum mismatch: {relative_name}")

        verified.append({"asset": relative_name.replace("\\", "/"), "sha256": actual})

    if len(verified) != 3:
        raise ValueError(
            f"Expected 3 pinned model/VAD assets in SHA256SUMS; found {len(verified)}."
        )
    return verified


def check_required_files() -> dict[str, str]:
    if os.name == "nt":
        native_name = "lib/sovereign_tinyasr.dll"
    elif sys.platform == "darwin":
        native_name = "lib/libsovereign_tinyasr.dylib"
    else:
        native_name = "lib/libsovereign_tinyasr.so"

    required = [
        native_name,
        "run_sov_cpu_asr.py",
        "serve_sov_cpu_asr.py",
        "sovereign_fast/tinyasr_capi.py",
        "licenses/SOVEREIGN_CODE_LICENSE.txt",
        "licenses/TINYASR_RUNTIME_LICENSE.txt",
        "licenses/TINYASR_WEIGHTS_LICENSE.txt",
        "licenses/TINYASR_MODEL_CARD.md",
        "licenses/SILERO_VAD_LICENSE.txt",
        "licenses/SILERO_VAD_SOURCE.md",
        "BUILD-INFO.txt",
    ]
    missing = [name for name in required if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("Required bundle files are missing: " + ", ".join(missing))
    return {"native_library": native_name, "required_files": "all_present"}


def audio_duration_seconds(audio: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("ffprobe is missing. Reinstall FFmpeg and ensure it is on PATH.")
    result = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(audio),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or "unknown ffprobe error"
        raise RuntimeError(f"Could not inspect the audio file: {detail}")
    try:
        seconds = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError("ffprobe did not return a valid audio duration.") from exc
    if seconds <= 0:
        raise RuntimeError("The supplied audio file has zero duration.")
    return seconds


def run_diagnostic(audio: Path, language: str, threads: int, beam: int) -> dict[str, Any]:
    if sys.version_info < (3, 10):
        raise RuntimeError("Python 3.10 or newer is required.")
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError(
            f"This preview bundle targets x86_64; detected {platform.machine()}."
        )
    if os.name not in {"nt", "posix"}:
        raise RuntimeError(f"Unsupported operating system for this bundle: {os.name}.")
    if os.name == "posix" and sys.platform == "darwin":
        raise RuntimeError("This preview bundle does not currently support macOS.")
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError("Choose one of: " + ", ".join(SUPPORTED_LANGUAGES))
    if not 1 <= threads <= 64:
        raise ValueError("--threads must be between 1 and 64.")
    if not 1 <= beam <= 8:
        raise ValueError("--beam must be between 1 and 8.")

    audio = audio.expanduser().resolve()
    if not audio.is_file():
        raise FileNotFoundError(f"Audio file not found: {audio}")
    if audio.stat().st_size == 0:
        raise ValueError("The supplied audio file is empty.")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is missing. Install FFmpeg and ensure it is on PATH.")

    import numpy as np
    from run_sov_cpu_asr import transcribe_file

    required = check_required_files()
    assets = verify_model_manifest()
    duration = audio_duration_seconds(audio)

    started = time.perf_counter()
    transcript = transcribe_file(
        audio,
        language,
        threads=threads,
        beam=beam,
    )
    elapsed = time.perf_counter() - started

    if not isinstance(transcript, str):
        raise RuntimeError("The runtime returned an unexpected non-text result.")

    rtf = elapsed / duration if duration > 0 else None
    processor = platform.processor().strip() or platform.machine()

    return {
        "status": "passed",
        "diagnostic": "SOVEREIGN physical-device runtime check",
        "privacy": {
            "network_inference": False,
            "transcript_saved_or_printed": False,
            "audio_uploaded": False,
        },
        "system": {
            "operating_system": platform.platform(),
            "architecture": platform.machine(),
            "processor": processor,
            "logical_cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "ffmpeg": shutil.which("ffmpeg"),
        },
        "bundle": {
            **required,
            "model_assets_verified": len(assets),
            "assets": assets,
        },
        "test": {
            "language_code": language,
            "language_name": SUPPORTED_LANGUAGES[language],
            "audio_extension": audio.suffix.lower(),
            "audio_size_bytes": audio.stat().st_size,
            "audio_duration_seconds": round(duration, 3),
            "threads": threads,
            "beam": beam,
            "inference_seconds": round(elapsed, 3),
            "real_time_factor": round(rtf, 4) if rtf is not None else None,
            "transcript_characters": len(transcript),
            "transcript_included": False,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the extracted SOVEREIGN bundle and run one real local "
            "transcription. The transcript is never printed or saved."
        )
    )
    parser.add_argument("--audio", required=True, type=Path, help="Path to a speech recording.")
    parser.add_argument(
        "--language", required=True, choices=tuple(SUPPORTED_LANGUAGES),
        help="Known language spoken in the recording (no automatic language detection).",
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--beam", type=int, default=1, choices=range(1, 9))
    parser.add_argument(
        "--output", type=Path, default=Path("sovereign-device-report.json"),
        help="JSON report path; contains no transcript or audio contents.",
    )
    args = parser.parse_args()

    try:
        report = run_diagnostic(args.audio, args.language, args.threads, args.beam)
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        print(f"\nDiagnostic report saved to: {output}")
        return 0
    except Exception as exc:
        print(f"DEVICE CHECK FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
