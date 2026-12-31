#!/usr/bin/env python3
"""Collect paired DEV hypotheses from Sarvam Saaras v4 or Gnani Prisma v3.0.

This uploads each selected WAV to the chosen provider. It is deliberately
opt-in, capped per run, and writes transcripts only to a private local JSONL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path
from typing import Any

HEX64 = re.compile(r"^[0-9a-f]{64}$")
PROVIDERS = {
    "sarvam": {
        "endpoint": "https://api.sarvam.ai/speech-to-text",
        "env_key": "SARVAM_API_KEY",
        "model": "saaras:v4",
        "system_name": "SARVAM_SAARAS_V4",
        "file_field": "file",
        "auth_header": "api-subscription-key",
        "language_field": "language_code",
        "language_value": "unknown",
        "mode": "transcribe",
        "supported_languages": {"as", "bn", "hi", "or"},
        "detected_language_field": "language_code",
    },
    "gnani": {
        "endpoint": "https://api.vachana.ai/stt/v3",
        "env_key": "GNANI_API_KEY",
        "model": "prisma-v3.0",
        "system_name": "GNANI_PRISMA_V3",
        "file_field": "audio_file",
        "auth_header": "X-API-Key-ID",
        "language_field": "language_code",
        "language_value": "indic-auto",
        "supported_languages": {"bn", "hi"},
        "detected_language_field": "detected_language_code",
    },
}


class ContractError(ValueError):
    """Raised when the private DEV manifest/audio violates the upload contract."""


class ProviderError(RuntimeError):
    """Raised when a provider request or response fails."""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    seen_clips: set[str] = set()
    seen_hashes: set[str] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContractError(f"line {line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ContractError(f"line {line_number}: expected a JSON object")
            if str(row.get("split") or "").strip().lower() != "dev":
                raise ContractError(f"line {line_number}: only split='dev' may be uploaded")
            clip_id = str(row.get("clip_id") or "").strip()
            audio_hash = str(row.get("audio_sha256") or "").strip().lower()
            speaker_hmac = str(row.get("speaker_hmac") or "").strip().lower()
            language = str(row.get("language") or "").strip().lower()
            domain = str(row.get("domain") or "").strip().lower()
            if not clip_id or clip_id in seen_clips:
                raise ContractError(f"line {line_number}: clip_id is blank or duplicated")
            if not HEX64.fullmatch(audio_hash) or audio_hash in seen_hashes:
                raise ContractError(f"line {line_number}: audio_sha256 is invalid or duplicated")
            if not HEX64.fullmatch(speaker_hmac):
                raise ContractError(f"line {line_number}: speaker_hmac must be a 64-character HMAC")
            if not language or not domain:
                raise ContractError(f"line {line_number}: language and domain are required")
            if not isinstance(row.get("reference"), str) or not row["reference"].strip():
                raise ContractError(f"line {line_number}: human reference is required")
            audio_path = row.get("audio_path")
            if not isinstance(audio_path, str) or not audio_path.strip():
                raise ContractError(f"line {line_number}: relative audio_path is required")
            relative = Path(audio_path)
            if relative.is_absolute() or ".." in relative.parts:
                raise ContractError(f"line {line_number}: audio_path must stay inside --audio-root")
            duration = row.get("duration_seconds")
            if isinstance(duration, bool) or not isinstance(duration, (int, float)):
                raise ContractError(f"line {line_number}: duration_seconds must be numeric")
            if not math.isfinite(float(duration)) or float(duration) <= 0:
                raise ContractError(f"line {line_number}: duration_seconds must be positive and finite")
            hypotheses = row.get("hypotheses")
            if not isinstance(hypotheses, dict) or not hypotheses:
                raise ContractError(f"line {line_number}: include at least one local baseline hypothesis")
            for system, value in hypotheses.items():
                valid = isinstance(value, str) or (
                    isinstance(value, dict) and isinstance(value.get("text"), str)
                )
                if not str(system).strip() or not valid:
                    raise ContractError(f"line {line_number}: invalid existing hypothesis")
            seen_clips.add(clip_id)
            seen_hashes.add(audio_hash)
            rows.append(row)
    if not rows:
        raise ContractError("manifest contains no DEV rows")
    return rows


def validate_audio(path: Path, expected_duration: float, expected_sha256: str) -> bytes:
    if not path.is_file():
        raise ContractError("audio file is missing")
    data = path.read_bytes()
    if not data:
        raise ContractError("audio file is empty")
    if hashlib.sha256(data).hexdigest() != expected_sha256.lower():
        raise ContractError("audio_sha256 does not match local WAV bytes")
    try:
        import io
        with wave.open(io.BytesIO(data), "rb") as wav:
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            sample_rate = wav.getframerate()
            frames = wav.getnframes()
            compression = wav.getcomptype()
            actual_duration = frames / float(sample_rate)
    except (wave.Error, EOFError, ZeroDivisionError) as exc:
        raise ContractError("audio must be a valid PCM WAV") from exc
    if compression != "NONE" or channels != 1 or sample_width != 2:
        raise ContractError("only uncompressed mono PCM16 WAV is accepted")
    if sample_rate not in {8000, 16000}:
        raise ContractError("only 8 kHz or 16 kHz WAV is accepted")
    if frames <= 0 or actual_duration > 30.0:
        raise ContractError("REST pilot accepts non-empty clips of at most 30 seconds")
    if abs(actual_duration - float(expected_duration)) > 0.10:
        raise ContractError("manifest duration differs from WAV duration by more than 0.10 s")
    return data


def multipart_body(fields: dict[str, str], file_field: str, filename: str, audio: bytes) -> tuple[bytes, str]:
    boundary = "----SOVEREIGN" + uuid.uuid4().hex
    chunks: list[bytes] = []
    for name, value in fields.items():
        chunks.extend([
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode(),
            str(value).encode("utf-8"),
            b"\r\n",
        ])
    safe_filename = Path(filename).name.replace('"', "") or "clip.wav"
    chunks.extend([
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="{file_field}"; filename="{safe_filename}"\r\n'.encode(),
        b"Content-Type: audio/wav\r\n\r\n",
        audio,
        b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ])
    return b"".join(chunks), boundary


def transcribe(provider: str, audio: bytes, filename: str, api_key: str) -> dict[str, Any]:
    config = PROVIDERS[provider]
    fields = {
        "model": config["model"],
        config["language_field"]: config["language_value"],
    }
    if "mode" in config:
        fields["mode"] = config["mode"]
    body, boundary = multipart_body(fields, config["file_field"], filename, audio)
    request = urllib.request.Request(
        config["endpoint"],
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            config["auth_header"]: api_key,
            "Accept": "application/json",
        },
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read()
    except urllib.error.HTTPError as exc:
        raise ProviderError(f"{provider}: HTTP {exc.code}; no automatic retry was attempted") from None
    except urllib.error.URLError:
        raise ProviderError(f"{provider}: network request failed; no automatic retry was attempted") from None
    latency = time.perf_counter() - started
    try:
        data = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ProviderError(f"{provider}: response was not valid JSON") from None
    if not isinstance(data, dict) or not isinstance(data.get("transcript"), str):
        raise ProviderError(f"{provider}: response did not contain a transcript string")
    result: dict[str, Any] = {
        "text": data["transcript"],
        "latency_seconds": latency,
        "provider_model": config["model"],
    }
    detected = data.get(config["detected_language_field"])
    if isinstance(detected, str):
        result["detected_language_code"] = detected
    provider_latency = data.get("end_to_end_latency")
    if isinstance(provider_latency, (int, float)) and not isinstance(provider_latency, bool):
        result["provider_end_to_end_latency_seconds"] = float(provider_latency)
    return result


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def same_clip_contract(source: list[dict[str, Any]], saved: list[dict[str, Any]]) -> bool:
    if len(source) != len(saved):
        return False
    fields = ("clip_id", "audio_sha256", "speaker_hmac", "language", "domain", "split",
              "reference", "audio_path", "duration_seconds")
    return all(
        all(left.get(field) == right.get(field) for field in fields)
        for left, right in zip(source, saved)
    )


def collect(*, provider: str, system_name: str, manifest_path: Path, audio_root: Path,
            output_path: Path, api_key: str, max_clips: int, delay_seconds: float,
            resume: bool = False) -> tuple[int, int]:
    if provider not in PROVIDERS:
        raise ContractError("provider must be sarvam or gnani")
    if not system_name.strip():
        raise ContractError("system name cannot be blank")
    if not 1 <= max_clips <= 100:
        raise ContractError("--max-clips must be between 1 and 100")
    if delay_seconds < 0 or not math.isfinite(delay_seconds):
        raise ContractError("--delay-seconds must be finite and non-negative")
    if not api_key:
        raise ContractError(f"set the {PROVIDERS[provider]['env_key']} environment variable")
    if output_path.resolve() == manifest_path.resolve():
        raise ContractError("output must be separate from the source manifest")
    source_rows = load_jsonl(manifest_path)
    unsupported = sorted({row["language"] for row in source_rows} - PROVIDERS[provider]["supported_languages"])
    if unsupported:
        if provider == "gnani":
            raise ContractError("Gnani Prisma v3.0 documents Hindi/Bengali among this four-language target; use a Hindi/Bengali-only DEV manifest")
        raise ContractError(f"unsupported language codes in DEV manifest: {unsupported}")

    output_rows = source_rows
    if output_path.exists():
        if not resume:
            raise ContractError("output already exists; use --resume to avoid re-uploading completed clips")
        output_rows = load_jsonl(output_path)
        if not same_clip_contract(source_rows, output_rows):
            raise ContractError("resume output does not match the input manifest's clip contract")
    elif resume:
        raise ContractError("--resume was set but output does not exist")

    pending = [i for i, row in enumerate(output_rows) if system_name not in row["hypotheses"]]
    selected = pending[:max_clips]
    root = audio_root.resolve()
    for position, row_index in enumerate(selected):
        row = output_rows[row_index]
        audio_path = (root / Path(row["audio_path"])).resolve()
        try:
            audio_path.relative_to(root)
        except ValueError:
            raise ContractError("audio_path resolves outside --audio-root") from None
        audio = validate_audio(audio_path, float(row["duration_seconds"]), row["audio_sha256"])
        row["hypotheses"][system_name] = transcribe(provider, audio, audio_path.name, api_key)
        write_jsonl_atomic(output_path, output_rows)
        if delay_seconds and position + 1 < len(selected):
            time.sleep(delay_seconds)
    return len(selected), len(pending) - len(selected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=sorted(PROVIDERS), required=True)
    parser.add_argument("--manifest", type=Path, required=True, help="private DEV JSONL with one local baseline hypothesis")
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="private merged JSONL; never commit it")
    parser.add_argument("--max-clips", type=int, required=True, help="mandatory upload cap, 1–100")
    parser.add_argument("--delay-seconds", type=float, default=0.5)
    parser.add_argument("--system-name")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-provider-upload", action="store_true",
                        help="required consent: sends audio to the chosen provider and may incur charges")
    args = parser.parse_args()
    if not args.allow_provider_upload:
        parser.error("upload disabled; add --allow-provider-upload only after authorising this provider and dataset")
    config = PROVIDERS[args.provider]
    try:
        done, remaining = collect(
            provider=args.provider,
            system_name=args.system_name or config["system_name"],
            manifest_path=args.manifest,
            audio_root=args.audio_root,
            output_path=args.output,
            api_key=os.environ.get(config["env_key"], ""),
            max_clips=args.max_clips,
            delay_seconds=args.delay_seconds,
            resume=args.resume,
        )
    except (ContractError, ProviderError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "status": "partial" if remaining else "completed",
        "provider": args.provider,
        "model": config["model"],
        "new_clips_collected": done,
        "clips_still_pending": remaining,
        "output": str(args.output),
        "audio_uploaded_by_this_run": done > 0,
        "transcripts_printed": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
