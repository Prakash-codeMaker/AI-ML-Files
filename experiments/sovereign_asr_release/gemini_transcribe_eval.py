#!/usr/bin/env python3
"""Run Gemini Transcribe 1 on a public benchmark manifest.

This script is deliberately opt-in: Google documents that Gemini API Free Tier
content may be used to improve Google products. Use only public benchmark audio
whose licence permits this transfer. Never use this switch for private speech.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

MODEL_ID = "gemini-transcribe-1"
LANGUAGE_HINTS = {
    "as": "as-IN",
    "bn": "bn-IN",
    "gu": "gu-IN",
    "hi": "hi-IN",
}
OUTPUT_FIELDS = [
    "sample_id",
    "language",
    "model_id",
    "transcript",
    "status",
    "latency_seconds",
    "error",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--sleep-seconds", type=float, default=0.5)
    parser.add_argument(
        "--acknowledge-google-free-tier-data-use",
        action="store_true",
        help="Required: confirms the audio is public/licensed and may be used by Google to improve products.",
    )
    return parser.parse_args()


def read_completed(output_path: Path) -> dict[str, dict[str, str]]:
    if not output_path.exists():
        return {}
    with output_path.open("r", encoding="utf-8", newline="") as handle:
        return {
            row["sample_id"]: row
            for row in csv.DictReader(handle)
            if row.get("sample_id") and row.get("status") == "ok"
        }


def write_checkpoint(output_path: Path, rows: dict[str, dict[str, str]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=output_path.name + ".", suffix=".tmp", dir=output_path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            for sample_id in sorted(rows):
                writer.writerow({key: rows[sample_id].get(key, "") for key in OUTPUT_FIELDS})
        os.replace(temp_name, output_path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def extract_transcript(response: Any) -> str:
    """Extract text across SDK response shapes without inventing a transcript."""
    found: list[str] = []
    for part in getattr(response, "parts", []) or []:
        part_text = getattr(part, "text", None)
        if part_text:
            found.append(str(part_text))
        audio_tx = getattr(part, "audio_transcription", None)
        audio_text = getattr(audio_tx, "text", None) if audio_tx else None
        if audio_text:
            found.append(str(audio_text))
    if not found:
        response_text = getattr(response, "text", None)
        if response_text:
            found.append(str(response_text))
    return "\n".join(piece.strip() for piece in found if piece and piece.strip()).strip()


def main() -> int:
    args = parse_args()
    if not args.acknowledge_google_free_tier_data_use:
        print(
            "Refusing to send audio. Review Google's free-tier data-use terms, "
            "then pass --acknowledge-google-free-tier-data-use only for public, "
            "appropriately licensed benchmark recordings.",
            file=sys.stderr,
        )
        return 2
    if args.sleep_seconds < 0:
        raise SystemExit("--sleep-seconds must be non-negative")
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment.")

    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise SystemExit('Install SDK first: pip install "google-genai>=1.0.0"') from exc

    if not args.manifest.is_file():
        raise SystemExit(f"Manifest not found: {args.manifest}")

    with args.manifest.open("r", encoding="utf-8", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    required = {"sample_id", "language", "audio_path"}
    if not manifest_rows or not required.issubset(manifest_rows[0].keys()):
        raise SystemExit(f"Manifest must contain columns: {', '.join(sorted(required))}")

    if args.max_rows is not None:
        manifest_rows = manifest_rows[: args.max_rows]

    done = read_completed(args.output)
    client = genai.Client(api_key=api_key)
    errors = 0

    for index, row in enumerate(manifest_rows, start=1):
        sample_id = row["sample_id"]
        if sample_id in done:
            continue

        audio_path = Path(row["audio_path"])
        if not audio_path.is_absolute():
            audio_path = args.manifest.parent / audio_path
        if not audio_path.is_file():
            done[sample_id] = {
                "sample_id": sample_id,
                "language": row["language"],
                "model_id": MODEL_ID,
                "transcript": "",
                "status": "error",
                "latency_seconds": "",
                "error": f"Audio file not found: {audio_path}",
            }
            errors += 1
            write_checkpoint(args.output, done)
            continue

        language = row["language"].strip().lower()
        language_hint = LANGUAGE_HINTS.get(language)
        transcription_config = {"mode": "VERBATIM"}
        if language_hint:
            transcription_config["language_codes"] = [language_hint]

        started = time.monotonic()
        error_text = ""
        transcript = ""
        status = "ok"
        try:
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=[
                    types.Part.from_bytes(
                        data=audio_path.read_bytes(),
                        mime_type="audio/wav",
                    )
                ],
                config=types.GenerateContentConfig(
                    audio_transcription_config=types.AudioTranscriptionConfig(
                        **transcription_config
                    )
                ),
            )
            transcript = extract_transcript(response)
            if not transcript:
                status = "error"
                error_text = "Empty transcription response"
        except Exception as exc:  # preserve error and continue with other public samples
            status = "error"
            error_text = f"{type(exc).__name__}: {exc}"

        latency = f"{time.monotonic() - started:.4f}"
        done[sample_id] = {
            "sample_id": sample_id,
            "language": language,
            "model_id": MODEL_ID,
            "transcript": transcript,
            "status": status,
            "latency_seconds": latency,
            "error": error_text,
        }
        if status != "ok":
            errors += 1
        write_checkpoint(args.output, done)
        print(f"[{index}/{len(manifest_rows)}] {sample_id}: {status}", flush=True)
        if args.sleep_seconds:
            time.sleep(args.sleep_seconds)

    successful = sum(row.get("status") == "ok" for row in done.values())
    print(
        f"Saved {successful} successful predictions; {errors} errors "
        f"to {args.output}",
        flush=True,
    )
    return 0 if successful == len(manifest_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
