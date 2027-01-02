#!/usr/bin/env python3
"""Opt-in paired evaluator for Sarvam Saaras v4.

This script calls a paid API. It refuses to run unless the operator explicitly
acknowledges usage charges and supplies a hard maximum-cost budget.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

MODEL_ID = "saaras:v4"
PRICE_INR_PER_MINUTE_DEFAULT = 0.49
LANGUAGE_CODES = {
    "as": "as-IN", "bn": "bn-IN", "brx": "brx-IN", "doi": "doi-IN",
    "en": "en-IN", "gu": "gu-IN", "hi": "hi-IN", "kn": "kn-IN",
    "kok": "kok-IN", "ks": "ks-IN", "mai": "mai-IN", "ml": "ml-IN",
    "mni": "mni-IN", "mr": "mr-IN", "ne": "ne-IN", "or": "od-IN",
    "pa": "pa-IN", "sa": "sa-IN", "sat": "sat-IN", "sd": "sd-IN",
    "ta": "ta-IN", "te": "te-IN", "ur": "ur-IN",
}
FIELDS = [
    "sample_id", "language", "model_id", "mode", "transcript", "status",
    "duration_seconds", "estimated_cost_inr", "latency_seconds", "request_id", "error",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="CSV containing sample_id, language, audio_path.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("transcribe", "verbatim", "codemix"), default="transcribe")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--price-inr-per-minute", type=float, default=PRICE_INR_PER_MINUTE_DEFAULT)
    parser.add_argument("--max-cost-inr", type=float, required=True,
                        help="Hard estimated-cost ceiling; the run aborts before API calls if exceeded.")
    parser.add_argument("--acknowledge-paid-usage", action="store_true",
                        help="Explicitly authorise paid Saaras v4 API usage up to --max-cost-inr.")
    parser.add_argument("--sleep-seconds", type=float, default=0.25)
    parser.add_argument("--dry-run", action="store_true",
                        help="Run local preflight/cost estimation only; makes no network calls.")
    return parser.parse_args()


def read_successes(path: Path, mode: str) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {
            row["sample_id"]: row
            for row in csv.DictReader(handle)
            if row.get("sample_id") and row.get("status") == "ok"
            and row.get("model_id") == MODEL_ID and row.get("mode") == mode
        }


def write_checkpoint(path: Path, rows: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            for sample_id in sorted(rows):
                writer.writerow({key: rows[sample_id].get(key, "") for key in FIELDS})
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def transcript_from(response: Any) -> str:
    text = getattr(response, "transcript", None)
    if text is None and isinstance(response, dict):
        text = response.get("transcript")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Saaras returned an empty or unrecognised transcript.")
    return " ".join(text.split())


def resolve_audio_path(manifest: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def main() -> int:
    args = parse_args()
    if not args.dry_run and not args.acknowledge_paid_usage:
        print("Refusing to call Saaras v4: pass --acknowledge-paid-usage only after approving the cost ceiling.",
              file=sys.stderr)
        return 2
    if not math.isfinite(args.max_cost_inr) or args.max_cost_inr <= 0:
        raise SystemExit("--max-cost-inr must be a finite positive number.")
    if not math.isfinite(args.price_inr_per_minute) or args.price_inr_per_minute <= 0:
        raise SystemExit("--price-inr-per-minute must be finite and positive.")
    if args.sleep_seconds < 0:
        raise SystemExit("--sleep-seconds must be non-negative.")
    try:
        import soundfile as sf
    except ImportError as exc:
        raise SystemExit('Install with: pip install "soundfile"') from exc

    if not args.manifest.is_file():
        raise SystemExit(f"Manifest not found: {args.manifest}")
    with args.manifest.open("r", encoding="utf-8", newline="") as handle:
        manifest_rows = list(csv.DictReader(handle))
    required = {"sample_id", "language", "audio_path"}
    if not manifest_rows or not required.issubset(manifest_rows[0].keys()):
        raise SystemExit(f"Manifest must contain columns: {', '.join(sorted(required))}")
    if args.max_rows is not None:
        if args.max_rows <= 0:
            raise SystemExit("--max-rows must be positive.")
        manifest_rows = manifest_rows[:args.max_rows]

    completed = read_successes(args.output, args.mode)
    pending = [r for r in manifest_rows if r["sample_id"] not in completed]
    preflight: list[tuple[dict[str, str], Path, float]] = []
    for row in pending:
        language = row["language"].strip().lower()
        if language not in LANGUAGE_CODES:
            raise SystemExit(f"Unsupported Sarvam language code in row {row['sample_id']}: {language}")
        audio_path = resolve_audio_path(args.manifest, row["audio_path"])
        if not audio_path.is_file():
            raise SystemExit(f"Audio file missing for {row['sample_id']}: {audio_path}")
        duration = float(sf.info(str(audio_path)).duration)
        if duration <= 0 or duration > 30:
            raise SystemExit(f"{row['sample_id']} is {duration:.2f}s; REST supports clips up to 30s.")
        preflight.append((row, audio_path, duration))

    estimate = sum(duration for _, _, duration in preflight) / 60.0 * args.price_inr_per_minute
    # Add a small safety margin for duration/billing differences.
    budget_check = estimate * 1.10
    print(f"Preflight: {len(preflight)} clips, {sum(d for _, _, d in preflight):.1f}s audio, "
          f"estimated charge ₹{estimate:.4f}; 10% safety estimate ₹{budget_check:.4f}.",
          flush=True)
    if budget_check > args.max_cost_inr:
        raise SystemExit(
            f"Budget guard stopped the run before any API call: ₹{budget_check:.4f} "
            f"exceeds --max-cost-inr ₹{args.max_cost_inr:.4f}."
        )
    if not preflight:
        print("All requested samples already have successful checkpoints.")
        return 0
    if args.dry_run:
        print("DRY RUN ONLY: no API key was read and no paid/network request was made.")
        return 0

    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        raise SystemExit("Set SARVAM_API_KEY in your environment; never commit it.")
    try:
        from sarvamai import SarvamAI
    except ImportError as exc:
        raise SystemExit('Install with: pip install "sarvamai"') from exc

    client = SarvamAI(api_subscription_key=api_key)
    errors = 0
    for index, (row, audio_path, duration) in enumerate(preflight, start=1):
        language = row["language"].strip().lower()
        started = time.monotonic()
        try:
            with audio_path.open("rb") as audio_file:
                response = client.speech_to_text.transcribe(
                    file=audio_file,
                    model=MODEL_ID,
                    mode=args.mode,
                    language_code=LANGUAGE_CODES[language],
                )
            transcript = transcript_from(response)
            request_id = str(getattr(response, "request_id", "") or "")
            status, error_text = "ok", ""
        except Exception as exc:
            transcript, request_id = "", ""
            status = "error"
            error_text = f"{type(exc).__name__}: {exc}"
            errors += 1

        latency = time.monotonic() - started
        completed[row["sample_id"]] = {
            "sample_id": row["sample_id"], "language": language,
            "model_id": MODEL_ID, "mode": args.mode, "transcript": transcript,
            "status": status, "duration_seconds": f"{duration:.4f}",
            "estimated_cost_inr": f"{duration / 60 * args.price_inr_per_minute:.6f}",
            "latency_seconds": f"{latency:.4f}", "request_id": request_id,
            "error": error_text,
        }
        write_checkpoint(args.output, completed)
        print(f"[{index}/{len(preflight)}] {row['sample_id']}: {status}", flush=True)
        if args.sleep_seconds:
            time.sleep(args.sleep_seconds)

    success_count = sum(
        completed.get(row["sample_id"], {}).get("status") == "ok"
        for row in manifest_rows
    )
    print(f"Saved {success_count}/{len(manifest_rows)} successful Saaras v4 predictions to {args.output}.")
    return 0 if success_count == len(manifest_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
