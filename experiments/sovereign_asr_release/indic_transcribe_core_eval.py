#!/usr/bin/env python3
"""Run Bodhan AI Indic-Transcribe Core on the frozen SOVEREIGN FLEURS cohort.

This script appends predictions in the existing benchmark schema:
model,sample_id,hypothesis. It never uploads audio or calls a hosted ASR API.
The model repository is gated and ships Python code; both access and code
execution require explicit operator acknowledgement.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODEL_ID = "bodhan-ai/indic-transcribe-core"
PREDICTION_MODEL_KEY = "indic-transcribe-core"
LANGUAGES = ("as", "bn", "gu", "hi")
MANIFEST_REQUIRED = (
    "sample_id", "language", "split", "speaker_id", "reference",
    "audio_path", "audio_sha256", "source", "dataset_version", "license",
)
PREDICTION_FIELDS = ("model", "sample_id", "hypothesis")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="Frozen SOVEREIGN FLEURS manifest.csv.")
    parser.add_argument("--predictions", type=Path, required=True,
                        help="A COPY of predictions.csv; Core rows are appended to this file.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--expected-per-language", type=int, default=50)
    parser.add_argument("--max-rows", type=int, default=None,
                        help="Run only the first N selected rows after full manifest validation.")
    parser.add_argument("--model-dir", type=Path, default=None,
                        help="Use a previously downloaded model snapshot (avoids Hub download).")
    parser.add_argument("--revision", default="main",
                        help="Hub revision to resolve; record the resolved snapshot commit in decode config.")
    parser.add_argument("--offline", action="store_true",
                        help="Use only a cached Hub snapshot; no checkpoint download.")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Explicitly allow CPU decode; expect very high RAM use and slow runtime.")
    parser.add_argument("--acknowledge-gated-model-access", action="store_true",
                        help="Confirms you have accepted the model terms on its Hugging Face page.")
    parser.add_argument("--acknowledge-model-code", action="store_true",
                        help="Confirms you reviewed and trust the Python code shipped with the model.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Verify all 200 audio hashes and print the plan without loading/downloading the model.")
    return parser.parse_args()


def read_and_validate_manifest(
    path: Path,
    split: str,
    expected_per_language: int,
) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    if expected_per_language < 1:
        raise ValueError("--expected-per-language must be >= 1")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or [])
        missing = [field for field in MANIFEST_REQUIRED if field not in headers]
        if missing:
            raise ValueError(f"Manifest missing columns: {', '.join(missing)}")
        rows = [{key: (value or "").strip() for key, value in row.items()} for row in reader]

    if not rows:
        raise ValueError("Manifest has no rows.")
    ids = [row["sample_id"] for row in rows]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Manifest sample_id values must be non-empty and unique.")

    selected = [row for row in rows if row["split"].lower() == split.lower()]
    counts = {lang: sum(row["language"].lower() == lang for row in selected) for lang in LANGUAGES}
    expected = {lang: expected_per_language for lang in LANGUAGES}
    if counts != expected:
        raise ValueError(f"Frozen cohort count mismatch: found {counts}; expected {expected}.")

    for row in selected:
        lang = row["language"].lower()
        if lang not in LANGUAGES:
            raise ValueError(f"Unsupported language {lang!r} in {row['sample_id']}.")
        if not row["reference"] or not row["audio_sha256"] or not row["audio_path"]:
            raise ValueError(f"Incomplete manifest row: {row['sample_id']}.")
        if row["source"] != "google/fleurs" or row["license"].upper() != "CC-BY-4.0":
            raise ValueError(
                f"Unexpected source/license for {row['sample_id']}: "
                f"{row['source']} / {row['license']}"
            )
        audio_path = Path(row["audio_path"])
        if not audio_path.is_absolute():
            audio_path = path.parent / audio_path
        if not audio_path.is_file():
            raise FileNotFoundError(f"Missing audio for {row['sample_id']}: {audio_path}")
        actual = sha256_file(audio_path)
        if actual.lower() != row["audio_sha256"].lower():
            raise ValueError(
                f"Audio SHA-256 mismatch for {row['sample_id']}: "
                f"expected {row['audio_sha256']}, got {actual}"
            )
        row["__resolved_audio"] = str(audio_path.resolve())
        row["language"] = lang

    return selected


def read_completed_predictions(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(PREDICTION_FIELDS).issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Predictions file must contain {PREDICTION_FIELDS}.")
        keys: set[tuple[str, str]] = set()
        for row in reader:
            key = (row["model"], row["sample_id"])
            if key in keys:
                raise ValueError(f"Duplicate prediction already exists: {key}")
            keys.add(key)
        return keys


def append_prediction(path: Path, sample_id: str, hypothesis: str) -> None:
    new_file = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "model": PREDICTION_MODEL_KEY,
            "sample_id": sample_id,
            "hypothesis": hypothesis,
        })
        handle.flush()
        os.fsync(handle.fileno())


def load_core_model(args: argparse.Namespace) -> tuple[Any, str, str]:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise RuntimeError(
            "No CUDA GPU is available. This 1.2B/4.6 GB checkpoint is GPU-oriented; "
            "pass --allow-cpu only when you knowingly accept slow CPU inference and RAM use."
        )

    if args.model_dir:
        model_dir = args.model_dir.expanduser().resolve()
        if not model_dir.is_dir():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
        revision = model_dir.name
    else:
        from huggingface_hub import snapshot_download

        model_dir = Path(snapshot_download(
            repo_id=MODEL_ID,
            revision=args.revision,
            local_files_only=args.offline,
            token=True,
        )).resolve()
        revision = model_dir.name

    if not (model_dir / "indic_transcribe.py").is_file():
        raise FileNotFoundError(
            f"Expected indic_transcribe.py in model snapshot: {model_dir}. "
            "Check that the complete gated snapshot is downloaded."
        )

    sys.path.insert(0, str(model_dir))
    try:
        from indic_transcribe import IndicTranscribe
    except Exception as exc:
        raise RuntimeError(
            f"Could not import the model's custom Python code from {model_dir}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    try:
        recognizer = IndicTranscribe.from_pretrained(str(model_dir))
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {MODEL_ID}@{revision}: {type(exc).__name__}: {exc}"
        ) from exc
    return recognizer, revision, device


def extract_text(value: Any) -> str:
    if isinstance(value, str):
        text = value
    elif isinstance(value, (tuple, list)) and value:
        text = extract_text(value[0])
    elif isinstance(value, dict):
        text = value.get("text") or value.get("transcript") or ""
    else:
        text = getattr(value, "text", "")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Core returned an empty or unrecognised transcript.")
    return " ".join(text.split())


def main() -> int:
    args = parse_args()
    if args.max_rows is not None and args.max_rows < 1:
        raise SystemExit("--max-rows must be >= 1")
    try:
        all_rows = read_and_validate_manifest(args.manifest, args.split, args.expected_per_language)
        rows = all_rows[:args.max_rows] if args.max_rows is not None else all_rows

        predictions_path = args.predictions.expanduser().resolve()
        completed = read_completed_predictions(predictions_path)
        all_sample_ids = {row["sample_id"] for row in all_rows}
        candidate_ids = {sid for model, sid in completed if model == PREDICTION_MODEL_KEY}
        unknown_ids = sorted(candidate_ids - all_sample_ids)
        if unknown_ids:
            raise ValueError(
                f"Predictions already contain Core rows outside this selected cohort: {unknown_ids[:5]}"
            )
        pending = [row for row in rows if (PREDICTION_MODEL_KEY, row["sample_id"]) not in completed]

        language_counts = {
            lang: sum(row["language"] == lang for row in rows)
            for lang in LANGUAGES
        }
        print(
            f"Validated {len(rows)} frozen {args.split} utterances "
            f"(language counts: {language_counts}); "
            f"{len(pending)} Core predictions remain.",
            flush=True,
        )
        if args.dry_run:
            print("DRY RUN: all selected audio hashes passed; no model download, code import or inference.")
            return 0

        if not args.acknowledge_gated_model_access:
            raise RuntimeError(
                "Accept the gated model terms on https://huggingface.co/bodhan-ai/indic-transcribe-core "
                "first, then pass --acknowledge-gated-model-access."
            )
        if not args.acknowledge_model_code:
            raise RuntimeError(
                "Review the model repository's Python code, then pass --acknowledge-model-code. "
                "The model loader executes custom code."
            )

        if not pending:
            print("All selected Core predictions already exist; nothing to do.")
            return 0

        recognizer, revision, device = load_core_model(args)
        config = {
            "model_id": MODEL_ID,
            "model_key": PREDICTION_MODEL_KEY,
            "resolved_revision": revision,
            "device": device,
            "decoder": "IndicTranscribe.transcribe(audio_path, lang=manifest_language)",
            "language_forced": True,
            "dataset": "google/fleurs",
            "dataset_revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
            "split": args.split,
            "sample_count": len(rows),
            "language_counts": {
                lang: sum(row["language"] == lang for row in rows) for lang in LANGUAGES
            },
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "audio_uploaded": False,
        }
        config_path = predictions_path.with_name("indic-transcribe-core-decode-config.json")
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        errors = 0
        for index, row in enumerate(pending, start=1):
            started = time.perf_counter()
            try:
                result = recognizer.transcribe(row["__resolved_audio"], lang=row["language"])
                transcript = extract_text(result)
                append_prediction(predictions_path, row["sample_id"], transcript)
                status = "ok"
                error_text = ""
            except Exception as exc:
                status = "error"
                error_text = f"{type(exc).__name__}: {exc}"
                errors += 1
                print(f"[ERROR] {row['sample_id']}: {error_text}", file=sys.stderr, flush=True)
            elapsed = time.perf_counter() - started
            print(
                f"[{index}/{len(pending)}] {row['sample_id']} {status} "
                f"latency={elapsed:.2f}s",
                flush=True,
            )
        print(
            f"Completed Core run: {len(pending) - errors}/{len(pending)} new predictions; "
            f"output={predictions_path}; config={config_path}",
            flush=True,
        )
        return 0 if errors == 0 else 1
    except Exception as exc:
        print(f"INDIC-TRANSCRIBE CORE EVALUATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
