#!/usr/bin/env python3
"""Inspect IndicVoices feature names after the account holder accepts dataset terms.

Uses streaming mode and prints only the dataset feature schema, not audio or
speaker values. This does not bypass the Hub access gate.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True,
                        help="Exact config name from the accepted revision metadata; do not guess language labels")
    parser.add_argument("--split", choices=("train", "valid"), default="valid")
    parser.add_argument("--revision", required=True,
                        help="Immutable dataset commit SHA")
    parser.add_argument("--output", default="reports/indicvoices_schema.json")
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Install datasets first. No dataset files have been downloaded."
        ) from exc

    try:
        stream = load_dataset(
            "ai4bharat/IndicVoices",
            args.config,
            split=args.split,
            revision=args.revision,
            streaming=True,
        )
        features = stream.features
    except Exception as exc:
        raise SystemExit(
            "Could not inspect IndicVoices. Confirm the account holder accepted "
            "the current Hugging Face access conditions, that the revision/config/"
            "split exist, and that this runtime is authenticated. Original error: "
            + str(exc)
        ) from exc

    schema = {
        "dataset_id": "ai4bharat/IndicVoices",
        "revision": args.revision,
        "config": args.config,
        "split": args.split,
        "streaming": True,
        "features": {
            str(name): str(feature)
            for name, feature in features.items()
        },
        "candidate_identity_fields": [
            name for name in features
            if any(token in str(name).lower()
                   for token in ("speaker", "client", "participant", "voice"))
        ],
        "candidate_text_fields": [
            name for name in features
            if any(token in str(name).lower()
                   for token in ("text", "transcript", "verbatim", "normalized"))
        ],
        "candidate_audio_fields": [
            name for name in features
            if any(token in str(name).lower()
                   for token in ("audio", "path", "file", "wave"))
        ],
        "rows_read": 0,
        "audio_read": False,
        "speaker_values_read": False,
        "next_step": (
            "Review the actual feature names and identity scope. Map the verified "
            "source fields into the canonical JSONL required by "
            "indicvoices_speaker_split.py. Do not infer that speaker IDs are global "
            "or stable unless the dataset documentation confirms it."
        ),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(schema, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
    print(json.dumps(schema, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
