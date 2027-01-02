"""Command-line entry point for SOVEREIGN ASR."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .engine import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    LANGUAGE_NAMES,
    SovereignASR,
    list_languages,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sovereign-asr",
        description="Run local IndicConformer speech recognition for Indian languages.",
    )
    parser.add_argument("audio", nargs="?", help="Path to a WAV/FLAC audio file.")
    parser.add_argument("--language", "-l", help="Language code, e.g. hi, bn, as, gu.")
    parser.add_argument("--decoder", choices=("ctc", "rnnt"), default="ctc")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--offline", action="store_true", help="Use only locally cached model files.")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    parser.add_argument("--output", "-o", type=Path, help="Write output to this file instead of stdout.")
    parser.add_argument("--list-languages", action="store_true", help="Print supported language codes.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_languages:
        print(json.dumps(list_languages(), ensure_ascii=False, indent=2))
        return 0
    if not args.audio:
        parser.error("audio is required unless --list-languages is used")
    if not args.language:
        parser.error("--language is required (for example --language hi)")

    try:
        recognizer = SovereignASR(
            model_id=args.model_id,
            revision=args.revision,
            device=args.device,
            decoder=args.decoder,
            local_files_only=args.offline,
        )
        result = recognizer.transcribe(args.audio, args.language)
        output = result.text if args.format == "text" else json.dumps(
            result.to_dict(), ensure_ascii=False, indent=2
        )

        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(output + "\n", encoding="utf-8")
            print(f"Saved transcription to {args.output}", file=sys.stderr)
        else:
            print(output)
        return 0
    except Exception as exc:
        print(f"sovereign-asr: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
