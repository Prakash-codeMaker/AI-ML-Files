#!/usr/bin/env python3
"""Build private per-language SentencePiece text inputs from IndicVoices gold TRAIN.

The pinned upstream TinyASR tokenizer expects one UTF-8 transcript per line.
This script validates the paired sample manifests/audio first, then writes only
the gold TRAIN transcript text needed by train/train_tokenizer.py.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from validate_indicvoices_archive_sample import validate_sample

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ("assamese", "bengali", "hindi", "odia")


def _normalise_line(value: Any) -> str:
    # Keep script/graphemes and punctuation; only collapse whitespace so each
    # utterance stays on one SentencePiece input line.
    return " ".join(str(value or "").replace("\r", " ").replace("\n", " ").split())


def build_tokenizer_text(
    sample_dir: Path,
    output_dir: Path,
    *,
    languages: tuple[str, ...] = LANGUAGES,
) -> dict[str, Any]:
    if not languages or len(set(languages)) != len(languages):
        raise ValueError("languages must be non-empty and unique")
    if any(language not in LANGUAGES for language in languages):
        raise ValueError("unsupported language requested")
    sample = sample_dir.resolve(strict=True)
    output = output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite tokenizer text directory: {output}")
    if sample == output or sample in output.parents or output in sample.parents:
        raise ValueError("tokenizer text directory must be separate from the sample directory")
    if output == ROOT or ROOT in output.parents:
        raise ValueError("refusing to write private transcripts inside the Git repository")

    # Validate the complete source sample (split, paired manifests, audio hashes,
    # sample rate/channel count and speaker-HMAC policy) before extracting text.
    audit = validate_sample(sample, expected_languages=languages)
    output.parent.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}.staging-", dir=output.parent
    ) as temp_name:
        staging = Path(temp_name)
        for language in languages:
            source = sample / f"gold_train_{language}.jsonl"
            destination = staging / f"{language}.txt"
            rows = 0
            characters = 0
            with source.open("r", encoding="utf-8") as reader, destination.open(
                "x", encoding="utf-8", newline="\n"
            ) as writer:
                for line_number, line in enumerate(reader, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("split") != "train" or row.get("language") != language:
                        raise ValueError(
                            f"{source.name}:{line_number}: non-TRAIN or wrong-language row"
                        )
                    text = _normalise_line(row.get("text"))
                    if not text:
                        raise ValueError(f"{source.name}:{line_number}: empty gold transcript")
                    writer.write(text + "\n")
                    rows += 1
                    characters += len(text)
            if rows != audit["languages"][language]["rows"]:
                raise ValueError(f"{language}: tokenizer corpus row count does not match validated sample")
            summaries[language] = {
                "training_lines": rows,
                "characters": characters,
                "tokenizer_vocab_size": 1024,
            }

        manifest = {
            "status": "gold_train_tokenizer_text_ready",
            "source": "ai4bharat/IndicVoices full-length archives",
            "source_split": "train_only",
            "language_order": list(languages),
            "tokenizer": {
                "upstream": "TelegramMessenger/TinyASR",
                "revision": "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239",
                "entrypoint": "train/train_tokenizer.py",
                "implementation": "SentencePiece BPE",
                "vocab_size_per_language": 1024,
                "normalization_rule_name": "identity",
                "byte_fallback": False,
                "split_digits": True,
            },
            "privacy": {
                "raw_speaker_ids_written": False,
                "audio_paths_written": False,
                "speaker_hmacs_written": False,
                "transcripts_written_locally": True,
            },
            "languages": summaries,
        }
        (staging / "summary.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        staging.rename(output)

    return {
        "status": "gold_train_tokenizer_text_ready",
        "output_dir": str(output),
        "languages": summaries,
        "total_training_lines": sum(item["training_lines"] for item in summaries.values()),
        "transcript_values_printed": False,
        "source_audio_reopened": False,
        "publisher_valid_test_accessed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--languages", default=",".join(LANGUAGES))
    args = parser.parse_args()
    languages = tuple(item.strip().lower() for item in args.languages.split(",") if item.strip())
    try:
        result = build_tokenizer_text(args.sample_dir, args.output_dir, languages=languages)
    except Exception as exc:
        raise SystemExit(f"indicvoices-tokenizer-text: {exc}") from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
