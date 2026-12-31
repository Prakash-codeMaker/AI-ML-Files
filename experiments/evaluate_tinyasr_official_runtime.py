#!/usr/bin/env python3
"""Evaluate a TinyASR TZF model with the publisher's native Rust runtime.

Only aggregate WER/CER leaves the workflow. Per-clip hypotheses remain in the
subprocess pipe and are never written to an artifact.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import unicodedata

import soundfile as sf
import numpy as np


LANGUAGE_FILES = {
    "as": "assamese",
    "bn": "bengali",
    "or": "odia",
    "hi": "hindi",
    "gu": "gujarati",
}


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def edit_distance(a, b) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (x != y),
            ))
        previous = current
    return previous[-1]


def build_manifest(bundle: Path, languages: list[str], clips: int, work: Path) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    manifest = work / "runtime_eval_manifest.tsv"
    rows = []
    for lang in languages:
        if lang not in LANGUAGE_FILES:
            raise ValueError(f"Unsupported evaluation language: {lang}")
        jsonl = bundle / "tinyasr" / f"dev_{LANGUAGE_FILES[lang]}.jsonl"
        if not jsonl.is_file():
            raise FileNotFoundError(jsonl)
        samples = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(samples) < clips:
            raise RuntimeError(f"Need {clips} DEV examples for {lang}, found {len(samples)}")
        for idx, row in enumerate(samples[:clips]):
            audio_path = (jsonl.resolve().parent / row["audio"]).resolve()
            audio, rate = sf.read(audio_path, dtype="float32", always_2d=True)
            if rate != 16000 or audio.shape[1] != 1:
                raise RuntimeError(f"Expected 16 kHz mono audio: {audio_path}; got {rate} Hz/{audio.shape[1]} ch")
            pcm = np.asarray(audio[:, 0], dtype="<f4")
            raw_path = work / f"{lang}_{idx:03d}.f32"
            raw_path.write_bytes(pcm.tobytes())
            reference = row["text"].strip()
            if "\t" in reference or "\n" in reference or "\r" in reference:
                raise RuntimeError(f"Transcript contains TSV control characters: {jsonl} row {idx}")
            rows.append(f"{lang}\t{raw_path}\t{reference}\n")
    manifest.write_text("".join(rows), encoding="utf-8")
    return manifest


def summarize(rows: list[dict]) -> dict:
    by_language = {}
    totals = {
        "word_errors": 0, "reference_words": 0,
        "char_errors": 0, "reference_characters": 0,
        "hypothesis_words": 0, "hypothesis_characters": 0,
    }
    blank_outputs = 0
    for row in rows:
        lang = row["language"]
        reference = normalize(row["reference"])
        hypothesis = normalize(row["hypothesis"])
        ref_words, hyp_words = reference.split(), hypothesis.split()
        ref_chars = [c for c in reference if not c.isspace()]
        hyp_chars = [c for c in hypothesis if not c.isspace()]
        we = edit_distance(ref_words, hyp_words)
        ce = edit_distance(ref_chars, hyp_chars)
        cell = by_language.setdefault(lang, {
            "examples": 0, "word_errors": 0, "reference_words": 0,
            "hypothesis_words": 0, "char_errors": 0, "reference_characters": 0,
            "hypothesis_characters": 0, "blank_outputs": 0,
        })
        cell["examples"] += 1
        cell["word_errors"] += we
        cell["reference_words"] += len(ref_words)
        cell["hypothesis_words"] += len(hyp_words)
        cell["char_errors"] += ce
        cell["reference_characters"] += len(ref_chars)
        cell["hypothesis_characters"] += len(hyp_chars)
        cell["blank_outputs"] += int(not hypothesis)
        blank_outputs += int(not hypothesis)
        totals["word_errors"] += we
        totals["reference_words"] += len(ref_words)
        totals["char_errors"] += ce
        totals["reference_characters"] += len(ref_chars)
        totals["hypothesis_words"] += len(hyp_words)
        totals["hypothesis_characters"] += len(hyp_chars)

    for cell in by_language.values():
        cell["wer"] = cell["word_errors"] / max(1, cell["reference_words"])
        cell["cer"] = cell["char_errors"] / max(1, cell["reference_characters"])
        cell["hypothesis_to_reference_word_ratio"] = (
            cell["hypothesis_words"] / max(1, cell["reference_words"])
        )
        cell["hypothesis_to_reference_character_ratio"] = (
            cell["hypothesis_characters"] / max(1, cell["reference_characters"])
        )

    return {
        "examples": len(rows),
        "languages": by_language,
        "macro_wer": sum(v["wer"] for v in by_language.values()) / max(1, len(by_language)),
        "macro_cer": sum(v["cer"] for v in by_language.values()) / max(1, len(by_language)),
        "micro_wer": totals["word_errors"] / max(1, totals["reference_words"]),
        "micro_cer": totals["char_errors"] / max(1, totals["reference_characters"]),
        **totals,
        "blank_outputs": blank_outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--vad", type=Path, required=True)
    parser.add_argument("--runtime-bin", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--languages", default="as,bn,or")
    parser.add_argument("--clips-per-language", type=int, default=2)
    parser.add_argument("--beam", type=int, default=4)
    args = parser.parse_args()

    languages = [x.strip() for x in args.languages.split(",") if x.strip()]
    manifest = build_manifest(args.bundle.resolve(), languages, args.clips_per_language, args.work_dir.resolve())
    proc = subprocess.run(
        [
            str(args.runtime_bin.resolve()),
            str(args.model.resolve()),
            str(args.vad.resolve()),
            str(manifest),
            str(args.beam),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Official TinyASR runtime failed ({proc.returncode}):\n{proc.stderr[-12000:]}")
    rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip().startswith("{")]
    if len(rows) != len(languages) * args.clips_per_language:
        raise RuntimeError(f"Runtime returned {len(rows)} rows, expected {len(languages) * args.clips_per_language}")
    summary = {
        "status": "completed",
        "runtime": "official dkaraush/tinyasr Rust runtime",
        "runtime_beam": args.beam,
        "evaluation_languages": languages,
        "dev_examples_per_language": args.clips_per_language,
        "publisher_test_split_accessed": False,
        "model_file": args.model.name,
        "metrics": summarize(rows),
        "normalization": "Unicode NFC; whitespace collapsed for WER; CER uses Unicode code points excluding whitespace; punctuation preserved.",
        "raw_audio_or_per_utterance_hypotheses_included": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
