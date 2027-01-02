#!/usr/bin/env python3
"""Run a public Bhojpuri ASR fallback on the held-out speaker-disjoint pilot split.

This is an independent baseline, not the AI4Bharat Indic-Transcribe Core / itdb
pipeline and not a replacement for its tokenizer checks or attestation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import random
import statistics
import time
import unicodedata
import wave
from pathlib import Path
from typing import Any

import regex as grapheme_regex

MODEL_REPO = "OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx"
DATASET_ID = "ai4bharat/Rural_Women_ASR_v2"
DATASET_LICENSE = "CC-BY-4.0"
MODEL_REVISION = "f27c7d4a70c7faf3f161a3873b7eed1b4b3b40f0"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    return rows


def normalize(value: str) -> str:
    # Chunk transcripts may contain source markup such as <breathing> and
    # <Persistent-noise-start>. Keep the original in CSV; strip markup only
    # in the scored reference because these are annotations, not spoken words.
    value = re.sub(r"<[^>]*>", " ", value)
    value = unicodedata.normalize("NFC", value).casefold()
    value = "".join(
        " " if unicodedata.category(ch).startswith("P") else ch
        for ch in value
    )
    return " ".join(value.split())


def edit_distance(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (x != y),
            ))
        previous = current
    return previous[-1]


def score(reference: str, hypothesis: str) -> dict[str, Any]:
    ref = normalize(reference)
    hyp = normalize(hypothesis)
    ref_words, hyp_words = ref.split(), hyp.split()
    ref_chars = grapheme_regex.findall(r"\X", ref)
    hyp_chars = grapheme_regex.findall(r"\X", hyp)

    # Annotation-only references (for example, <unintelligible>) have no
    # lexical ground truth. Retain the model output, but do not manufacture
    # a WER/CER score or add its hypothesis length to aggregate edit counts.
    if not ref_words or not ref_chars:
        return {
            "scorable": False,
            "reference_words": len(ref_words),
            "word_edits": None,
            "wer": None,
            "reference_graphemes": len(ref_chars),
            "char_edits": None,
            "cer": None,
            "hypothesis_words_on_empty_reference": len(hyp_words),
            "hypothesis_graphemes_on_empty_reference": len(hyp_chars),
        }

    word_edits = edit_distance(ref_words, hyp_words)
    char_edits = edit_distance(ref_chars, hyp_chars)
    return {
        "scorable": True,
        "reference_words": len(ref_words),
        "word_edits": word_edits,
        "wer": word_edits / len(ref_words),
        "reference_graphemes": len(ref_chars),
        "char_edits": char_edits,
        "cer": char_edits / len(ref_chars),
        "hypothesis_words_on_empty_reference": 0,
        "hypothesis_graphemes_on_empty_reference": 0,
    }


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("cannot calculate a percentile from no values")
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def speaker_cluster_bootstrap_ci(
    rows: list[dict[str, Any]], *, resamples: int = 10000, seed: int = 20270102
) -> dict[str, Any]:
    """Percentile CIs from resampling whole speakers, not individual clips."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row.get("scorable"):
            groups.setdefault(str(row["speaker_id"]), []).append(row)
    speakers = sorted(groups)
    if len(speakers) < 2:
        raise ValueError("speaker-cluster bootstrap requires at least two scorable speakers")

    rng = random.Random(seed)
    draws: dict[str, list[float]] = {
        "wer_micro": [], "wer_macro": [], "cer_micro": [], "cer_macro": []
    }
    for _ in range(resamples):
        sample_rows: list[dict[str, Any]] = []
        for _ in speakers:
            sample_rows.extend(groups[rng.choice(speakers)])
        ref_words = sum(int(row["reference_words"]) for row in sample_rows)
        word_edits = sum(int(row["word_edits"]) for row in sample_rows)
        ref_chars = sum(int(row["reference_graphemes"]) for row in sample_rows)
        char_edits = sum(int(row["char_edits"]) for row in sample_rows)
        draws["wer_micro"].append(word_edits / ref_words)
        draws["wer_macro"].append(statistics.mean(float(row["wer"]) for row in sample_rows))
        draws["cer_micro"].append(char_edits / ref_chars)
        draws["cer_macro"].append(statistics.mean(float(row["cer"]) for row in sample_rows))

    return {
        "method": "speaker-cluster percentile bootstrap; whole speakers resampled with replacement",
        "resamples": resamples,
        "seed": seed,
        "confidence_level": 0.95,
        "intervals": {
            key: [_percentile(values, 0.025), _percentile(values, 0.975)]
            for key, values in draws.items()
        },
    }

def load_model(revision: str):
    import os
    import posixpath
    import onnx_asr
    from huggingface_hub import HfApi

    # Discover actual published paths rather than assuming the export directory.
    files = HfApi().list_repo_files(repo_id=MODEL_REPO, revision=revision)
    print("MODEL_REPOSITORY_FILES_BEGIN")
    for name in files:
        print("MODEL_FILE=" + name)
    print("MODEL_REPOSITORY_FILES_END")

    vocab_files = [p for p in files if posixpath.basename(p) == "vocab.json"]
    added_files = [p for p in files if posixpath.basename(p) == "added_tokens.json"]
    config_files = [p for p in files if posixpath.basename(p) == "config.json"]
    encoders = [p for p in files if posixpath.basename(p) in (
        "encoder_model_int8.onnx", "encoder_model.onnx", "encoder_model_quantized.onnx"
    )]
    decoders = [p for p in files if posixpath.basename(p) in (
        "decoder_model_merged_int8.onnx",
        "decoder_model_merged.onnx",
        "decoder_model_merged_quantized.onnx",
    )]
    if not vocab_files or not added_files or not config_files or not encoders or not decoders:
        raise RuntimeError(
            "Incomplete ONNX repo layout: "
            f"vocab={vocab_files}, added_tokens={added_files}, config={config_files}, "
            f"encoders={encoders}, decoders={decoders}"
        )

    # Pick the most compact complete pair and find a common model directory.
    encoder = next((p for p in encoders if p.endswith("_int8.onnx")), encoders[0])
    decoder = next((p for p in decoders if p.endswith("_int8.onnx")), decoders[0])
    quantization = "int8" if encoder.endswith("_int8.onnx") and decoder.endswith("_int8.onnx") else None
    variant_dir = posixpath.dirname(encoder)

    def matching_variant(candidates: list[str], label: str) -> str:
        exact = [p for p in candidates if posixpath.dirname(p) == variant_dir]
        if exact:
            return exact[0]
        raise RuntimeError(f"No {label} file alongside selected {variant_dir} ONNX graphs: {candidates}")

    vocab_file = matching_variant(vocab_files, "vocab.json")
    added_file = matching_variant(added_files, "added_tokens.json")
    config_file = matching_variant(config_files, "config.json")
    chosen = [vocab_file, added_file, config_file, encoder, decoder]
    common_dir = posixpath.commonpath([posixpath.dirname(p) for p in chosen])
    subfolder = "" if common_dir in ("", ".") else common_dir
    print("MODEL_SELECTED_ENCODER=" + encoder)
    print("MODEL_SELECTED_DECODER=" + decoder)
    print("MODEL_SELECTED_SUBFOLDER=" + (subfolder or "<repo-root>"))
    print("MODEL_SELECTED_QUANTIZATION=" + str(quantization))
    return onnx_asr.load_model(
        "whisper",
        repo_id=MODEL_REPO,
        revision=revision,
        subfolder=subfolder,
        quantization=quantization,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="Export root containing manifest.jsonl and audio/")
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Optional cap for a quick smoke run; 0 means all test rows")
    args = parser.parse_args()

    root = args.root.resolve()
    manifest_path = args.test_manifest.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(manifest_path)
    if args.max_samples:
        if args.max_samples < 1:
            raise ValueError("--max-samples must be positive")
        rows = rows[:args.max_samples]
    if not rows:
        raise ValueError("test manifest is empty")
    if any(row.get("lang") != "bho" for row in rows):
        raise ValueError("all rows must be Bhojpuri (lang=bho)")

    # Verify each WAV and the exporter's content-addressed filename before
    # running any model inference.
    audio_paths: dict[str, Path] = {}
    total_audio_seconds = 0.0
    for row in rows:
        sid = str(row["id"])
        audio_path = (root / str(row["audio_filepath"])).resolve()
        if root not in audio_path.parents or not audio_path.is_file():
            raise ValueError(f"missing or unsafe audio path for {sid}: {audio_path}")
        digest = hashlib.sha256(audio_path.read_bytes()).hexdigest()
        if not sid.endswith(digest[:20]):
            raise ValueError(f"audio hash / sample ID mismatch: {sid}")
        with wave.open(str(audio_path), "rb") as wav:
            if wav.getnframes() <= 0 or wav.getframerate() <= 0:
                raise ValueError(f"invalid WAV: {sid}")
            duration = wav.getnframes() / wav.getframerate()
        if abs(duration - float(row["duration"])) > max(0.25, duration * 0.01):
            raise ValueError(f"manifest duration mismatch: {sid}")
        total_audio_seconds += duration
        audio_paths[sid] = audio_path

    from huggingface_hub import HfApi
    model_revision = HfApi().model_info(MODEL_REPO, revision=MODEL_REVISION).sha
    if model_revision != MODEL_REVISION:
        raise RuntimeError(f"model revision mismatch: requested={MODEL_REVISION}, resolved={model_revision}")
    print(f"MODEL_REPO={MODEL_REPO}")
    print(f"MODEL_REVISION={model_revision}")
    print(f"TEST_UTTERANCES={len(rows)}")
    print(f"TEST_SPEAKERS={len({str(row['speaker_id']) for row in rows})}")
    print(f"TEST_AUDIO_SECONDS={total_audio_seconds:.3f}")
    print("MODEL_LANGUAGE_ARGUMENT=hi (Whisper has no dedicated Bhojpuri token; see model card)")
    model = load_model(model_revision)

    prediction_rows = []
    per_sample_rows = []
    inference_seconds = 0.0
    for index, row in enumerate(rows, 1):
        sid = str(row["id"])
        started = time.perf_counter()
        hypothesis = str(model.recognize(str(audio_paths[sid]), language="hi")).strip()
        inference_seconds += time.perf_counter() - started
        metric = score(str(row["text"]), hypothesis)
        prediction_rows.append({
            "model": MODEL_REPO,
            "model_revision": model_revision,
            "sample_id": sid,
            "speaker_id": row["speaker_id"],
            "reference_raw": row["text"],
            "reference_scored": normalize(str(row["text"])),
            "reference_scorable": bool(metric["scorable"]),
            "hypothesis": hypothesis,
        })
        per_sample_rows.append({
            "sample_id": sid,
            "speaker_id": row["speaker_id"],
            **metric,
        })
        if index % 10 == 0 or index == len(rows):
            print(f"INFERENCE_PROGRESS={index}/{len(rows)}", flush=True)

    def write_csv(path: Path, data: list[dict[str, Any]]) -> None:
        fields = list(data[0])
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(data)

    write_csv(output_dir / "predictions.csv", prediction_rows)
    write_csv(output_dir / "per_sample_metrics.csv", per_sample_rows)

    scorable_rows = [row for row in per_sample_rows if row.get("scorable")]
    unscorable_rows = [row for row in per_sample_rows if not row.get("scorable")]
    if not scorable_rows:
        raise RuntimeError("no scorable references remain after annotation normalization")

    ref_words = sum(int(row["reference_words"]) for row in scorable_rows)
    word_edits = sum(int(row["word_edits"]) for row in scorable_rows)
    ref_chars = sum(int(row["reference_graphemes"]) for row in scorable_rows)
    char_edits = sum(int(row["char_edits"]) for row in scorable_rows)
    bootstrap = speaker_cluster_bootstrap_ci(per_sample_rows)
    summary = {
        "status": "COMPLETED_INDEPENDENT_BHOJPURI_BASELINE",
        "official_itdb_status": "NOT_RUN_GATED_CORE_TOKENIZER_UNVERIFIED",
        "model": MODEL_REPO,
        "model_revision": model_revision,
        "model_quantization": "int8",
        "model_language_argument": "hi",
        "model_language_note": "Whisper has no dedicated Bhojpuri token; this Bhojpuri fine-tune documents language=hi.",
        "dataset": DATASET_ID,
        "dataset_split": "Bhojpuri",
        "dataset_license": DATASET_LICENSE,
        "source_manifest": str(manifest_path),
        "samples": len(rows),
        "scorable_samples": len(scorable_rows),
        "unscorable_reference_samples": len(unscorable_rows),
        "speakers": len({str(row["speaker_id"]) for row in rows}),
        "scorable_speakers": len({str(row["speaker_id"]) for row in scorable_rows}),
        "unscorable_reference_outputs": [
            {
                "sample_id": row["sample_id"],
                "speaker_id": row["speaker_id"],
                "hypothesis_words": int(row["hypothesis_words_on_empty_reference"]),
                "hypothesis_graphemes": int(row["hypothesis_graphemes_on_empty_reference"]),
            }
            for row in unscorable_rows
        ],
        "audio_hours": total_audio_seconds / 3600,
        "inference_seconds": inference_seconds,
        "real_time_factor": inference_seconds / total_audio_seconds if total_audio_seconds else None,
        "normalization": "NFC + casefold + punctuation-to-space + whitespace collapse; strips angle-bracket annotation tags only; no transliteration or diacritic removal",
        "wer_micro": word_edits / ref_words if ref_words else 0.0,
        "wer_macro": statistics.mean(float(row["wer"]) for row in scorable_rows),
        "cer_micro": char_edits / ref_chars if ref_chars else 0.0,
        "cer_macro": statistics.mean(float(row["cer"]) for row in scorable_rows),
        "reference_words": ref_words,
        "word_edits": word_edits,
        "reference_graphemes": ref_chars,
        "char_edits": char_edits,
        "speaker_cluster_bootstrap_95_ci": bootstrap,
        "caveats": [
            "This is an external public Bhojpuri Whisper-small baseline, not Indic-Transcribe Core.",
            "It is inference-only; no fine-tuning or checkpoint update occurred.",
            "The model card documents repetition and duplicate English-gloss errors on a sample clip.",
            "The 500-clip corpus is a pilot, not a representative population benchmark.",
            "Annotation-only references that normalize to empty are flagged and excluded from WER/CER.",
        ],
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
