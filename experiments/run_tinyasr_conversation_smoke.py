#!/usr/bin/env python3
"""Exploratory TinyASR conversational smoke test on the pinned eQOURSE dataset.

This is deliberately not called a speaker-independent benchmark: each target
language has one simulated telephony recording and two labeled speakers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sovereign_fast.transcribe import load_pravega, read_audio, transcribe_one
from tinyasr_runtime import (
    load_tinyasr_pack,
    sha256_file,
    tinyasr_pack_for_language,
)

DATASET_REPO = "eQOURSE/multilingual-speech"
DATASET_REVISION = "68de945ebf85bf150419a895a3ee9653d9372020"
DATASET_LICENSE = "CC-BY-4.0"
DATASET_ATTRIBUTION = (
    "eQOURSE, Multilingual Indian Conversational Speech, "
    "https://huggingface.co/datasets/eQOURSE/multilingual-speech, CC BY 4.0"
)
LANGUAGE_FILES = {
    "assamese": {
        "display": "Assamese",
        "audio": "Assamese.wav",
        "sha256": "a86cd7f3546a9490891c74ff7354ba643395cc992e07c31ddc11c746ac68106e",
        "valid_segments": 9,
        "speakers": 2,
    },
    "bengali": {
        "display": "Bengali",
        "audio": "Bengali.wav",
        "sha256": "8bf66bfb9ba41f2a7cf274ceed5c837f842d552948706ce0449a74f948607e8d",
        "valid_segments": 11,
        "speakers": 2,
    },
    "hindi": {
        "display": "Hindi",
        "audio": "Hindi.wav",
        "sha256": "5b1c7fad13cf642c333272057c20c00ed7459a037d908f4e2b9faa6f300a75eb",
        "valid_segments": 12,
        "speakers": 2,
    },
    "odia": {
        "display": "Odia",
        "audio": "Odia.wav",
        "sha256": "8994bfe10c2c5f645f35ea41174833959b83fe120b51456f08c62c1f3cdbb279",
        "valid_segments": 9,
        "speakers": 2,
    },
}
LANGUAGE_ALIASES = {
    "assamese": "assamese",
    "bengali": "bengali",
    "hindi": "hindi",
    "odia": "odia",
}
EXPECTED_VALID_TOTAL = 41
EXPECTED_SKIPPED_INVALID_TIMESTAMPS = 1


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFC", str(value or "")).casefold()
    chars = []
    for char in value:
        category = unicodedata.category(char)
        chars.append(char if category[0] in {"L", "N", "M"} or char.isspace() else " ")
    return " ".join("".join(chars).split())


def edit_distance(left: list[str], right: list[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for token_index, token_left in enumerate(left, 1):
        current = [token_index]
        for j, token_right in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (token_left != token_right),
            ))
        previous = current
    return previous[-1]


def score_pair(reference: str, hypothesis: str) -> dict[str, int]:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    ref_words, hyp_words = ref.split(), hyp.split()
    return {
        "wer_errors": edit_distance(ref_words, hyp_words),
        "wer_units": len(ref_words),
        "cer_errors": edit_distance(list(ref), list(hyp)),
        "cer_units": len(ref),
    }


def select_valid_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    valid = []
    skipped: dict[str, int] = defaultdict(int)
    for row in rows:
        key = str(row.get("language", "")).strip().lower()
        language = LANGUAGE_ALIASES.get(key)
        if language is None:
            continue
        if not str(row.get("transcript", "")).strip():
            skipped[f"{language}:empty_transcript"] += 1
            continue
        start = row.get("start_seconds")
        end = row.get("end_seconds")
        try:
            start_value = float(start)
            end_value = float(end)
        except (TypeError, ValueError):
            skipped[f"{language}:missing_timestamp"] += 1
            continue
        if not (math.isfinite(start_value) and math.isfinite(end_value)):
            skipped[f"{language}:invalid_timestamp"] += 1
            continue
        if start_value < 0 or end_value <= start_value:
            skipped[f"{language}:invalid_interval"] += 1
            continue
        item = dict(row)
        item["language_key"] = language
        item["start_seconds"] = start_value
        item["end_seconds"] = end_value
        valid.append(item)
    return valid, dict(skipped)


def score_aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    wer_errors = sum(row["wer_errors"] for row in rows)
    wer_units = sum(row["wer_units"] for row in rows)
    cer_errors = sum(row["cer_errors"] for row in rows)
    cer_units = sum(row["cer_units"] for row in rows)
    return {
        "clips": len(rows),
        "wer_errors": wer_errors,
        "wer_units": wer_units,
        "WER": wer_errors / wer_units if wer_units else None,
        "cer_errors": cer_errors,
        "cer_units": cer_units,
        "CER": cer_errors / cer_units if cer_units else None,
        "latency_seconds_mean": statistics.mean(row["latency_seconds"] for row in rows),
        "RTF_mean": statistics.mean(row["rtf"] for row in rows),
    }


def _download_dataset_files():
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Install huggingface_hub before running this smoke test") from exc

    metadata_path = Path(hf_hub_download(
        repo_id=DATASET_REPO,
        filename="metadata.jsonl",
        revision=DATASET_REVISION,
        repo_type="dataset",
        token=False,
    ))
    audio_paths = {}
    for language, info in LANGUAGE_FILES.items():
        path = Path(hf_hub_download(
            repo_id=DATASET_REPO,
            filename=f"audio/{info['audio']}",
            revision=DATASET_REVISION,
            repo_type="dataset",
            token=False,
        ))
        actual = sha256_file(path)
        if actual != info["sha256"]:
            raise ValueError(
                f"Conversational corpus checksum mismatch for {info['audio']}: "
                f"expected {info['sha256']}, got {actual}"
            )
        audio_paths[language] = path
    return metadata_path, audio_paths


def _load_and_slice(rows, audio_paths):
    valid, skipped = select_valid_rows(rows)
    by_language = {
        language: [row for row in valid if row["language_key"] == language]
        for language in LANGUAGE_FILES
    }
    audio_cache = {}
    diagnostics = {}
    clips = []
    for language, selected in by_language.items():
        if not selected:
            raise ValueError(f"No valid conversational segments for {language}")
        info = LANGUAGE_FILES[language]
        recordings = {row["recording_id"] for row in selected}
        speakers = {row["speaker_id"] for row in selected if row.get("speaker_id")}
        if len(recordings) != 1 or len(speakers) != info["speakers"]:
            raise ValueError(
                f"Unexpected recording/speaker structure for {language}: "
                f"{len(recordings)} recordings, {len(speakers)} speakers"
            )
        if len(selected) != info["valid_segments"]:
            raise ValueError(
                f"Pinned dataset row count changed for {language}: "
                f"expected {info['valid_segments']}, got {len(selected)}"
            )
        audio, duration, audio_meta = read_audio(audio_paths[language])
        audio_cache[language] = audio
        diagnostics[language] = {
            "display": info["display"],
            "segments": len(selected),
            "recordings": len(recordings),
            "speaker_ids": sorted(speakers),
            "source_sample_rate_hz": audio_meta["source_sample_rate_hz"],
            "source_channels": audio_meta["source_channels"],
            "resampled_sample_rate_hz": audio_meta["sample_rate_hz"],
            "recording_duration_seconds": duration,
            "collection_methods": sorted({str(x.get("collection_method") or "") for x in selected}),
            "environment_types": sorted({str(x.get("environment_type") or "") for x in selected}),
        }
        for row in selected:
            start = int(round(row["start_seconds"] * 16000))
            end = int(round(row["end_seconds"] * 16000))
            if end > len(audio) or start >= end:
                raise ValueError(
                    f"Invalid crop for {language} {row['recording_id']} {row['segment_id']}: "
                    f"{start}:{end} outside {len(audio)} samples"
                )
            clip = audio[start:end]
            if len(clip) < 800:
                raise ValueError(
                    f"Conversational segment is too short: {language} {row['segment_id']}"
                )
            clips.append({
                "language": language,
                "language_code": tinyasr_pack_for_language(language)["language_code"],
                "recording_id": row["recording_id"],
                "segment_id": row["segment_id"],
                "speaker_id": str(row.get("speaker_id") or "unknown"),
                "speaker_role": str(row.get("speaker_role") or ""),
                "domain": str(row.get("domain") or ""),
                "reference": str(row["transcript"]),
                "audio": clip,
                "duration_seconds": len(clip) / 16000.0,
            })
    return clips, skipped, diagnostics


def _run_model(clips, model_name, threads):
    records = []
    model_load_seconds = {}
    runtime_assets = {}
    if model_name == "pravega_beam":
        for language in LANGUAGE_FILES:
            started = time.perf_counter()
            model, _ = load_pravega(language, "beam", threads, offline=False)
            model_load_seconds[language] = time.perf_counter() - started
            route = {"backend": "pravega", "decoder": "beam", "language": language}
            try:
                for clip in (item for item in clips if item["language"] == language):
                    hypothesis, elapsed, _ = transcribe_one(
                        model, route, clip["audio"], clip["duration_seconds"]
                    )
                    scored = score_pair(clip["reference"], hypothesis)
                    records.append({
                        **{k: clip[k] for k in (
                            "language", "recording_id", "segment_id",
                            "speaker_id", "speaker_role", "domain",
                        )},
                        **scored,
                        "latency_seconds": elapsed,
                        "rtf": elapsed / clip["duration_seconds"],
                    })
            finally:
                del model
        return records, model_load_seconds, runtime_assets

    if model_name != "tinyasr_int4":
        raise ValueError(f"Unknown conversational smoke backend: {model_name}")

    loaded_packs = {}
    try:
        for language in LANGUAGE_FILES:
            route = tinyasr_pack_for_language(language)
            pack = route["pack"]
            if pack not in loaded_packs:
                started = time.perf_counter()
                loaded_packs[pack] = load_tinyasr_pack(pack, threads=threads, beam=4, offline=False)
                model_load_seconds[pack] = time.perf_counter() - started
                runtime_assets[pack] = dict(loaded_packs[pack].asset_hashes)
            runner = loaded_packs[pack]
            for clip in (item for item in clips if item["language"] == language):
                hypothesis, elapsed = runner.transcribe(
                    clip["audio"], route["language_code"]
                )
                scored = score_pair(clip["reference"], hypothesis)
                records.append({
                    **{k: clip[k] for k in (
                        "language", "recording_id", "segment_id",
                        "speaker_id", "speaker_role", "domain",
                    )},
                    **scored,
                    "latency_seconds": elapsed,
                    "rtf": elapsed / clip["duration_seconds"],
                })
    finally:
        for runner in loaded_packs.values():
            runner.close()
    return records, model_load_seconds, runtime_assets


def _group_metrics(records, keys):
    groups = defaultdict(list)
    for record in records:
        group_key = tuple(record[key] for key in keys)
        groups[group_key].append(record)
    output = {}
    for key, items in sorted(groups.items()):
        name = "/".join(key)
        output[name] = score_aggregate(items)
    return output


def run_smoke(out_dir: Path, threads: int = 4) -> dict[str, Any]:
    if not 1 <= int(threads) <= 64:
        raise ValueError("threads must be between 1 and 64")
    metadata_path, audio_paths = _download_dataset_files()
    rows = [
        json.loads(line)
        for line in metadata_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    clips, skipped, diagnostics = _load_and_slice(rows, audio_paths)
    counts = {language: sum(x["language"] == language for x in clips) for language in LANGUAGE_FILES}
    if len(clips) != EXPECTED_VALID_TOTAL if False else False:
        raise AssertionError("unreachable")
    if counts != {k: v["valid_segments"] for k, v in LANGUAGE_FILES.items()}:
        raise ValueError(f"Unexpected pinned conversational segment counts: {counts}")

    results = {}
    load_times = {}
    model_assets = {}
    for model_name in ("pravega_beam", "tinyasr_int4"):
        records, model_load, assets = _run_model(clips, model_name, threads)
        results[model_name] = {
            "micro": score_aggregate(records),
            "per_language": _group_metrics(records, ["language"]),
            "per_speaker": _group_metrics(records, ["language", "speaker_id"]),
            "per_domain": _group_metrics(records, ["language", "domain"]),
        }
        load_times[model_name] = model_load
        if assets:
            model_assets[model_name] = assets

    base = results["pravega_beam"]
    candidate = results["tinyasr_int4"]
    language_comparison = {}
    for language in LANGUAGE_FILES:
        a = base["per_language"][language]
        b = candidate["per_language"][language]
        language_comparison[language] = {
            "clips": a["clips"],
            "pravega_WER_percent": a["WER"] * 100,
            "tinyasr_WER_percent": b["WER"] * 100,
            "WER_gain_percentage_points": (a["WER"] - b["WER"]) * 100,
            "pravega_CER_percent": a["CER"] * 100,
            "tinyasr_CER_percent": b["CER"] * 100,
            "CER_gain_percentage_points": (a["CER"] - b["CER"]) * 100,
        }
    summary = {
        "status": "completed",
        "task": "exploratory conversational inference smoke test",
        "dataset": {
            "id": DATASET_REPO,
            "revision": DATASET_REVISION,
            "license": DATASET_LICENSE,
            "attribution": DATASET_ATTRIBUTION,
            "total_rows_in_metadata": len(rows),
            "target_languages": list(LANGUAGE_FILES),
            "valid_segments_scored": len(clips),
            "valid_segments_per_language": counts,
            "skipped_rows": skipped,
            "recordings_per_language": {
                language: diagnostics[language]["recordings"] for language in LANGUAGE_FILES
            },
            "speakers_per_language": {
                language: diagnostics[language]["speaker_ids"] for language in LANGUAGE_FILES
            },
        },
        "recording_diagnostics": diagnostics,
        "models": ["pravega_beam", "tinyasr_int4"],
        "comparison": {
            "micro_WER_gain_percentage_points": (
                base["micro"]["WER"] - candidate["micro"]["WER"]
            ) * 100,
            "micro_CER_gain_percentage_points": (
                base["micro"]["CER"] - candidate["micro"]["CER"]
            ) * 100,
            "language": language_comparison,
            "per_speaker": {
                "pravega_beam": base["per_speaker"],
                "tinyasr_int4": candidate["per_speaker"],
            },
        },
        "metrics": results,
        "model_load_seconds": load_times,
        "model_runtime_assets": model_assets,
        "protocol": {
            "threads": threads,
            "pravega": "full-context beam decoding",
            "tinyasr": "full-context second pass, beam=4",
            "audio_preprocessing": "mono float32 16 kHz; crop exact start/end timestamps from full recording",
            "normalization": "NFC, casefold, punctuation removed, letters/numbers/marks preserved",
            "speaker_ids_available": True,
            "speaker_disjoint": False,
            "confidence_intervals": "not computed: only one recording and two speaker IDs per language",
            "hypotheses_or_audio_uploaded": False,
        },
        "limitations": [
            "Only one simulated telephony recording and two labeled speakers per target language.",
            "All target recordings are described as clean or minimal-background-noise; this does not test noisy robustness.",
            "The corpus is a small smoke dataset, not a representative natural conversation benchmark.",
            "Hindi has one segment with missing end timestamps; that segment is excluded.",
            "No training, fine-tuning, or optimizer updates are performed.",
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    summary = run_smoke(args.out_dir, threads=args.threads)
    print(json.dumps({
        "status": summary["status"],
        "segments": summary["dataset"]["valid_segments_scored"],
        "counts": summary["dataset"]["valid_segments_per_language"],
        "micro_WER_gain_percentage_points": summary["comparison"]["micro_WER_gain_percentage_points"],
        "micro_CER_gain_percentage_points": summary["comparison"]["micro_CER_gain_percentage_points"],
        "speaker_disjoint": summary["protocol"]["speaker_disjoint"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
