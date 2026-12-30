#!/usr/bin/env python3
"""Speaker-balanced Common Voice 19 test evaluation for SOVEREIGN TinyASR.

This is a read-speech benchmark, not a spontaneous-conversation test. It uses
only the pinned public test TSVs and matching audio TARs, with 30 speaker
clusters per language and at most two clips per speaker. The output contains
aggregate metrics only; no audio, raw transcripts, speaker IDs or hypotheses
are uploaded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
import tarfile
import tempfile
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from huggingface_hub import hf_hub_download
from sovereign_fast.transcribe import load_pravega, read_audio, transcribe_one
from tinyasr_runtime import load_tinyasr_pack, tinyasr_pack_for_language

DATASET_ID = "fsicoli/common_voice_19_0"
DATASET_REVISION = "590c8abec6cf7c8d06e650f1438e60332a796e11"
DATASET_LICENSE = "CC0-1.0"
LANGUAGES = {
    "as": "assamese",
    "bn": "bengali",
    "hi": "hindi",
    "or": "odia",
}
SPEAKER_TARGET_CAP_PER_LANGUAGE = 100
MAX_CLIPS_PER_SPEAKER = 2
DEFAULT_SEED = 20261230
BOOTSTRAP_REPLICATES = 2000


def _stable_key(seed: int, language: str, value: str) -> str:
    return hashlib.sha256(f"{seed}:{language}:{value}".encode("utf-8")).hexdigest()


def select_balanced_rows(
    rows: list[dict[str, str]],
    language: str,
    *,
    speaker_count: int = SPEAKERS_PER_LANGUAGE,
    clips_per_speaker: int = MAX_CLIPS_PER_SPEAKER,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, str]]:
    """Select fixed speakers and cap each speaker's clip count deterministically."""
    if speaker_count < 2 or clips_per_speaker < 1:
        raise ValueError("speaker_count must be >=2 and clips_per_speaker >=1")
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        speaker = str(row.get("client_id") or "").strip()
        filename = Path(str(row.get("path") or "")).name
        sentence = str(row.get("sentence") or "").strip()
        if speaker and filename and sentence:
            grouped[speaker].append({**row, "_filename": filename, "_speaker_id": speaker})
    if len(grouped) < speaker_count:
        raise ValueError(
            f"{language}: only {len(grouped)} speakers with valid test rows; "
            f"need {speaker_count}"
        )
    chosen_speakers = sorted(
        grouped,
        key=lambda speaker: _stable_key(seed, language, "speaker:" + speaker),
    )[:speaker_count]
    selected = []
    for speaker in chosen_speakers:
        candidates = sorted(
            grouped[speaker],
            key=lambda row: _stable_key(seed, language, "clip:" + row["_filename"]),
        )
        selected.extend(candidates[:clips_per_speaker])
    filenames = [row["_filename"] for row in selected]
    if len(filenames) != len(set(filenames)):
        raise ValueError(f"{language}: duplicate clip filenames in selected sample")
    if len({row["_speaker_id"] for row in selected}) != speaker_count:
        raise ValueError(f"{language}: speaker balancing failed")
    return selected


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
    for i, token_left in enumerate(left, 1):
        current = [i]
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


def _load_test_samples(language_code: str, language: str, work_dir: Path, seed: int):
    metadata_path = Path(hf_hub_download(
        repo_id=DATASET_ID,
        filename=f"transcript/{language_code}/test.tsv",
        revision=DATASET_REVISION,
        repo_type="dataset",
        token=False,
    ))
    with metadata_path.open("r", encoding="utf-8", newline="") as handle:
        metadata_rows = list(csv.DictReader(handle, delimiter="\t"))
    available_speakers = {
        str(row.get("client_id") or "").strip()
        for row in metadata_rows
        if str(row.get("client_id") or "").strip()
        and str(row.get("sentence") or "").strip()
        and Path(str(row.get("path") or "")).name
    }
    target_speakers = min(SPEAKER_TARGET_CAP_PER_LANGUAGE, len(available_speakers))
    if target_speakers < 30:
        raise ValueError(
            f"{language}: only {target_speakers} valid test speakers; "
            "need at least 30 for the expanded speaker-aware comparison"
        )
    selected = select_balanced_rows(
        metadata_rows, language, speaker_count=target_speakers, seed=seed,
    )
    selected_by_name = {row["_filename"]: row for row in selected}

    archive_path = Path(hf_hub_download(
        repo_id=DATASET_ID,
        filename=f"audio/{language_code}/test/{language_code}_test_0.tar",
        revision=DATASET_REVISION,
        repo_type="dataset",
        token=False,
    ))
    audio_dir = work_dir / language_code
    audio_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    with tarfile.open(archive_path, mode="r:") as archive:
        for member in archive:
            if not member.isfile():
                continue
            filename = Path(member.name).name
            if filename not in selected_by_name:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise RuntimeError(f"{language}: could not read archive member {filename}")
            payload = source.read()
            if not payload:
                raise RuntimeError(f"{language}: empty audio file {filename}")
            target = audio_dir / filename
            target.write_bytes(payload)
            written[filename] = target

    missing = sorted(set(selected_by_name) - set(written))
    if missing:
        raise RuntimeError(f"{language}: {len(missing)} selected clips missing from test archive")

    samples = []
    for row in selected:
        path = written[row["_filename"]]
        audio, duration, audio_meta = read_audio(path)
        if duration < 0.25:
            raise RuntimeError(f"{language}: selected audio is too short: {path.name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        samples.append({
            "language": language,
            "language_code": language_code,
            "speaker_id": row["_speaker_id"],
            "reference": str(row["sentence"]),
            "audio": audio,
            "duration_seconds": duration,
            "audio_sha256": digest,
            "source_sample_rate_hz": audio_meta["source_sample_rate_hz"],
        })
    if len({item["speaker_id"] for item in samples}) != target_speakers:
        raise RuntimeError(
            f"{language}: selected sample has {len({item['speaker_id'] for item in samples})} "
            f"speakers, expected {target_speakers}"
        )
    return samples


def _score_aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    we = sum(row["wer_errors"] for row in rows)
    wu = sum(row["wer_units"] for row in rows)
    ce = sum(row["cer_errors"] for row in rows)
    cu = sum(row["cer_units"] for row in rows)
    return {
        "clips": len(rows),
        "speakers": len({row["speaker_id"] for row in rows}),
        "wer_errors": we,
        "wer_units": wu,
        "WER_percent": 100.0 * we / wu if wu else None,
        "cer_errors": ce,
        "cer_units": cu,
        "CER_percent": 100.0 * ce / cu if cu else None,
        "mean_latency_seconds": statistics.mean(row["latency_seconds"] for row in rows),
        "mean_RTF": statistics.mean(row["latency_seconds"] / row["duration_seconds"] for row in rows),
    }


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lo, hi = int(position), min(int(position) + 1, len(ordered) - 1)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] * (hi - position) + ordered[hi] * (position - lo)


def paired_speaker_bootstrap(
    baseline_rows: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_SEED + 991,
) -> dict[str, Any]:
    base = {(row["language"], row["audio_sha256"]): row for row in baseline_rows}
    cand = {(row["language"], row["audio_sha256"]): row for row in candidate_rows}
    if set(base) != set(cand):
        raise ValueError("paired baseline/candidate audio rows do not match")
    languages = sorted({row["language"] for row in baseline_rows})
    grouped: dict[str, dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]] = {}
    for language in languages:
        groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for key, base_row in base.items():
            if key[0] == language:
                candidate = cand[key]
                if base_row["speaker_id"] != candidate["speaker_id"]:
                    raise ValueError("speaker ID mismatch in paired clip")
                groups[base_row["speaker_id"]].append((base_row, candidate))
        grouped[language] = groups
    rng = random.Random(seed)
    macro_deltas = []
    for _ in range(replicates):
        language_deltas = []
        for language in languages:
            groups = grouped[language]
            speaker_ids = sorted(groups)
            be = bu = ce = cu = 0
            for _draw in speaker_ids:
                speaker = rng.choice(speaker_ids)
                for b_row, c_row in groups[speaker]:
                    be += b_row["wer_errors"]
                    bu += b_row["wer_units"]
                    ce += c_row["wer_errors"]
                    cu += c_row["wer_units"]
            if bu and cu:
                language_deltas.append((be / bu - ce / cu) * 100.0)
        macro_deltas.append(statistics.mean(language_deltas))
    per_language = {}
    for language in languages:
        bgroups = grouped[language]
        deltas = []
        lang_seed = seed + sum(ord(char) for char in language)
        lang_rng = random.Random(lang_seed)
        speaker_ids = sorted(bgroups)
        for _ in range(replicates):
            be = bu = ce = cu = 0
            for _draw in speaker_ids:
                speaker = lang_rng.choice(speaker_ids)
                for b_row, c_row in bgroups[speaker]:
                    be += b_row["wer_errors"]
                    bu += b_row["wer_units"]
                    ce += c_row["wer_errors"]
                    cu += c_row["wer_units"]
            deltas.append((be / bu - ce / cu) * 100.0)
        per_language[language] = {
            "speakers": len(speaker_ids),
            "WER_improvement_pp_95_ci": [_percentile(deltas, 0.025), _percentile(deltas, 0.975)],
        }
    return {
        "replicates": replicates,
        "seed": seed,
        "unit": "speaker cluster, resampled within language; paired baseline/candidate clips",
        "macro_WER_improvement_pp_95_ci": [
            _percentile(macro_deltas, 0.025), _percentile(macro_deltas, 0.975)
        ],
        "per_language": per_language,
    }


def run_benchmark(output_dir: Path, *, threads: int = 4, seed: int = DEFAULT_SEED):
    import torch
    if not 1 <= threads <= 64:
        raise ValueError("threads must be between 1 and 64")
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    with tempfile.TemporaryDirectory(prefix="sovereign-common-voice-") as tmp:
        work_dir = Path(tmp)
        samples: dict[str, list[dict[str, Any]]] = {}
        for code, language in LANGUAGES.items():
            samples[language] = _load_test_samples(code, language, work_dir, seed)

        scored: dict[str, list[dict[str, Any]]] = {
            "pravega_beam": [],
            "tinyasr_int4": [],
        }
        model_load_seconds: dict[str, dict[str, float]] = defaultdict(dict)
        for language, clips in samples.items():
            started = time.perf_counter()
            model, _ = load_pravega(language, "beam", threads, offline=False)
            model_load_seconds["pravega_beam"][language] = time.perf_counter() - started
            route = {"backend": "pravega", "decoder": "beam", "language": language}
            try:
                for clip in clips:
                    hypothesis, elapsed, _ = transcribe_one(
                        model, route, clip["audio"], clip["duration_seconds"]
                    )
                    scored["pravega_beam"].append({
                        **score_pair(clip["reference"], hypothesis),
                        "language": language,
                        "speaker_id": clip["speaker_id"],
                        "audio_sha256": clip["audio_sha256"],
                        "latency_seconds": elapsed,
                        "duration_seconds": clip["duration_seconds"],
                    })
            finally:
                del model

        loaded_packs = {}
        runtime_assets = {}
        try:
            for language, clips in samples.items():
                route = tinyasr_pack_for_language(language)
                pack = route["pack"]
                if pack not in loaded_packs:
                    started = time.perf_counter()
                    loaded_packs[pack] = load_tinyasr_pack(
                        pack, threads=threads, beam=4, offline=False
                    )
                    model_load_seconds["tinyasr_int4"][pack] = time.perf_counter() - started
                    runtime_assets[pack] = dict(loaded_packs[pack].asset_hashes)
                runner = loaded_packs[pack]
                for clip in clips:
                    hypothesis, elapsed = runner.transcribe(clip["audio"], route["language_code"])
                    scored["tinyasr_int4"].append({
                        **score_pair(clip["reference"], hypothesis),
                        "language": language,
                        "speaker_id": clip["speaker_id"],
                        "audio_sha256": clip["audio_sha256"],
                        "latency_seconds": elapsed,
                        "duration_seconds": clip["duration_seconds"],
                    })
        finally:
            for runner in loaded_packs.values():
                runner.close()

    baseline = scored["pravega_beam"]
    candidate = scored["tinyasr_int4"]
    base_agg = _score_aggregate(baseline)
    cand_agg = _score_aggregate(candidate)
    per_language = {}
    for language in sorted(samples):
        base = _score_aggregate([row for row in baseline if row["language"] == language])
        cand = _score_aggregate([row for row in candidate if row["language"] == language])
        per_language[language] = {
            "sample": {
                "clips": base["clips"],
                "speakers": base["speakers"],
                "max_clips_per_speaker": MAX_CLIPS_PER_SPEAKER,
            },
            "pravega_beam": base,
            "tinyasr_int4": cand,
            "WER_improvement_pp": base["WER_percent"] - cand["WER_percent"],
            "CER_improvement_pp": base["CER_percent"] - cand["CER_percent"],
            "latency_speedup": base["mean_latency_seconds"] / cand["mean_latency_seconds"],
        }
    macro_base_wer = statistics.mean(per_language[lang]["pravega_beam"]["WER_percent"] for lang in per_language)
    macro_candidate_wer = statistics.mean(per_language[lang]["tinyasr_int4"]["WER_percent"] for lang in per_language)
    macro_base_cer = statistics.mean(per_language[lang]["pravega_beam"]["CER_percent"] for lang in per_language)
    macro_candidate_cer = statistics.mean(per_language[lang]["tinyasr_int4"]["CER_percent"] for lang in per_language)
    bootstrap = paired_speaker_bootstrap(baseline, candidate, seed=seed + 991)

    summary = {
        "status": "completed",
        "task": "speaker-balanced Common Voice 19 test comparison",
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "license": DATASET_LICENSE,
            "provenance": "unofficial Hugging Face mirror of Mozilla Common Voice 19.0",
            "split": "test",
            "seed": seed,
            "speaker_target_cap_per_language": SPEAKER_TARGET_CAP_PER_LANGUAGE,
            "speaker_clusters_per_language": {
                language: len({clip["speaker_id"] for clip in clips})
                for language, clips in samples.items()
            },
            "max_clips_per_speaker": MAX_CLIPS_PER_SPEAKER,
            "selected_clips_per_language": {
                language: len(clips) for language, clips in samples.items()
            },
            "selected_speakers_per_language": {
                language: len({clip["speaker_id"] for clip in clips})
                for language, clips in samples.items()
            },
        },
        "models": {
            "baseline": "Pravega full-context beam",
            "candidate": "TinyASR INT4 full-context second pass, beam=4",
            "device": "CPU",
            "threads": threads,
            "tinyasr_model_revision": "fd84d0d9d53869464859e521b7e783ddae89f056",
            "tinyasr_library_revision": "c2e03f26442ab2e4b9e14c3919a85eede2f86d84",
        },
        "aggregate": {
            "micro": {
                "pravega_beam": base_agg,
                "tinyasr_int4": cand_agg,
                "WER_improvement_pp": base_agg["WER_percent"] - cand_agg["WER_percent"],
                "CER_improvement_pp": base_agg["CER_percent"] - cand_agg["CER_percent"],
                "latency_speedup": base_agg["mean_latency_seconds"] / cand_agg["mean_latency_seconds"],
            },
            "macro_WER_pravega_percent": macro_base_wer,
            "macro_WER_tinyasr_percent": macro_candidate_wer,
            "macro_WER_improvement_pp": macro_base_wer - macro_candidate_wer,
            "macro_CER_pravega_percent": macro_base_cer,
            "macro_CER_tinyasr_percent": macro_candidate_cer,
            "macro_CER_improvement_pp": macro_base_cer - macro_candidate_cer,
        },
        "per_language": per_language,
        "paired_speaker_bootstrap": bootstrap,
        "model_load_seconds": dict(model_load_seconds),
        "tinyasr_runtime_assets": runtime_assets,
        "methodology": {
            "paired_audio": True,
            "audio_hashes_match": {
                "pravega": sorted(row["audio_sha256"] for row in baseline)
                == sorted(row["audio_sha256"] for row in candidate)
            },
            "speaker_clustered_uncertainty": True,
            "audio_preprocessing": "mono float32 16 kHz via SOVEREIGN's pinned read_audio utility",
            "normalization": "NFC, casefold, punctuation removed, letters/numbers/marks preserved",
            "training_or_finetuning": False,
            "raw_audio_or_transcripts_uploaded": False,
        },
        "limitations": [
            "Common Voice is prompted/read speech, not spontaneous/conversational speech.",
            "Dataset is an unofficial Hugging Face mirror; split mapping and provenance must be reviewed before formal external claims.",
            "Potential overlap of Common Voice with prior ASR training data is unknown; this test is speaker-clustered within its public test split, not verified training-speaker-disjoint.",
            "At most 100 speaker clusters per language (all available speakers when fewer than 100) and at most two utterances per selected speaker.",
            "No noisy-field or natural turn-taking validation.",
            "TinyASR model-weight licence conflict remains unresolved; research-only.",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()
    summary = run_benchmark(args.out_dir, threads=args.threads, seed=args.seed)
    print(json.dumps({
        "status": summary["status"],
        "clips": summary["dataset"]["selected_clips_per_language"],
        "speakers": summary["dataset"]["selected_speakers_per_language"],
        "micro_WER_improvement_pp": summary["aggregate"]["micro"]["WER_improvement_pp"],
        "macro_WER_improvement_pp": summary["aggregate"]["macro_WER_improvement_pp"],
        "speaker_bootstrap_95_ci": summary["paired_speaker_bootstrap"]["macro_WER_improvement_pp_95_ci"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
