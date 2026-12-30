#!/usr/bin/env python3
"""Frozen CPU ASR evaluator for the locked Indic DiarBench test split.

The model-preflight mode downloads and smoke-tests pinned local checkpoints using
synthetic silence only. The evaluation mode requires the matching preflight
manifest, runs offline, and writes aggregate metrics only. It never exports
audio, transcripts, hypotheses, sample IDs, recording IDs, speaker IDs or
demographics.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import resource
import shutil
import statistics
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.indic_diarbench_contract import (
    crop_bounds as contract_crop_bounds,
    classify_segments as contract_classify_segments,
    language_code as contract_language_code,
    validate_row as contract_validate_row,
    validate_segments as contract_validate_segments,
)

DATASET_ID = "sarvamai/indic-diarbench"
DATASET_REVISION = "2edac741ebf5aa3b669dfef9a584ddb344d210e4"
DATASET_SPLIT = "test"
DATASET_LICENSE = "CC-BY-4.0"
DATASET_ATTRIBUTION = (
    "Mehendale et al., Indic DiarBench: A Multilingual Joint Diarization "
    "and ASR Benchmark for Indian Languages, Interspeech 2026, "
    "DOI 10.21437/Interspeech.2026-2484"
)
SAMPLE_RATE = 16_000
TARGET_LANGUAGES = ("assamese", "bengali", "hindi", "odia")
LANGUAGE_CONFIGS = {
    "assamese": "Assamese",
    "bengali": "Bengali",
    "hindi": "Hindi",
    "odia": "Odia",
}
LANGUAGE_CODES = {
    "assamese": {"assamese", "as", "as-in"},
    "bengali": {"bengali", "bn", "bn-in"},
    "hindi": {"hindi", "hi", "hi-in"},
    "odia": {"odia", "oriya", "or", "or-in"},
}
EXPECTED_TEST_ROWS = {
    "assamese": 27,
    "bengali": 104,
    "hindi": 94,
    "odia": 48,
}
CONDITIONS = ("near_field", "far_field", "in_the_wild")
CONDITION_ALIASES = {
    "near field": "near_field",
    "near-field": "near_field",
    "near_field": "near_field",
    "far field": "far_field",
    "far-field": "far_field",
    "far_field": "far_field",
    "in the wild": "in_the_wild",
    "in-the-wild": "in_the_wild",
    "in_the_wild": "in_the_wild",
}
PRAVEGA_REPO = "dheeyantra/pravega-streaming-asr-v1"
PRAVEGA_REVISION = "5c3ef886ca037b9b5d0df62348796ce2dcdca69c"
INDICCONFORMER_REPO = "yashwork-byte/indic-conformer-600m-int8-onnx"
INDICCONFORMER_REVISION = "9c590ef62f537c30de47df62e525539938549f13"
TINYASR_WEIGHTS_REPO = "TelegramMessenger/TinyASR"
TINYASR_WEIGHTS_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
TINYASR_RUNTIME_REPO = "dkaraush/tinyasr"
TINYASR_RUNTIME_COMMIT = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
TINYASR_API_VERSION = 10
MODEL_SET = {
    "tinyasr_int4": {
        "repo": TINYASR_WEIGHTS_REPO,
        "revision": TINYASR_WEIGHTS_REVISION,
        "runtime_repo": TINYASR_RUNTIME_REPO,
        "runtime_commit": TINYASR_RUNTIME_COMMIT,
        "decoder": "native C API, full-context file mode, beam 4",
    },
    "pravega_beam": {
        "repo": PRAVEGA_REPO,
        "revision": PRAVEGA_REVISION,
        "decoder": "beam+LM",
    },
    "indicconformer_int8_ctc": {
        "repo": INDICCONFORMER_REPO,
        "revision": INDICCONFORMER_REVISION,
        "decoder": "CTC",
    },
    "indicconformer_int8_rnnt": {
        "repo": INDICCONFORMER_REPO,
        "revision": INDICCONFORMER_REVISION,
        "decoder": "RNNT",
    },
}
PRIMARY_BASELINE = "pravega_beam"
BOOTSTRAP_REPLICATES = 5_000
BOOTSTRAP_SEED = 20261229
DURATION_TOLERANCE_SECONDS = 0.25
OVERLAP_EPSILON_SECONDS = 1e-6
TURN_CONTEXT_PADDING_SECONDS = 0.150
TRACK_A = "track_a_non_overlap"
TRACK_B = "track_b_overlap"
TRACK_NAMES = (TRACK_A, TRACK_B)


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
    if not ref:
        raise ValueError("reference text is empty after normalization")
    try:
        import regex
    except ImportError as exc:
        raise RuntimeError(
            "The regex package is required for Unicode extended-grapheme CER."
        ) from exc
    ref_words, hyp_words = ref.split(), hyp.split()
    ref_graphemes = regex.findall(r"\X", ref)
    hyp_graphemes = regex.findall(r"\X", hyp)
    return {
        "wer_errors": edit_distance(ref_words, hyp_words),
        "wer_units": len(ref_words),
        "cer_errors": edit_distance(ref_graphemes, hyp_graphemes),
        "cer_units": len(ref_graphemes),
    }


def parse_timestamp(value: Any) -> float:
    if not isinstance(value, (int, float)):
        raise ValueError("timestamps must be numeric seconds in the pinned Arrow schema")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError("timestamp must be finite and non-negative")
    return result


def normalize_language(value: Any, expected: str) -> str:
    code = contract_language_code(str(value or ""))
    expected_code = contract_language_code(expected)
    if code != expected_code:
        raise ValueError(
            f"row language does not match selected dataset configuration {expected}"
        )
    return expected


def normalize_condition(value: Any) -> str:
    raw = str(value or "").strip().casefold().replace("_", " ")
    raw = " ".join(raw.split())
    condition = CONDITION_ALIASES.get(raw)
    if condition is None:
        condition = CONDITION_ALIASES.get(str(value or "").strip().casefold())
    if condition not in CONDITIONS:
        raise ValueError("dataset_type has an unrecognised acoustic condition")
    return condition


def excluded_overlap_indices(segments: list[Mapping[str, Any]]) -> set[int]:
    """Exclude both turns of every positive-duration cross-speaker overlap."""
    parsed = []
    for index, segment in enumerate(segments):
        speaker = str(segment.get("speaker_id") or "").strip()
        if not speaker:
            raise ValueError("speaker_id is blank; overlap cannot be assessed safely")
        start = parse_timestamp(segment.get("start_time"))
        end = parse_timestamp(segment.get("end_time"))
        if end <= start:
            raise ValueError("turn end_time must be greater than start_time")
        parsed.append((index, speaker, start, end))

    excluded: set[int] = set()
    for left in range(len(parsed)):
        left_index, left_speaker, left_start, left_end = parsed[left]
        for right in range(left + 1, len(parsed)):
            right_index, right_speaker, right_start, right_end = parsed[right]
            if left_speaker == right_speaker:
                continue
            intersection = min(left_end, right_end) - max(left_start, right_start)
            if intersection > OVERLAP_EPSILON_SECONDS:
                excluded.add(left_index)
                excluded.add(right_index)
    return excluded


def build_turn_crops(
    waveform,
    segments: list[Mapping[str, Any]],
    *,
    language: str,
    condition: str,
    recording_id: str,
    sample_id: str,
    duration_seconds: float,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build 150 ms padded crops for non-overlap ASR and overlap stress tracks."""
    import numpy as np

    waveform = np.ascontiguousarray(np.asarray(waveform, dtype=np.float32))
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError("audio must be a non-empty mono waveform")
    if not np.isfinite(waveform).all():
        raise ValueError("audio contains non-finite samples")
    if not recording_id or not sample_id:
        raise ValueError("recording_id and sample_id must be non-empty")
    actual_duration = len(waveform) / SAMPLE_RATE
    if abs(actual_duration - duration_seconds) > max(
        DURATION_TOLERANCE_SECONDS, 0.01 * duration_seconds
    ):
        raise ValueError("audio duration disagrees with duration_seconds metadata")

    checked_segments = contract_validate_segments(segments, duration_seconds)
    classification = contract_classify_segments(checked_segments)
    selected_by_track = {
        TRACK_A: set(classification["non_overlap"]),
        TRACK_B: set(classification["overlap"]),
    }
    samples = {track: [] for track in TRACK_NAMES}
    overlap_turn_seconds = 0.0

    for segment in checked_segments:
        index = int(segment["index"])
        start = float(segment["start_time"])
        end = float(segment["end_time"])
        reference = str(segment["transcript"])
        if index in selected_by_track[TRACK_B]:
            overlap_turn_seconds += end - start
            track = TRACK_B
        else:
            track = TRACK_A

        first, last = contract_crop_bounds(
            start,
            end,
            actual_duration,
            sample_rate=SAMPLE_RATE,
            padding_seconds=TURN_CONTEXT_PADDING_SECONDS,
        )
        crop = np.ascontiguousarray(waveform[first:last], dtype=np.float32)
        if crop.size == 0:
            raise ValueError("annotated turn produced an empty audio crop")
        crop_sha = hashlib.sha256(crop.astype("<f4", copy=False).tobytes()).hexdigest()
        # This key is internal only: it is never exported in the artifact.
        key_material = "\0".join((
            DATASET_ID, DATASET_REVISION, language, recording_id, sample_id, str(index)
        ))
        crop_key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()
        samples[track].append({
            "crop_key": crop_key,
            "crop_sha256": crop_sha,
            "recording_id": recording_id,
            "language": language,
            "condition": condition,
            "reference": reference,
            "audio": crop,
            "audio_seconds": crop.size / SAMPLE_RATE,
        })

    return samples, {
        "annotated_turns": len(checked_segments),
        "overlap_excluded_turns": len(selected_by_track[TRACK_B]),
        "overlap_turn_seconds": overlap_turn_seconds,
        "track_a_non_overlap_turns": len(samples[TRACK_A]),
        "track_b_overlap_turns": len(samples[TRACK_B]),
    }


def decode_audio_payload(audio: Mapping[str, Any]):
    """Decode one encoded audio payload and resample/downmix to 16 kHz mono."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    raw = audio.get("bytes")
    path = audio.get("path")
    if raw is not None:
        source = io.BytesIO(bytes(raw))
        decoded, sample_rate = sf.read(source, dtype="float32", always_2d=True)
    elif path:
        path = str(path)
        if path.startswith(("http://", "https://", "hf://")):
            import fsspec
            with fsspec.open(path, "rb") as handle:
                decoded, sample_rate = sf.read(io.BytesIO(handle.read()), dtype="float32", always_2d=True)
        else:
            decoded, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    else:
        raise ValueError("audio field has neither bytes nor a path")
    if decoded.size == 0 or not np.isfinite(decoded).all():
        raise ValueError("audio payload is empty or non-finite")
    if int(sample_rate) <= 0:
        raise ValueError("audio sample rate is invalid")
    mono = np.ascontiguousarray(decoded.mean(axis=1), dtype=np.float32)
    if int(sample_rate) != SAMPLE_RATE:
        import math as _math
        divisor = _math.gcd(int(sample_rate), SAMPLE_RATE)
        mono = resample_poly(
            mono,
            SAMPLE_RATE // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32, copy=False)
    mono = np.ascontiguousarray(mono, dtype=np.float32)
    return mono, int(sample_rate)


def iter_locked_samples(spool_dir: Path):
    """Open TEST once; write temporary turn audio to disk and retain descriptors in RAM."""
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RuntimeError("datasets is required for the locked test evaluator") from exc

    import numpy as np

    spool_dir = Path(spool_dir)
    spool_dir.mkdir(parents=True, exist_ok=True)
    samples_by_track = {
        track: {language: [] for language in TARGET_LANGUAGES}
        for track in TRACK_NAMES
    }
    spool_handles: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}
    for language in TARGET_LANGUAGES:
        config = LANGUAGE_CONFIGS[language]
        stream = load_dataset(
            DATASET_ID,
            config,
            split=DATASET_SPLIT,
            revision=DATASET_REVISION,
            streaming=True,
        )
        stream = stream.cast_column("audio", Audio(decode=False))
        row_count = 0
        unique_recordings: set[str] = set()
        sample_ids: set[str] = set()
        per_condition = defaultdict(lambda: {
            "clips": 0,
            "recording_ids": set(),
            "annotated_turns": 0,
            "overlap_excluded_turns": 0,
            "overlap_turn_seconds": 0.0,
            TRACK_A: 0,
            TRACK_B: 0,
        })
        for row in stream:
            row_count += 1
            descriptor = contract_validate_row(row, split=DATASET_SPLIT)
            row_language = normalize_language(row.get("language"), language)
            if descriptor["language"] != contract_language_code(language):
                raise ValueError("row language code differs from the frozen config")
            condition = normalize_condition(row.get("dataset_type"))
            recording_id = str(row.get("recording_id") or "").strip()
            sample_id = str(row.get("sample_id") or "").strip()
            if not recording_id or not sample_id:
                raise ValueError("test row is missing recording_id or sample_id")
            if sample_id in sample_ids:
                raise ValueError("duplicate sample_id within a dataset language config")
            sample_ids.add(sample_id)
            unique_recordings.add(recording_id)
            duration = float(row.get("duration_seconds") or 0.0)
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("duration_seconds must be positive and finite")
            segments = row.get("annotated_transcript")
            if not isinstance(segments, list) or not segments:
                raise ValueError("annotated_transcript must be a non-empty list")
            if row.get("num_segments") is not None and int(row["num_segments"]) != len(segments):
                raise ValueError("num_segments does not match annotated_transcript length")
            waveform, _source_sample_rate = decode_audio_payload(row["audio"])
            crops_by_track, counts = build_turn_crops(
                waveform,
                segments,
                language=row_language,
                condition=condition,
                recording_id=recording_id,
                sample_id=sample_id,
                duration_seconds=duration,
            )
            summary = per_condition[condition]
            summary["clips"] += 1
            summary["recording_ids"].add(recording_id)
            summary["annotated_turns"] += counts["annotated_turns"]
            summary["overlap_excluded_turns"] += counts["overlap_excluded_turns"]
            summary["overlap_turn_seconds"] += counts["overlap_turn_seconds"]
            for track in TRACK_NAMES:
                for item in crops_by_track[track]:
                    spool_name = f"{track}_{language}.f32"
                    spool_path = spool_dir / spool_name
                    handle = spool_handles.get(spool_name)
                    if handle is None:
                        handle = spool_path.open("wb")
                        spool_handles[spool_name] = handle
                    audio = item.pop("audio")
                    offset_bytes = handle.tell()
                    payload = audio.astype("<f4", copy=False).tobytes()
                    handle.write(payload)
                    item["audio_spool_path"] = str(spool_path)
                    item["audio_offset_bytes"] = offset_bytes
                    item["audio_samples"] = int(audio.size)
                    item["audio_seconds"] = int(audio.size) / SAMPLE_RATE
                    samples_by_track[track][language].append(item)
                    del audio, payload
                summary[track] += counts[
                    "track_a_non_overlap_turns" if track == TRACK_A
                    else "track_b_overlap_turns"
                ]
            del waveform, crops_by_track

        expected = EXPECTED_TEST_ROWS[language]
        if row_count != expected:
            raise ValueError(
                f"{language} test row count changed: expected {expected}, observed {row_count}"
            )
        if not samples_by_track[TRACK_A][language]:
            raise ValueError(f"{language} has no non-overlapping turns available for Track A")
        diagnostics[language] = {
            "test_clips_read": row_count,
            "unique_recording_groups": len(unique_recordings),
            "annotated_turns": sum(x["annotated_turns"] for x in per_condition.values()),
            "overlap_excluded_turns": sum(x["overlap_excluded_turns"] for x in per_condition.values()),
            "overlap_turn_seconds": round(
                sum(x["overlap_turn_seconds"] for x in per_condition.values()), 3
            ),
            "track_a_non_overlap_turns": len(samples_by_track[TRACK_A][language]),
            "track_b_overlap_turns": len(samples_by_track[TRACK_B][language]),
            "by_condition": {
                condition: {
                    "clips": info["clips"],
                    "recording_groups": len(info["recording_ids"]),
                    "annotated_turns": info["annotated_turns"],
                    "overlap_excluded_turns": info["overlap_excluded_turns"],
                    "overlap_turn_seconds": round(info["overlap_turn_seconds"], 3),
                    "track_a_non_overlap_turns": info[TRACK_A],
                    "track_b_overlap_turns": info[TRACK_B],
                }
                for condition, info in sorted(per_condition.items())
            },
        }
    for handle in spool_handles.values():
        handle.flush()
        handle.close()
    return samples_by_track, diagnostics


def _load_spooled_audio(item: Mapping[str, Any]):
    """Load one float32 crop from the temporary spool."""
    import numpy as np

    path = Path(str(item["audio_spool_path"]))
    offset = int(item["audio_offset_bytes"])
    count = int(item["audio_samples"])
    if offset < 0 or count <= 0 or offset % 4:
        raise ValueError("invalid float32 crop spool descriptor")
    if not path.is_file() or path.stat().st_size < offset + count * 4:
        raise ValueError("temporary audio spool is missing or truncated")
    mapped = np.memmap(path, mode="r", dtype="<f4", offset=offset, shape=(count,))
    audio = np.array(mapped, dtype=np.float32, copy=True)
    del mapped
    if not np.isfinite(audio).all():
        raise ValueError("spooled audio crop contains non-finite samples")
    return audio


def _aggregate_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"turns": 0, "recording_groups": 0, "WER": None, "CER": None}
    wer_errors = sum(row["wer_errors"] for row in rows)
    wer_units = sum(row["wer_units"] for row in rows)
    cer_errors = sum(row["cer_errors"] for row in rows)
    cer_units = sum(row["cer_units"] for row in rows)
    latencies = [float(row["latency_seconds"]) for row in rows]
    rtfs = [
        float(row["latency_seconds"]) / float(row["audio_seconds"])
        for row in rows if row["audio_seconds"] > 0
    ]
    return {
        "turns": len(rows),
        "recording_groups": len({row["recording_id"] for row in rows}),
        "WER": wer_errors / wer_units if wer_units else None,
        "CER": cer_errors / cer_units if cer_units else None,
        "wer_errors": wer_errors,
        "wer_units": wer_units,
        "cer_errors": cer_errors,
        "cer_units": cer_units,
        "latency_seconds": {
            "mean": statistics.mean(latencies) if latencies else None,
            "p50": percentile(latencies, 0.5),
            "p90": percentile(latencies, 0.9),
        },
        "real_time_factor": {
            "mean": statistics.mean(rtfs) if rtfs else None,
            "p50": percentile(rtfs, 0.5),
            "p90": percentile(rtfs, 0.9),
        },
    }


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(x) for x in values)
    position = (len(ordered) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def aggregate_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    per_language = {}
    per_language_condition = {}
    languages_present = sorted({row["language"] for row in rows})
    for language in languages_present:
        language_rows = [row for row in rows if row["language"] == language]
        per_language[language] = _aggregate_rows(language_rows)
        for condition in CONDITIONS:
            selected = [
                row for row in language_rows if row["condition"] == condition
            ]
            if selected:
                per_language_condition.setdefault(language, {})[condition] = _aggregate_rows(selected)
    language_wer = [
        entry["WER"] for entry in per_language.values() if entry["WER"] is not None
    ]
    language_cer = [
        entry["CER"] for entry in per_language.values() if entry["CER"] is not None
    ]
    total = _aggregate_rows(rows)
    total["macro_WER_over_covered_languages"] = (
        statistics.mean(language_wer) if language_wer else None
    )
    total["macro_CER_over_covered_languages"] = (
        statistics.mean(language_cer) if language_cer else None
    )
    total["coverage_languages"] = languages_present
    total["coverage_complete"] = set(languages_present) == set(TARGET_LANGUAGES)
    per_condition = {}
    for condition in CONDITIONS:
        selected = [row for row in rows if row["condition"] == condition]
        if selected:
            condition_lang_rates = []
            for language in sorted({x["language"] for x in selected}):
                entry = _aggregate_rows([
                    row for row in selected if row["language"] == language
                ])
                if entry["WER"] is not None:
                    condition_lang_rates.append(entry["WER"])
            condition_cer_rates = []
            for language in sorted({x["language"] for x in selected}):
                entry = _aggregate_rows([
                    row for row in selected if row["language"] == language
                ])
                if entry["CER"] is not None:
                    condition_cer_rates.append(entry["CER"])
            entry = _aggregate_rows(selected)
            entry["macro_WER_over_covered_languages"] = (
                statistics.mean(condition_lang_rates) if condition_lang_rates else None
            )
            entry["macro_CER_over_covered_languages"] = (
                statistics.mean(condition_cer_rates) if condition_cer_rates else None
            )
            entry["coverage_languages"] = sorted({x["language"] for x in selected})
            per_condition[condition] = entry
    return {
        "overall_micro": total,
        "per_language": per_language,
        "per_language_condition": per_language_condition,
        "per_condition": per_condition,
    }


def verify_matched_crop_sets(
    scored_by_model: Mapping[str, list[dict[str, Any]]],
    baseline: str = PRIMARY_BASELINE,
) -> dict[str, Any]:
    if baseline not in scored_by_model:
        raise ValueError("baseline model results are missing")
    baseline_by_key = {row["crop_key"]: row["crop_sha256"] for row in scored_by_model[baseline]}
    if len(baseline_by_key) != len(scored_by_model[baseline]):
        raise ValueError("baseline contains duplicate crop keys")
    for model, rows in scored_by_model.items():
        by_key = {row["crop_key"]: row["crop_sha256"] for row in rows}
        if len(by_key) != len(rows):
            raise ValueError(f"{model} contains duplicate crop keys")
        if by_key != baseline_by_key:
            raise ValueError(f"{model} did not process the exact baseline crop set")
    return {
        "matched": True,
        "models": sorted(scored_by_model),
        "turns_per_model": {name: len(rows) for name, rows in scored_by_model.items()},
        "unique_crops": len(baseline_by_key),
    }


def _grouped(rows: list[dict[str, Any]]) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["language"]][str(row["recording_id"])].append(row)
    return grouped


def paired_recording_bootstrap(
    scored_by_model: Mapping[str, list[dict[str, Any]]],
    *,
    baseline: str = PRIMARY_BASELINE,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    verify_matched_crop_sets(scored_by_model, baseline)
    baseline_rows = scored_by_model[baseline]
    results = {}
    baseline_groups = _grouped(baseline_rows)
    for candidate, candidate_rows in scored_by_model.items():
        if candidate == baseline:
            continue
        candidate_groups = _grouped(candidate_rows)
        if set(baseline_groups) != set(candidate_groups):
            raise ValueError(f"{candidate} language coverage differs from baseline")
        for language in baseline_groups:
            if set(baseline_groups[language]) != set(candidate_groups[language]):
                raise ValueError(f"{candidate} recording clusters differ for {language}")
        rng = random.Random(seed)
        macro_draws = []
        language_draws = {language: [] for language in baseline_groups}
        condition_draws: dict[str, dict[str, list[float]]] = {
            condition: defaultdict(list) for condition in CONDITIONS
        }
        condition_macro_draws: dict[str, list[float]] = {
            condition: [] for condition in CONDITIONS
        }
        for _ in range(replicates):
            lang_deltas = []
            condition_lang_deltas: dict[str, list[float]] = defaultdict(list)
            for language in sorted(baseline_groups):
                group_ids = sorted(baseline_groups[language])
                if len(group_ids) < 2:
                    raise ValueError(
                        f"{language} has fewer than two recording clusters; "
                        "recording-cluster uncertainty cannot be estimated"
                    )
                sampled = [rng.choice(group_ids) for _ in group_ids]
                base_err = base_units = cand_err = cand_units = 0
                base_condition = defaultdict(lambda: [0, 0])
                cand_condition = defaultdict(lambda: [0, 0])
                for recording_id in sampled:
                    for row in baseline_groups[language][recording_id]:
                        base_err += row["wer_errors"]
                        base_units += row["wer_units"]
                        values = base_condition[row["condition"]]
                        values[0] += row["wer_errors"]
                        values[1] += row["wer_units"]
                    for row in candidate_groups[language][recording_id]:
                        cand_err += row["wer_errors"]
                        cand_units += row["wer_units"]
                        values = cand_condition[row["condition"]]
                        values[0] += row["wer_errors"]
                        values[1] += row["wer_units"]
                if min(base_units, cand_units) <= 0:
                    raise ValueError("bootstrap sample has zero reference units")
                delta = (base_err / base_units - cand_err / cand_units) * 100.0
                language_draws[language].append(delta)
                lang_deltas.append(delta)
                for condition in CONDITIONS:
                    b = base_condition[condition]
                    c = cand_condition[condition]
                    if b[1] and c[1]:
                        condition_lang_deltas[condition].append(
                            (b[0] / b[1] - c[0] / c[1]) * 100.0
                        )
                        condition_draws[condition][language].append(
                            (b[0] / b[1] - c[0] / c[1]) * 100.0
                        )
            macro_draws.append(statistics.mean(lang_deltas))
            for condition in CONDITIONS:
                values = condition_lang_deltas.get(condition, [])
                if values:
                    condition_macro_draws[condition].append(statistics.mean(values))

        point_by_language = {}
        for language in sorted(baseline_groups):
            base = _aggregate_rows([
                row for row in baseline_rows if row["language"] == language
            ])["WER"]
            cand = _aggregate_rows([
                row for row in candidate_rows if row["language"] == language
            ])["WER"]
            point_by_language[language] = {
                "improvement_pp": (base - cand) * 100.0,
                "ci95_pp": [
                    percentile(language_draws[language], 0.025),
                    percentile(language_draws[language], 0.975),
                ],
                "recording_groups": len(baseline_groups[language]),
            }
        by_condition = {}
        for condition in CONDITIONS:
            if not condition_macro_draws[condition]:
                continue
            base_rows_condition = [x for x in baseline_rows if x["condition"] == condition]
            cand_rows_condition = [x for x in candidate_rows if x["condition"] == condition]
            base_by_lang = {
                lang: _aggregate_rows([x for x in base_rows_condition if x["language"] == lang])["WER"]
                for lang in sorted({x["language"] for x in base_rows_condition})
            }
            cand_by_lang = {
                lang: _aggregate_rows([x for x in cand_rows_condition if x["language"] == lang])["WER"]
                for lang in sorted({x["language"] for x in cand_rows_condition})
            }
            lang_deltas = {
                lang: (base_by_lang[lang] - cand_by_lang[lang]) * 100.0
                for lang in base_by_lang if base_by_lang[lang] is not None and cand_by_lang.get(lang) is not None
            }
            by_condition[condition] = {
                "coverage_languages": sorted(lang_deltas),
                "macro_improvement_pp_over_covered_languages": (
                    statistics.mean(lang_deltas.values()) if lang_deltas else None
                ),
                "ci95_pp_over_covered_languages": [
                    percentile(condition_macro_draws[condition], 0.025),
                    percentile(condition_macro_draws[condition], 0.975),
                ],
                "per_language": {
                    language: {
                        "improvement_pp": lang_deltas[language],
                        "ci95_pp": [
                            percentile(condition_draws[condition][language], 0.025),
                            percentile(condition_draws[condition][language], 0.975),
                        ],
                    }
                    for language in lang_deltas
                    if condition_draws[condition][language]
                },
            }
        baseline_aggregate = aggregate_model(baseline_rows)["overall_micro"]
        candidate_aggregate = aggregate_model(candidate_rows)["overall_micro"]
        base_macro = baseline_aggregate["macro_WER_over_covered_languages"]
        cand_macro = candidate_aggregate["macro_WER_over_covered_languages"]
        results[candidate] = {
            "paired_turns": len(baseline_rows),
            "coverage_languages": sorted(baseline_groups),
            "macro_improvement_pp_over_covered_languages": (base_macro - cand_macro) * 100.0,
            "macro_ci95_pp_over_covered_languages": [
                percentile(macro_draws, 0.025),
                percentile(macro_draws, 0.975),
            ],
            "per_language": point_by_language,
            "by_condition": by_condition,
            "method": (
                "paired non-parametric bootstrap; resample complete recording_id clusters "
                "with replacement within language; all acoustic-condition turns from a "
                "selected recording travel together; positive improvement favours candidate"
            ),
        }
    return {
        "replicates": replicates,
        "seed": seed,
        "baseline": baseline,
        "comparisons": results,
    }


def resource_peak_rss_mb() -> float:
    # GitHub-hosted Linux runners report ru_maxrss in KiB.
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tinyasr_runtime_fingerprints(
    library_path: Path,
    models_dir: Path,
) -> dict[str, Any]:
    """Fingerprint the exact local runtime, binding, bridge and pinned weight assets."""
    from experiments.run_tinyasr_fleurs_comparison import (
        load_asset_checksum_manifest,
        require_pack_paths,
    )

    library_path = Path(library_path).expanduser().resolve()
    models_dir = Path(models_dir).expanduser().resolve()
    if not library_path.is_file():
        raise FileNotFoundError(f"TinyASR native library is missing: {library_path}")
    packs = require_pack_paths(models_dir)
    manifest = load_asset_checksum_manifest(models_dir, packs)
    manifest_path = models_dir / "asset_checksums.json"
    binding = ROOT / "sovereign_fast" / "tinyasr_capi.py"
    bridge = ROOT / "third_party" / "tinyasr" / "sovereign_tinyasr_bridge.c"
    if not binding.is_file() or not bridge.is_file():
        raise FileNotFoundError("TinyASR binding or C bridge source is missing")
    return {
        "native_library_sha256": _sha256_path(library_path),
        "python_binding_sha256": _sha256_path(binding),
        "c_bridge_sha256": _sha256_path(bridge),
        "asset_manifest_sha256": _sha256_path(manifest_path),
        "assets": manifest["assets"],
    }


def _set_cpu_threads(threads: int):
    import torch
    if not 1 <= threads <= 16:
        raise ValueError("CPU thread count must be between 1 and 16")
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def model_preflight(
    *,
    threads: int,
    source_commit: str,
    output_path: Path,
    tinyasr_library_path: Path,
    tinyasr_models_dir: Path,
) -> dict[str, Any]:
    """Download and smoke-test all pinned models on synthetic silence only."""
    import numpy as np
    import onnxruntime as ort
    import torch
    from experiments.run_fleurs_validation_four_language import (
        _load_indicconformer_int8,
        _transcribe_indicconformer_int8,
    )
    from sovereign_fast.transcribe import load_pravega, transcribe_one

    if "CPUExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime CPUExecutionProvider is unavailable")
    _set_cpu_threads(threads)
    synthetic_audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    smoke = {}
    for language in TARGET_LANGUAGES:
        started = time.perf_counter()
        model, _ = load_pravega(language, "beam", threads, offline=False)
        load_elapsed = time.perf_counter() - started
        route = {"backend": "pravega", "decoder": "beam", "language": language}
        _, inference_elapsed, _ = transcribe_one(
            model, route, synthetic_audio, 1.0,
        )
        smoke[language] = {
            "pravega_load_seconds": load_elapsed,
            "pravega_synthetic_smoke_seconds": inference_elapsed,
        }
        del model

    started = time.perf_counter()
    indic = _load_indicconformer_int8(offline=False)
    indic_load = time.perf_counter() - started
    onnx_session_providers = {
        name: list(model.get_providers())
        for name, model in indic.models.items()
        if hasattr(model, "get_providers")
    }
    if not onnx_session_providers:
        raise RuntimeError("No ONNX Runtime sessions were created for the CPU preflight")
    non_cpu_sessions = {
        name: providers
        for name, providers in onnx_session_providers.items()
        if providers != ["CPUExecutionProvider"]
    }
    if non_cpu_sessions:
        raise RuntimeError(
            "Non-CPU ONNX execution provider detected in sessions: "
            + json.dumps(non_cpu_sessions, sort_keys=True)
        )
    for language in TARGET_LANGUAGES:
        for decoding in ("ctc", "rnnt"):
            _, inference_elapsed = _transcribe_indicconformer_int8(
                indic, synthetic_audio, language, decoding,
            )
            smoke[language][decoding + "_synthetic_smoke_seconds"] = inference_elapsed
    del indic

    # TinyASR is smoke-tested with synthetic silence only. The two quantized
    # packs are distinct architecture groups and are loaded one at a time.
    from sovereign_fast.tinyasr_capi import TinyASRPack
    from experiments.run_tinyasr_fleurs_comparison import require_pack_paths

    group_1, group_2, vad = require_pack_paths(tinyasr_models_dir)
    tinyasr_smoke = {}
    synthetic_started = time.perf_counter()
    for pack_name, pack_path, requested_codes in (
        ("gu-bn-pa-si-or-as.tzf", group_1, ("as", "bn", "or")),
        ("hi-mr-ur.tzf", group_2, ("hi",)),
    ):
        started = time.perf_counter()
        with TinyASRPack(
            tinyasr_library_path, pack_path, vad, threads=threads
        ) as tinyasr:
            if int(tinyasr.lib.sovereign_tinyasr_version()) != TINYASR_API_VERSION:
                raise RuntimeError("TinyASR C API version mismatch in model preflight")
            available = {code.lower() for code in tinyasr.languages}
            missing = sorted(set(requested_codes) - available)
            if missing:
                raise RuntimeError(f"{pack_name} is missing language codes: {missing}")
            for code in requested_codes:
                result = tinyasr.transcribe(synthetic_audio, code, beam=4)
                if not isinstance(result, str):
                    raise RuntimeError("TinyASR synthetic smoke returned a non-string")
            tinyasr_smoke[pack_name] = {
                "requested_languages": list(requested_codes),
                "available_languages": list(tinyasr.languages),
                "load_and_smoke_seconds": time.perf_counter() - started,
            }
    tinyasr_fingerprints = tinyasr_runtime_fingerprints(
        tinyasr_library_path, tinyasr_models_dir
    )

    if torch.version.cuda is not None or torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled or CUDA-available PyTorch runtime was detected")

    summary = {
        "status": "passed",
        "mode": "synthetic_audio_model_cache_preflight_only",
        "source_commit": source_commit,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "dataset_split_rows_read": 0,
        "dataset_audio_downloaded": False,
        "dataset_transcripts_read": False,
        "models": MODEL_SET,
        "tinyasr_runtime_assets": tinyasr_fingerprints,
        "tinyasr_synthetic_smoke": tinyasr_smoke,
        "tinyasr_smoke_total_seconds": time.perf_counter() - synthetic_started,
        "indicconformer_load_seconds": indic_load,
        "per_language_model_smoke": smoke,
        "threads": threads,
        "torch_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "torch_cuda_built": torch.version.cuda is not None,
        "torch_cuda_available": torch.cuda.is_available(),
        "onnx_available_providers": ort.get_available_providers(),
        "onnx_session_providers": onnx_session_providers,
        "peak_rss_mb": resource_peak_rss_mb(),
        "evaluator_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def validate_model_preflight_manifest(
    summary: Mapping[str, Any],
    *,
    source_commit: str,
    current_script_hash: str,
    current_tinyasr_assets: Mapping[str, Any],
) -> dict[str, Any]:
    """Fail closed unless the cache smoke test froze the exact code and model pins."""
    if summary.get("status") != "passed":
        raise ValueError("model-preflight manifest does not have passed status")
    if summary.get("source_commit") != source_commit:
        raise ValueError("model-preflight manifest belongs to a different source commit")
    if summary.get("dataset_id") != DATASET_ID or summary.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("model-preflight manifest dataset pin does not match")
    if summary.get("models") != MODEL_SET:
        raise ValueError("model-preflight manifest model pins do not match")
    if summary.get("evaluator_script_sha256") != current_script_hash:
        raise ValueError("evaluator code changed after model preflight; repeat the preflight")
    if summary.get("tinyasr_runtime_assets") != dict(current_tinyasr_assets):
        raise ValueError("TinyASR runtime, bridge or weight assets changed after model preflight")
    return dict(summary)


def verify_model_preflight(
    path: Path,
    source_commit: str,
    tinyasr_library_path: Path,
    tinyasr_models_dir: Path,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError("successful model-preflight manifest is required before TEST access")
    summary = json.loads(path.read_text(encoding="utf-8"))
    current_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    current_assets = tinyasr_runtime_fingerprints(
        tinyasr_library_path, tinyasr_models_dir
    )
    return validate_model_preflight_manifest(
        summary,
        source_commit=source_commit,
        current_script_hash=current_hash,
        current_tinyasr_assets=current_assets,
    )


def _score_all_models(
    samples_by_track,
    *,
    threads: int,
    offline: bool,
    tinyasr_library_path: Path,
    tinyasr_models_dir: Path,
):
    import torch
    from experiments.run_fleurs_validation_four_language import (
        _load_indicconformer_int8,
        _transcribe_indicconformer_int8,
    )
    from sovereign_fast.transcribe import load_pravega, transcribe_one

    _set_cpu_threads(threads)
    scored_by_track: dict[str, dict[str, list[dict[str, Any]]]] = {
        track: {name: [] for name in MODEL_SET}
        for track in TRACK_NAMES
    }
    model_load_seconds: dict[str, Any] = {
        name: {} for name in MODEL_SET
    }

    for language in TARGET_LANGUAGES:
        started = time.perf_counter()
        pravega, _ = load_pravega(language, "beam", threads, offline=offline)
        model_load_seconds["pravega_beam"][language] = time.perf_counter() - started
        route = {"backend": "pravega", "decoder": "beam", "language": language}
        try:
            for track in TRACK_NAMES:
                for item in samples_by_track[track][language]:
                    audio = _load_spooled_audio(item)
                    try:
                        hypothesis, elapsed, _ = transcribe_one(
                            pravega, route, audio, item["audio_seconds"],
                        )
                    finally:
                        del audio
                    scored_by_track[track]["pravega_beam"].append({
                        **score_pair(item["reference"], hypothesis),
                        "crop_key": item["crop_key"],
                        "crop_sha256": item["crop_sha256"],
                        "recording_id": item["recording_id"],
                        "language": item["language"],
                        "condition": item["condition"],
                        "latency_seconds": elapsed,
                        "audio_seconds": item["audio_seconds"],
                    })
        finally:
            del pravega

    started = time.perf_counter()
    indic = _load_indicconformer_int8(offline=offline)
    indic_load_seconds = time.perf_counter() - started
    model_load_seconds["indicconformer_int8_ctc"]["all_languages"] = indic_load_seconds
    model_load_seconds["indicconformer_int8_rnnt"]["all_languages"] = indic_load_seconds
    try:
        for language in TARGET_LANGUAGES:
            for track in TRACK_NAMES:
                for item in samples_by_track[track][language]:
                    for model_name, decoding in (
                        ("indicconformer_int8_ctc", "ctc"),
                        ("indicconformer_int8_rnnt", "rnnt"),
                    ):
                        audio = _load_spooled_audio(item)
                        try:
                            hypothesis, elapsed = _transcribe_indicconformer_int8(
                                indic, audio, language, decoding,
                            )
                        finally:
                            del audio
                        scored_by_track[track][model_name].append({
                            **score_pair(item["reference"], hypothesis),
                            "crop_key": item["crop_key"],
                            "crop_sha256": item["crop_sha256"],
                            "recording_id": item["recording_id"],
                            "language": item["language"],
                            "condition": item["condition"],
                            "latency_seconds": elapsed,
                            "audio_seconds": item["audio_seconds"],
                        })
    finally:
        del indic

    # Score TinyASR on the same speaker-attributed turn crops. Load each pack
    # once and keep the Hindi Zipformer separate from the Zapformer pack.
    from sovereign_fast.tinyasr_capi import TinyASRPack
    from experiments.run_tinyasr_fleurs_comparison import require_pack_paths

    group_1, group_2, vad = require_pack_paths(tinyasr_models_dir)
    for pack_path, languages in (
        (group_1, ("assamese", "bengali", "odia")),
        (group_2, ("hindi",)),
    ):
        started = time.perf_counter()
        with TinyASRPack(
            tinyasr_library_path, pack_path, vad, threads=threads
        ) as tinyasr:
            model_load_seconds["tinyasr_int4"][pack_path.name] = (
                time.perf_counter() - started
            )
            available = {code.lower() for code in tinyasr.languages}
            for language in languages:
                code = contract_language_code(language)
                if code.lower() not in available:
                    raise RuntimeError(
                        f"TinyASR pack {pack_path.name} lacks {language} ({code})"
                    )
                for track in TRACK_NAMES:
                    for item in samples_by_track[track][language]:
                        audio = _load_spooled_audio(item)
                        started_inference = time.perf_counter()
                        try:
                            hypothesis = tinyasr.transcribe(audio, code, beam=4)
                            elapsed = time.perf_counter() - started_inference
                        finally:
                            del audio
                        scored_by_track[track]["tinyasr_int4"].append({
                            **score_pair(item["reference"], hypothesis),
                            "crop_key": item["crop_key"],
                            "crop_sha256": item["crop_sha256"],
                            "recording_id": item["recording_id"],
                            "language": item["language"],
                            "condition": item["condition"],
                            "latency_seconds": elapsed,
                            "audio_seconds": item["audio_seconds"],
                        })

    matched_by_track = {}
    for track in TRACK_NAMES:
        baseline_rows = scored_by_track[track][PRIMARY_BASELINE]
        if baseline_rows:
            matched_by_track[track] = verify_matched_crop_sets(scored_by_track[track])
        else:
            matched_by_track[track] = {
                "matched": False,
                "reason": "no turns were available for this track in the selected languages",
                "turns_per_model": {name: 0 for name in MODEL_SET},
            }
    return scored_by_track, model_load_seconds, matched_by_track


def _bootstrap_estimable(rows: list[dict[str, Any]]) -> tuple[bool, dict[str, int]]:
    groups = _grouped(rows)
    counts = {language: len(group_ids) for language, group_ids in groups.items()}
    return bool(counts) and all(count >= 2 for count in counts.values()), counts


def run_locked_evaluation(
    *,
    model_preflight_path: Path,
    output_dir: Path,
    source_commit: str,
    tinyasr_library_path: Path,
    tinyasr_models_dir: Path,
    threads: int = 4,
    bootstrap_replicates: int = BOOTSTRAP_REPLICATES,
) -> dict[str, Any]:
    if not source_commit:
        raise ValueError("source commit SHA is required")
    if not 1 <= threads <= 16:
        raise ValueError("CPU thread count must be between 1 and 16")
    if bootstrap_replicates < 1000:
        raise ValueError("at least 1000 recording-cluster bootstrap replicates are required")
    preflight_manifest = verify_model_preflight(
        model_preflight_path,
        source_commit,
        tinyasr_library_path,
        tinyasr_models_dir,
    )
    import torch
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("output directory must be empty")
    output_dir.mkdir(parents=True, exist_ok=True)

    spool_dir = output_dir / ".temporary_audio_spool"
    try:
        # Test data is opened only after model pins, the segment/crop policy and
        # evaluator source hash are frozen and the synthetic model preflight passed.
        samples_by_track, dataset_diagnostics = iter_locked_samples(spool_dir)
        scored_by_track, model_load_seconds, matched_by_track = _score_all_models(
            samples_by_track,
            threads=threads,
            offline=True,
            tinyasr_library_path=tinyasr_library_path,
            tinyasr_models_dir=tinyasr_models_dir,
        )
    
        metrics: dict[str, Any] = {}
        bootstrap: dict[str, Any] = {}
        bootstrap_cluster_counts: dict[str, Any] = {}
        for track in TRACK_NAMES:
            rows = scored_by_track[track][PRIMARY_BASELINE]
            if not rows:
                metrics[track] = {
                    "status": "not_available",
                    "reason": "no reference turns in this track",
                    "models": {},
                }
                bootstrap[track] = {
                    "status": "not_estimable",
                    "reason": "no turns were available",
                }
                continue
            metrics[track] = {
                "status": "completed",
                "models": {
                    name: aggregate_model(model_rows)
                    for name, model_rows in scored_by_track[track].items()
                },
            }
            estimable, group_counts = _bootstrap_estimable(rows)
            bootstrap_cluster_counts[track] = group_counts
            if estimable:
                bootstrap[track] = {
                    "status": "completed",
                    **paired_recording_bootstrap(
                        scored_by_track[track],
                        baseline=PRIMARY_BASELINE,
                        replicates=bootstrap_replicates,
                        seed=BOOTSTRAP_SEED,
                    ),
                }
            else:
                bootstrap[track] = {
                    "status": "not_estimable",
                    "reason": "at least one covered language has fewer than two recording clusters",
                    "recording_groups_by_language": group_counts,
                }
    
        total_test_clips = sum(item["test_clips_read"] for item in dataset_diagnostics.values())
        total_track_a_turns = sum(
            len(samples_by_track[TRACK_A][language]) for language in TARGET_LANGUAGES
        )
        total_track_b_turns = sum(
            len(samples_by_track[TRACK_B][language]) for language in TARGET_LANGUAGES
        )
        summary = {
            "status": "completed",
            "protocol": "SOVEREIGN Indic DiarBench locked-test CPU evaluation",
            "source_commit": source_commit,
            "dataset": {
                "id": DATASET_ID,
                "revision": DATASET_REVISION,
                "split": DATASET_SPLIT,
                "license": DATASET_LICENSE,
                "attribution": DATASET_ATTRIBUTION,
                "test_clips_read": total_test_clips,
                "test_clips_expected_from_footer": sum(EXPECTED_TEST_ROWS.values()),
                "languages": list(TARGET_LANGUAGES),
                "source_audio_exported": False,
                "transcripts_exported": False,
                "hypotheses_exported": False,
                "raw_or_pseudonymous_identifiers_exported": False,
            },
            "models": MODEL_SET,
            "tinyasr_runtime_assets": preflight_manifest["tinyasr_runtime_assets"],
            "track_definitions": {
                TRACK_A: {
                    "name": "Track A — non-overlapping ASR",
                    "role": "primary ASR-only oracle-turn evaluation",
                    "eligible_turns": total_track_a_turns,
                    "crop_policy": "exact segment bounds with fixed 150 ms context padding on each side, clipped to clip bounds",
                    "overlap_policy": "exclude a turn when it overlaps a different speaker's turn",
                },
                TRACK_B: {
                    "name": "Track B — overlapping speech stress test",
                    "role": "separate stress-test result; never pooled with Track A",
                    "eligible_turns": total_track_b_turns,
                    "crop_policy": "same fixed 150 ms context padding as Track A",
                    "overlap_policy": "include only turns overlapping a different speaker's turn",
                },
                "future_speaker_attributed_track": {
                    "status": "not_implemented",
                    "metrics": ["cpWER", "WDER", "DER"],
                    "reason": "current SOVEREIGN decoders do not emit speaker identities",
                },
            },
            "evaluation_contract": {
                "reference": "annotated_transcript[].transcript exactly as published; parenthetical text retained",
                "normalization": "NFC + casefold; retain Unicode letters/numbers/marks; punctuation becomes spaces; no transliteration; CER uses Unicode extended grapheme clusters (regex \\X)",
                "resampling": "decode audio, downmix to mono and resample to 16 kHz before turn cropping",
                "uncertainty": "paired bootstrap resampling complete recording_id clusters within language; all condition and turn rows from a sampled recording travel together",
                "primary_aggregate": "unweighted macro WER/CER over covered languages; micro metrics over all eligible turns",
                "condition_slices": "report only conditions present; each condition macro score lists its covered languages",
                "cpu_threads": threads,
                "onnx_provider": "CPUExecutionProvider",
                "publisher_test_used_for_training": False,
                "publisher_test_used_for_tuning": False,
                "publisher_test_used_for_model_selection": False,
                "test_split_opened_after_frozen_model_preflight": True,
            },
            "dataset_diagnostics": dataset_diagnostics,
            "matched_crop_sets": matched_by_track,
            "metrics_by_track": metrics,
            "paired_recording_cluster_bootstrap_by_track": bootstrap,
            "bootstrap_recording_groups_by_track": bootstrap_cluster_counts,
            "model_load_seconds": model_load_seconds,
            "runtime": {
                "torch_threads": torch.get_num_threads(),
                "peak_rss_mb": resource_peak_rss_mb(),
                "bootstrap_replicates": bootstrap_replicates,
                "bootstrap_seed": BOOTSTRAP_SEED,
            },
            "limitations": [
                "Track A and Track B are separate ASR-only oracle-turn-crop metrics; they are not DER, cpWER, WDER or diarized speaker-attributed ASR.",
                "Track A excludes cross-speaker overlaps. Track B is a stress test and must never be combined into the primary score.",
                "All candidates process identical crop hashes within each track.",
                "TinyASR uses explicit language selection and full-context file mode with beam 4; automatic language identification and streaming are not measured.",
                "TinyASR Hindi weights use the separate pinned Zipformer pack; Assamese/Bengali/Odia use the Zapformer pack.",
                "Results are one-time public-test evidence; do not use for training, tuning, prompt choice, threshold calibration, language routing or default route selection.",
                "Indic DiarBench is public; this is a SOVEREIGN-held-out evaluation, not a secret or globally uncontaminated benchmark.",
                "This first local comparison includes Pravega beam and a third-party public IndicConformer INT8 ONNX export; it is not the complete publisher-comparator matrix.",
                "Per-condition macro scores use only languages present in that condition and explicitly state coverage.",
            ],
        }
        # One aggregate artifact only. Never write prediction-level rows or text.
        temp_path = output_dir / "summary.json.tmp"
        final_path = output_dir / "summary.json"
        temp_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temp_path.replace(final_path)
        return summary
    finally:
        shutil.rmtree(spool_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model-preflight-only", action="store_true")
    mode.add_argument("--run-locked-test", action="store_true")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model-preflight-summary", type=Path)
    parser.add_argument("--source-commit", default=os.environ.get("GITHUB_SHA", ""))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=BOOTSTRAP_REPLICATES)
    parser.add_argument("--tinyasr-library", type=Path, required=True)
    parser.add_argument("--tinyasr-models-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.model_preflight_only:
        result = model_preflight(
            threads=args.threads,
            source_commit=args.source_commit,
            output_path=args.out_dir / "model-preflight.json",
            tinyasr_library_path=args.tinyasr_library,
            tinyasr_models_dir=args.tinyasr_models_dir,
        )
    else:
        if args.model_preflight_summary is None:
            raise SystemExit("--model-preflight-summary is required before TEST access")
        if args.bootstrap_replicates < 1000:
            raise SystemExit("--bootstrap-replicates must be at least 1000 for locked evaluation")
        result = run_locked_evaluation(
            model_preflight_path=args.model_preflight_summary,
            output_dir=args.out_dir,
            source_commit=args.source_commit,
            tinyasr_library_path=args.tinyasr_library,
            tinyasr_models_dir=args.tinyasr_models_dir,
            threads=args.threads,
            bootstrap_replicates=args.bootstrap_replicates,
        )
    # Console output contains only sanitized aggregate status and counts.
    if args.model_preflight_only:
        print(json.dumps({
            "status": result["status"],
            "mode": result["mode"],
            "models": sorted(result["models"]),
            "source_commit": result["source_commit"],
            "dataset_split_rows_read": 0,
            "peak_rss_mb": result["peak_rss_mb"],
        }, indent=2))
    else:
        print(json.dumps({
            "status": result["status"],
            "test_clips_read": result["dataset"]["test_clips_read"],
            "languages": result["dataset"]["languages"],
            "eligible_turns": {
                track: result["track_definitions"][track]["eligible_turns"]
                for track in TRACK_NAMES
            },
            "matched_tracks": {
                track: result["matched_crop_sets"][track]["matched"]
                for track in TRACK_NAMES
            },
            "model_names": sorted(MODEL_SET),
            "artifact": str(args.out_dir / "summary.json"),
        }, indent=2))


if __name__ == "__main__":
    main()
