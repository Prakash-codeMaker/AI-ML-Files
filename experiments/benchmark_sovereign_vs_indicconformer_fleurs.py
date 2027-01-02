#!/usr/bin/env python3
"""Matched four-language SOVEREIGN vs IndicConformer-600M FLEURS benchmark.

Uses the public FLEURS TEST split and AI4Bharat's public .nemo checkpoint.
The pinned FLEURS schema exposes utterance IDs and gender but no speaker IDs.
Sampling and uncertainty estimates are therefore utterance-level, never
speaker-disjoint. Only aggregate metrics and model hashes are written; audio,
references, hypotheses, sample IDs and local paths remain ephemeral.
This read-speech fallback is not the gated IndicVoices natural-speech study.
"""
from __future__ import annotations

# Corrected FLEURS protocol: utterance-level only

import argparse
import hashlib
import json
import math
import os
import random
import resource
import statistics
from collections import defaultdict
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from benchmark_indic_competitors import native_sovereign, score_rows

DATASET_ID = "google/fleurs"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LANGUAGES = {
    "as": ("assamese", "as_in"),
    "bn": ("bengali", "bn_in"),
    "hi": ("hindi", "hi_in"),
    "or": ("odia", "or_in"),
}
SAMPLE_RATE = 16_000
METADATA_COLUMNS = ("id", "gender")
EXPECTED_CHECKPOINT_SHA256 = "5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426"
EXPECTED_MODEL_CLASS = "EncDecHybridRNNTCTCBPEModel"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_gender(value: Any) -> int:
    labels = {"male": 0, "female": 1, "other": 2}
    if isinstance(value, str) and not value.strip().isdigit():
        if value.strip().lower() not in labels:
            raise ValueError(f"Unknown FLEURS gender label: {value!r}")
        return labels[value.strip().lower()]
    try:
        gender = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid FLEURS gender value: {value!r}") from exc
    if gender not in (0, 1, 2):
        raise ValueError(f"Unknown FLEURS gender class: {gender}")
    return gender


def allocate_gender_quotas(counts: dict[int, int], total: int) -> dict[int, int]:
    """Allocate an exact sample size proportionally across available gender strata."""
    positive = {int(key): int(value) for key, value in counts.items() if int(value) > 0}
    available = sum(positive.values())
    if total <= 0 or total > available:
        raise ValueError(f"Cannot select {total} clips from {available} eligible rows")
    exact = {key: total * value / available for key, value in positive.items()}
    quotas = {key: int(exact[key]) for key in exact}
    remaining = total - sum(quotas.values())
    ranked = sorted(
        positive,
        key=lambda key: (exact[key] - quotas[key], positive[key], -key),
        reverse=True,
    )
    for key in ranked[:remaining]:
        quotas[key] += 1
    if sum(quotas.values()) != total or any(quotas[key] > positive[key] for key in quotas):
        raise RuntimeError("Gender-stratified sample allocation failed")
    return {key: quotas.get(key, 0) for key in sorted(positive)}


def normalize_observed_gender_counts(
    observed_counts: dict[int, int],
    expected_quotas: dict[int, int],
) -> dict[int, int]:
    """Represent missing zero-quota strata explicitly and reject unexpected classes."""
    unexpected = set(observed_counts) - set(expected_quotas)
    if unexpected:
        raise ValueError(f"Unexpected FLEURS gender strata in audio pass: {sorted(unexpected)}")
    return {
        gender: int(observed_counts.get(gender, 0))
        for gender in expected_quotas
    }


def choose_fleurs_sample(
    metadata_rows: list[dict[str, Any]],
    *,
    language: str,
    clips_per_language: int,
) -> tuple[dict[int, tuple[int, str]], dict[int, int]]:
    """Select deterministic TEST rows using pinned stream ordinal + source ID + gender.

    The pinned FLEURS stream contains repeated values in its id field. The
    zero-based row ordinal within this exact dataset revision disambiguates
    records; the second audio pass verifies the selected ID and gender again.
    """
    by_gender: dict[int, list[tuple[int, str]]] = {}
    for row_index, row in enumerate(metadata_rows):
        raw_sample_id = row.get("id")
        if raw_sample_id is None:
            raise ValueError(f"{language}: FLEURS metadata has an empty sample ID")
        sample_id = str(raw_sample_id).strip()
        if not sample_id or sample_id.lower() in {"none", "null"}:
            raise ValueError(f"{language}: FLEURS metadata has an empty sample ID")
        gender = normalize_gender(row.get("gender"))
        by_gender.setdefault(gender, []).append((row_index, sample_id))

    counts = {gender: len(items) for gender, items in by_gender.items()}
    quotas = allocate_gender_quotas(counts, clips_per_language)
    selected: dict[int, tuple[int, str]] = {}
    for gender, items in by_gender.items():
        ranked = sorted(
            items,
            key=lambda item: hashlib.sha256(
                (
                    f"{DATASET_ID}|{DATASET_REVISION}|{language}|{gender}|"
                    f"{item[0]}|{item[1]}"
                ).encode("utf-8")
            ).digest(),
        )
        for row_index, sample_id in ranked[:quotas.get(gender, 0)]:
            selected[row_index] = (gender, sample_id)
    if len(selected) != clips_per_language:
        raise RuntimeError(f"{language}: selected sample size does not match requested total")
    return selected, quotas


def read_audio_object(audio: dict[str, Any]) -> np.ndarray:
    if not isinstance(audio, dict):
        raise ValueError("FLEURS audio feature is not a mapping")
    raw = audio.get("bytes")
    path = audio.get("path")
    if raw is not None:
        waveform, sample_rate = sf.read(BytesIO(raw), dtype="float32", always_2d=True)
    elif path and Path(str(path)).is_file():
        waveform, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    else:
        raise ValueError("FLEURS selected audio has no readable bytes or path")
    if waveform.size == 0 or sample_rate <= 0:
        raise ValueError("FLEURS selected audio is empty or has an invalid sample rate")
    mono = np.asarray(waveform.mean(axis=1), dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        divisor = int(np.gcd(int(sample_rate), SAMPLE_RATE))
        mono = resample_poly(
            mono,
            SAMPLE_RATE // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32)
    if mono.size < SAMPLE_RATE // 2 or not np.isfinite(mono).all():
        raise ValueError("FLEURS selected waveform is too short or non-finite")
    return np.ascontiguousarray(np.clip(mono, -1.0, 1.0), dtype=np.float32)


def load_fleurs_utterance_sample(
    *,
    output_dir: Path,
    clips_per_language: int = 40,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, int]]]:
    """FLEURS has no speaker IDs at this revision; sample TEST by utterance."""
    from datasets import Audio, load_dataset

    if clips_per_language < 20 or clips_per_language > 100:
        raise ValueError("clips_per_language must be between 20 and 100")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing non-empty audio directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    samples: dict[str, list[dict[str, Any]]] = {}
    gender_counts: dict[str, dict[str, int]] = {}
    for language, (language_name, config) in LANGUAGES.items():
        metadata = load_dataset(
            DATASET_ID,
            name=config,
            split="test",
            revision=DATASET_REVISION,
            streaming=True,
        ).select_columns(["id", "gender"])
        metadata_rows = list(metadata)
        selected, quotas = choose_fleurs_sample(
            metadata_rows,
            language=language,
            clips_per_language=clips_per_language,
        )
        del metadata_rows

        dataset = load_dataset(
            DATASET_ID,
            name=config,
            split="test",
            revision=DATASET_REVISION,
            streaming=True,
        ).cast_column("audio", Audio(decode=False))
        lang_dir = output_dir / language
        lang_dir.mkdir()
        rows: list[dict[str, Any]] = []
        seen_hashes: set[str] = set()
        observed_gender_counts: dict[int, int] = {}
        for row_index, row in enumerate(dataset):
            selection = selected.get(row_index)
            if selection is None:
                continue
            gender, expected_sample_id = selection
            raw_sample_id = row.get("id")
            if raw_sample_id is None:
                raise ValueError(f"{config}: selected audio row has an empty sample ID")
            observed_sample_id = str(raw_sample_id).strip()
            if observed_sample_id != expected_sample_id:
                raise RuntimeError(
                    f"{config}: stream order or sample ID changed between metadata and audio passes"
                )
            if normalize_gender(row.get("gender")) != gender:
                raise RuntimeError(
                    f"{config}: gender label changed between metadata and audio passes"
                )
            waveform = read_audio_object(row.get("audio"))
            audio_hash = hashlib.sha256(waveform.tobytes()).hexdigest()
            if audio_hash in seen_hashes:
                raise RuntimeError(f"{config}: duplicate waveform in selected TEST clips")
            seen_hashes.add(audio_hash)
            audio_path = lang_dir / f"{audio_hash[:16]}-{row_index:08d}.wav"
            sf.write(audio_path, waveform, SAMPLE_RATE, subtype="PCM_16")
            reference = str(row.get("transcription") or "").strip()
            if not reference:
                raise ValueError(f"{config}: selected clip has an empty reference")
            rows.append({
                "audio_path": audio_path,
                "text": reference,
                "duration": len(waveform) / SAMPLE_RATE,
                "audio_sha256": audio_hash,
                "gender": gender,
            })
            observed_gender_counts[gender] = observed_gender_counts.get(gender, 0) + 1
            if len(rows) == clips_per_language:
                break
        if len(rows) != clips_per_language:
            raise RuntimeError(
                f"{config}: materialized {len(rows)} clips; expected {clips_per_language}"
            )
        normalized_observed_gender_counts = normalize_observed_gender_counts(
            observed_gender_counts,
            quotas,
        )
        if normalized_observed_gender_counts != quotas:
            raise RuntimeError(
                f"{config}: gender strata changed between metadata and audio passes "
                f"(observed={normalized_observed_gender_counts}, expected={quotas})"
            )
        samples[language] = rows
        gender_names = {0: "male", 1: "female", 2: "other"}
        gender_counts[language] = {
            gender_names[gender]: count
            for gender, count in sorted(observed_gender_counts.items())
        }
        print(
            f"Selected {len(rows)} held-out {language_name} utterances; "
            f"gender strata={gender_counts[language]}. Speaker IDs unavailable.",
            flush=True,
        )
    return samples, gender_counts


def attach_gender_labels(
    scored_rows: list[dict[str, Any]],
    samples: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    by_audio = {
        row["audio_sha256"]: int(row["gender"])
        for language in samples
        for row in samples[language]
    }
    for row in scored_rows:
        try:
            row["gender_stratum"] = by_audio[row["audio_sha256"]]
        except KeyError as exc:
            raise ValueError("Scored clip has no matching FLEURS metadata") from exc
    return scored_rows


def paired_utterance_bootstrap(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    *,
    candidate_name: str,
    replicates: int = 2000,
    seed: int = 20270102,
) -> dict[str, Any]:
    """Paired utterance bootstrap, stratified by language and FLEURS gender."""
    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates are required")
    base_map = {row["audio_sha256"]: row for row in baseline}
    cand_map = {row["audio_sha256"]: row for row in candidate}
    if base_map.keys() != cand_map.keys():
        raise ValueError("Providers were not scored on identical FLEURS waveforms")
    grouped: dict[str, dict[str, dict[int, list[dict[str, Any]]]]] = {}
    for model_name, rows in (("baseline", baseline), ("candidate", candidate)):
        by_language = {language: {} for language in LANGUAGES}
        for row in rows:
            language = str(row["language"])
            gender = int(row["gender_stratum"])
            if language not in by_language or gender not in (0, 1, 2):
                raise ValueError("Bootstrap row has an unknown language or gender")
            by_language[language].setdefault(gender, []).append(row)
        grouped[model_name] = by_language

    rng = random.Random(seed)
    wer_delta: list[float] = []
    cer_delta: list[float] = []
    for _ in range(replicates):
        language_wer: list[float] = []
        language_cer: list[float] = []
        for language in LANGUAGES:
            strata = sorted(grouped["baseline"][language])
            if not strata:
                raise ValueError(f"{language}: no utterances to bootstrap")
            chosen_by_gender: dict[int, list[dict[str, Any]]] = {}
            for gender in strata:
                base_stratum = grouped["baseline"][language][gender]
                cand_stratum = grouped["candidate"][language].get(gender, [])
                if not base_stratum or len(base_stratum) != len(cand_stratum):
                    raise ValueError(f"{language}: paired gender strata do not match")
                chosen_by_gender[gender] = [
                    rng.choice(base_stratum) for _ in base_stratum
                ]

            rates: dict[str, tuple[float, float]] = {}
            for model_name in ("baseline", "candidate"):
                we = wu = ce = cu = 0
                for gender in strata:
                    for base_row in chosen_by_gender[gender]:
                        row = (
                            base_row if model_name == "baseline"
                            else cand_map[base_row["audio_sha256"]]
                        )
                        we += int(row["word_errors"])
                        wu += int(row["reference_words"])
                        ce += int(row["char_errors"])
                        cu += int(row["reference_characters"])
                if not wu or not cu:
                    raise ValueError("Bootstrap sample contains zero reference units")
                rates[model_name] = (we / wu, ce / cu)
            language_wer.append(100.0 * (rates["baseline"][0] - rates["candidate"][0]))
            language_cer.append(100.0 * (rates["baseline"][1] - rates["candidate"][1]))
        wer_delta.append(statistics.mean(language_wer))
        cer_delta.append(statistics.mean(language_cer))

    def interval(values: list[float]) -> dict[str, float]:
        values = sorted(values)
        return {
            "lower_95": values[int(0.025 * (len(values) - 1))],
            "upper_95": values[int(0.975 * (len(values) - 1))],
            "mean": statistics.mean(values),
        }

    return {
        "metric": f"baseline minus {candidate_name}; positive favours {candidate_name}",
        "bootstrap_unit": (
            "utterance stratified by language and publisher gender label, paired by "
            "waveform SHA-256; no speaker IDs are available in the pinned FLEURS schema"
        ),
        "replicates": replicates,
        "seed": seed,
        "macro_wer_improvement_pp": interval(wer_delta),
        "macro_cer_improvement_pp": interval(cer_delta),
    }


def extract_nemo_transcript(predictions: Any) -> str:
    """Normalize NeMo hybrid-CTC transcribe return (best, nbest) to text."""
    if isinstance(predictions, tuple):
        predictions = predictions[0] if predictions else []
    if isinstance(predictions, list):
        hypothesis = predictions[0] if predictions else ""
    else:
        hypothesis = predictions
    if isinstance(hypothesis, dict):
        text = (
            hypothesis.get("text")
            or hypothesis.get("transcription")
            or hypothesis.get("prediction")
            or ""
        )
    else:
        text = getattr(hypothesis, "text", None)
        if text is None:
            text = str(hypothesis or "")
    return str(text).strip()


def run_indicconformer_nemo(
    samples: dict[str, list[dict[str, Any]]],
    checkpoint: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Restore the official public NeMo checkpoint and run CTC per clip."""
    observed = sha256_file(checkpoint)
    if observed != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(
            f"IndicConformer checkpoint SHA-256 mismatch: {observed}"
        )

    import torch
    import nemo
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

    if EncDecHybridRNNTCTCBPEModel.__name__ != EXPECTED_MODEL_CLASS:
        raise RuntimeError("Unexpected NeMo hybrid model class")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)

    started = time.perf_counter()
    model = EncDecHybridRNNTCTCBPEModel.restore_from(
        restore_path=str(checkpoint),
        map_location=torch.device("cpu"),
    )
    load_seconds = time.perf_counter() - started
    languages = sorted(str(x) for x in model.tokenizer.tokenizers_dict.keys())
    required = set(LANGUAGES)
    if not required.issubset(set(languages)):
        raise RuntimeError(f"IndicConformer checkpoint misses languages: {sorted(required - set(languages))}")
    model.eval()
    model.cur_decoder = "ctc"

    rows: list[dict[str, Any]] = []
    for language, items in samples.items():
        for item in items:
            started = time.perf_counter()
            with torch.no_grad():
                predictions = model.transcribe(
                    [str(item["audio_path"])],
                    batch_size=1,
                    logprobs=False,
                    language_id=language,
                )
            latency = time.perf_counter() - started
            hypothesis = extract_nemo_transcript(predictions)
            rows.append({
                "language": language,
                "reference": item["text"],
                "hypothesis": hypothesis,
                "duration": item["duration"],
                "latency_seconds": latency,
                "audio_sha256": item["audio_sha256"],
            })

    del model
    import gc
    gc.collect()
    peak_rss_mb = (
        float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    )
    return rows, {
        "model_id": "AI4Bharat IndicConformer-600M official NeMo checkpoint",
        "checkpoint_sha256": observed,
        "checkpoint_bytes": checkpoint.stat().st_size,
        "decoder": "CTC",
        "device": "CPU, 2 Torch threads",
        "model_load_seconds": load_seconds,
        "peak_process_rss_mb": peak_rss_mb,
        "nemo_version": str(getattr(nemo, "__version__", "unknown")),
        "tokenizer_languages": languages,
        "source": "https://objectstore.e2enetworks.net/indicconformer/models/indicconformer_stt_multi_hybrid_rnnt_600m.nemo",
    }


def run(
    *,
    native_root: Path,
    checkpoint: Path,
    output_path: Path,
    clips_per_language: int = 40,
    bootstrap_replicates: int = 2000,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite benchmark report: {output_path}")
    audio_root = output_path.parent / "fleurs-private-audio"
    samples, gender_counts = load_fleurs_utterance_sample(
        output_dir=audio_root,
        clips_per_language=clips_per_language,
    )
    total_clips = sum(len(items) for items in samples.values())
    total_audio_seconds = sum(
        row["duration"] for items in samples.values() for row in items
    )

    baseline_rows, baseline_meta = native_sovereign(samples, native_root)
    if len(baseline_rows) != total_clips:
        raise RuntimeError("SOVEREIGN did not return one transcript per selected utterance")
    baseline_metrics, baseline_scored = score_rows(baseline_rows)
    baseline_scored = attach_gender_labels(baseline_scored, samples)

    teacher_rows, teacher_meta = run_indicconformer_nemo(samples, checkpoint)
    if len(teacher_rows) != total_clips:
        raise RuntimeError("IndicConformer did not return one transcript per selected utterance")
    teacher_metrics, teacher_scored = score_rows(teacher_rows)
    teacher_scored = attach_gender_labels(teacher_scored, samples)

    paired = paired_utterance_bootstrap(
        baseline_scored,
        teacher_scored,
        candidate_name="IndicConformer-600M (NeMo CTC)",
        replicates=bootstrap_replicates,
        seed=20270102,
    )
    result = {
        "status": "completed",
        "protocol": (
            "matched public FLEURS TEST read speech; four languages; "
            "gender-stratified utterance sample; not speaker-disjoint"
        ),
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "source_split": "test",
            "license": "CC-BY-4.0",
            "languages": list(LANGUAGES),
            "clips": total_clips,
            "clips_per_language": clips_per_language,
            "gender_counts": gender_counts,
            "audio_minutes": round(total_audio_seconds / 60.0, 3),
            "speaker_id_column_available": False,
        },
        "metrics": {
            "sovereign_upstream_int4": baseline_metrics,
            "indicconformer_600m_nemo_ctc": teacher_metrics,
        },
        "models": {
            "sovereign": baseline_meta,
            "indicconformer_600m": teacher_meta,
        },
        "paired_utterance_bootstrap": paired,
        "limitations": [
            "The pinned FLEURS schema does not expose speaker IDs; speaker independence cannot be established.",
            "Confidence intervals are paired utterance-level bootstrap intervals stratified by language and publisher gender label, not speaker-cluster intervals.",
            "FLEURS is read speech and does not replace natural conversational or noisy field evaluation.",
            "The sample is selected from the public publisher TEST split; it is not blind against public benchmark exposure.",
            "SOVEREIGN and IndicConformer both receive the known language label; language identification is not evaluated.",
            "No SraVaani model is included in this no-token fallback comparison.",
            "No audio, reference transcript, hypothesis, local path or source sample ID is exported.",
            "No training, student promotion or production routing change is performed.",
        ],
        "publisher_test_accessed": True,
        "audio_exported": False,
        "transcripts_exported": False,
        "sample_ids_exported": False,
        "per_utterance_hypotheses_saved": False,
        "promotion_eligible": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return {
        "status": result["status"],
        "clips": total_clips,
        "macro_wer_pct": {
            key: round(value["macro_wer"] * 100, 3)
            for key, value in result["metrics"].items()
        },
        "clips_per_language": clips_per_language,
        "paired_comparison": "baseline minus candidate; positive favours IndicConformer",
        "bootstrap_unit": "utterance, stratified by language and gender",
        "report": str(output_path),
        "promotion_eligible": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips-per-language", type=int, default=40)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    summary = run(
        native_root=args.native_root,
        checkpoint=args.checkpoint,
        output_path=args.output,
        clips_per_language=args.clips_per_language,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
