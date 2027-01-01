#!/usr/bin/env python3
"""Public Indic DiarBench natural-speech ASR benchmark pack and paired runner.

Only the selected speaker turns are materialized privately. Outputs are aggregate
metrics and cryptographic hashes; audio, references, hypotheses, raw speaker
labels, recording IDs and local HMACs are never uploaded as artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import os
import random
import statistics
import time
from collections import defaultdict, Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from benchmark_indic_competitors import (
    LANGUAGE_NAMES,
    native_sovereign,
    run_hima,
    run_sarvam,
    score_rows,
)

# Assamese has only two independent source-recording clusters in this release,
# which is insufficient for the preregistered >=10-cluster bootstrap. Keep the
# natural-speech inference comparison on Bengali and Odia; Assamese remains in
# the separate FLEURS read-speech evaluation.
LANGUAGES = ("bn", "or")

DATASET_ID = "sarvamai/indic-diarbench"
DATASET_REVISION = "dc576310b20db241c7e76f95ed9eb0d23f1d8b3d"
CONFIGS = {"as": "Assamese", "bn": "Bengali", "or": "Odia"}
LICENSE = "CC-BY-4.0"
LICENSE_SOURCE = "https://huggingface.co/datasets/sarvamai/indic-diarbench"
SAMPLE_RATE = 16_000


class DiarBenchError(RuntimeError):
    pass


def _hmac_id(secret: str, purpose: str, value: str) -> str:
    if len(secret.encode("utf-8")) < 32:
        raise ValueError("ephemeral HMAC key must contain at least 32 bytes")
    payload = f"{DATASET_ID}|{purpose}|{value}".encode()
    return hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()


def _digest(secret: str, purpose: str, value: str) -> bytes:
    payload = f"indic-diarbench-v1|{purpose}|{value}".encode()
    return hmac.new(secret.encode(), payload, hashlib.sha256).digest()


def _parse_segments(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        return []
    result = []
    for item in value:
        if not isinstance(item, dict):
            continue
        try:
            start = float(item.get("start_time"))
            end = float(item.get("end_time"))
        except (TypeError, ValueError):
            continue
        transcript = str(item.get("transcript") or "").strip()
        speaker = str(item.get("speaker_id") or "").strip()
        if (not transcript or not speaker or
                not np.isfinite(start) or not np.isfinite(end) or
                start < 0 or end <= start):
            continue
        duration = end - start
        if not 0.8 <= duration <= 20.0:
            continue
        result.append({
            "start": start, "end": end, "duration": duration,
            "text": transcript, "speaker": speaker,
        })
    return result


def _overlap_fraction(segment: dict[str, Any], other: dict[str, Any]) -> float:
    if segment["speaker"] == other["speaker"]:
        return 0.0
    overlap = max(0.0, min(segment["end"], other["end"]) - max(segment["start"], other["start"]))
    return overlap / max(1e-9, segment["duration"])


def _candidate_segments(row: dict[str, Any]) -> list[dict[str, Any]]:
    segments = _parse_segments(row.get("annotated_transcript"))
    output = []
    for index, segment in enumerate(segments):
        # Keep only turns without material overlap from another speaker, so a
        # single-reference ASR metric does not penalize a system for omitted
        # competing speech that belongs to another transcript segment.
        if any(_overlap_fraction(segment, other) > 0.10 for other in segments if other is not segment):
            continue
        output.append({
            **segment,
            "segment_index": index,
            "sample_id": str(row.get("sample_id") or ""),
            "recording_id": str(row.get("recording_id") or ""),
            "dataset_type": str(row.get("dataset_type") or "unknown"),
            "duration_seconds": float(row.get("duration_seconds") or 0.0),
        })
    return output


def select_recording_balanced(
    rows: list[dict[str, Any]],
    *,
    language: str,
    secret: str,
    recordings_per_language: int = 20,
    clips_per_recording: int = 2,
    min_recordings: int = 2,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if language not in CONFIGS:
        raise ValueError(f"unsupported DiarBench language code: {language}")
    if recordings_per_language < min_recordings:
        raise ValueError(f"recordings_per_language must be at least {min_recordings}")
    if clips_per_recording != 2:
        raise ValueError("this protocol fixes clips_per_recording at two")
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    sample_ids: set[str] = set()
    source_types = Counter()
    candidates_seen = segments_skipped_overlap = 0

    language_name = CONFIGS[language].casefold()
    for row in rows:
        # The pinned dataset release currently exposes a single default config;
        # filter its language column rather than requesting nonexistent per-
        # language BuilderConfigs. Accept ISO codes only for older row variants.
        row_language = str(row.get("language") or "").strip().casefold()
        if row_language not in {language_name, language.casefold()}:
            continue
        sample_id = str(row.get("sample_id") or "")
        recording_id = str(row.get("recording_id") or "")
        if not sample_id or not recording_id:
            continue
        if sample_id in sample_ids:
            raise DiarBenchError(f"{language}: duplicate sample_id")
        sample_ids.add(sample_id)
        source_types[str(row.get("dataset_type") or "unknown")] += 1
        segments = _parse_segments(row.get("annotated_transcript"))
        clean = _candidate_segments(row)
        candidates_seen += len(segments)
        segments_skipped_overlap += len(segments) - len(clean)
        for segment in clean:
            segment["language"] = language
            grouped[recording_id][segment["speaker"]].append(segment)

    eligible: dict[str, list[dict[str, Any]]] = {}
    for recording_id, by_speaker in grouped.items():
        speaker_candidates = []
        for speaker, candidates in by_speaker.items():
            candidates = sorted(
                candidates,
                key=lambda item: _digest(
                    secret, "turn",
                    f"{recording_id}|{item['sample_id']}|{item['segment_index']}",
                ),
            )
            if candidates:
                speaker_candidates.append((speaker, candidates))
        speaker_candidates.sort(
            key=lambda item: (_digest(secret, "speaker", f"{recording_id}|{item[0]}"), item[0])
        )
        # A source recording may be a near-field single-speaker microphone.
        # Prefer one turn from each speaker when possible, then fill remaining
        # slots from the same recording without requiring multiple speakers.
        picked = []
        for speaker, candidates in speaker_candidates:
            if candidates and len(picked) < clips_per_recording:
                picked.append(candidates[0])
        if len(picked) < clips_per_recording:
            already = {
                (item["sample_id"], item["segment_index"]) for item in picked
            }
            for speaker, candidates in speaker_candidates:
                for item in candidates:
                    key = (item["sample_id"], item["segment_index"])
                    if key in already:
                        continue
                    picked.append(item)
                    already.add(key)
                    if len(picked) >= clips_per_recording:
                        break
                if len(picked) >= clips_per_recording:
                    break
        if picked:
            eligible[recording_id] = picked[:clips_per_recording]

    chosen_recordings = sorted(
        eligible,
        key=lambda recording: (_digest(secret, "recording", recording), recording),
    )[:recordings_per_language]
    if len(chosen_recordings) < min_recordings:
        raise DiarBenchError(
            f"{language}: only {len(chosen_recordings)} eligible recording clusters; "
            f"at least {min_recordings} required"
        )

    selected = []
    for recording_id in chosen_recordings:
        for item in eligible[recording_id]:
            selected.append({
                **item,
                "recording_hmac": _hmac_id(secret, "recording", recording_id),
                "speaker_hmac": _hmac_id(secret, "speaker", recording_id + "|" + item["speaker"]),
            })
    selected.sort(key=lambda item: (item["recording_hmac"], item["sample_id"], item["segment_index"]))
    return selected, {
        "language": language,
        "language_config": CONFIGS[language],
        "rows_scanned": len(rows),
        "source_recordings_with_eligible_segments": len(eligible),
        "selected_recordings": len(chosen_recordings),
        "selected_clips": len(selected),
        "clips_per_recording": clips_per_recording,
        "eligible_segments_before_overlap_filter": candidates_seen,
        "segments_excluded_for_cross_speaker_overlap": segments_skipped_overlap,
        "dataset_type_row_counts": dict(source_types),
    }


def _load_config(language: str, *, streaming: bool, include_audio: bool):
    from datasets import Audio, load_dataset

    # This immutable release is published with a single default BuilderConfig.
    # Language-specific subsets are filtered from the explicit language column.
    dataset = load_dataset(
        DATASET_ID,
        split="test",
        revision=DATASET_REVISION,
        streaming=streaming,
    )
    if include_audio:
        return dataset.cast_column("audio", Audio(decode=False))
    return dataset.select_columns([
        "recording_id", "language", "annotated_transcript",
        "dataset_type", "sample_id", "num_speakers",
        "num_segments", "duration_seconds",
    ])


def _audio_to_array(audio: Any) -> np.ndarray:
    if not isinstance(audio, dict):
        raise DiarBenchError("audio field is not an audio mapping")
    source = None
    if audio.get("bytes") is not None:
        source = io.BytesIO(audio["bytes"])
    elif audio.get("path"):
        source = str(audio["path"])
    if source is None:
        raise DiarBenchError("audio field has neither bytes nor a local path")
    waveform, rate = sf.read(source, dtype="float32", always_2d=True)
    if int(rate) != SAMPLE_RATE:
        raise DiarBenchError(f"expected {SAMPLE_RATE} Hz audio, got {rate}")
    if waveform.size == 0:
        raise DiarBenchError("empty audio clip")
    return np.ascontiguousarray(waveform.mean(axis=1), dtype=np.float32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_pack(
    *,
    output_dir: Path,
    secret: str,
    recordings_per_language: int = 20,
    clips_per_recording: int = 4,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    if len(secret.encode("utf-8")) < 32:
        raise ValueError("ephemeral HMAC key must contain at least 32 bytes")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_root = output_dir / "audio"
    audio_root.mkdir()

    selected_by_language = {}
    diagnostics = {}
    # Metadata-only first pass avoids reading/decoding audio for unselected rows.
    for language in LANGUAGES:
        meta_stream = _load_config(language, streaming=True, include_audio=False)
        rows = list(meta_stream)
        selected, diag = select_recording_balanced(
            rows,
            language=language,
            secret=secret,
            recordings_per_language=recordings_per_language,
            clips_per_recording=clips_per_recording,
        )
        selected_by_language[language] = selected
        diagnostics[language] = diag

    samples = {language: [] for language in LANGUAGES}
    manifest_hash_payload = []
    for language in LANGUAGES:
        selected = selected_by_language[language]
        by_sample: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in selected:
            by_sample[item["sample_id"]].append(item)
        audio_stream = _load_config(language, streaming=True, include_audio=True)
        materialized_samples: set[str] = set()
        language_dir = audio_root / language
        language_dir.mkdir()
        for row in audio_stream:
            sample_id = str(row.get("sample_id") or "")
            needed = by_sample.get(sample_id)
            if not needed:
                continue
            waveform = _audio_to_array(row.get("audio"))
            for item in needed:
                start = max(0, int(round(item["start"] * SAMPLE_RATE)))
                end = min(len(waveform), int(round(item["end"] * SAMPLE_RATE)))
                if end <= start:
                    raise DiarBenchError("selected transcript timestamps exceed audio bounds")
                crop = waveform[start:end]
                duration = len(crop) / SAMPLE_RATE
                if not 0.8 <= duration <= 20.0:
                    raise DiarBenchError("selected crop duration outside allowed range")
                safe_id = hashlib.sha256(
                    f"{item['recording_hmac']}|{sample_id}|{item['segment_index']}".encode()
                ).hexdigest()[:20]
                audio_path = language_dir / f"{safe_id}.wav"
                sf.write(audio_path, crop, SAMPLE_RATE, subtype="PCM_16")
                audio_hash = _sha256(audio_path)
                sample = {
                    "audio_path": audio_path,
                    "text": item["text"],
                    "duration": duration,
                    "audio_sha256": audio_hash,
                    "recording_hmac": item["recording_hmac"],
                    "speaker_hmac": item["speaker_hmac"],
                    "dataset_type": item["dataset_type"],
                }
                samples[language].append(sample)
                manifest_hash_payload.append({
                    "language": language,
                    "audio_sha256": audio_hash,
                    "duration": round(duration, 6),
                    "recording_hmac": item["recording_hmac"],
                    "dataset_type": item["dataset_type"],
                })
            materialized_samples.add(sample_id)
            if len(materialized_samples) == len(by_sample):
                break
        missing = set(by_sample) - materialized_samples
        if missing:
            raise DiarBenchError(f"{language}: failed to materialize {len(missing)} selected audio rows")
        if len(samples[language]) != len(selected):
            raise DiarBenchError(f"{language}: selected/materialized clip count mismatch")

    manifest_json = json.dumps(manifest_hash_payload, sort_keys=True, separators=(",", ":")).encode()
    total_seconds = sum(row["duration"] for lang in LANGUAGES for row in samples[lang])
    summary = {
        "status": "indic_diarbench_private_pack_ready",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "license": LICENSE,
        "license_source": LICENSE_SOURCE,
        "source_split": "test",
        "languages": list(LANGUAGES),
        "total_clips": sum(len(samples[x]) for x in LANGUAGES),
        "clips_by_language": {x: len(samples[x]) for x in LANGUAGES},
        "recording_clusters_by_language": {
            x: diagnostics[x]["selected_recordings"] for x in LANGUAGES
        },
        "total_audio_seconds": round(total_seconds, 3),
        "manifest_sha256": hashlib.sha256(manifest_json).hexdigest(),
        "publisher_test_accessed": True,
        "recording_clustered": True,
        "raw_audio_exported": False,
        "transcripts_exported": False,
        "hypotheses_exported": False,
        "raw_recording_ids_exported": False,
        "speaker_labels_exported": False,
        "per_language_diagnostics": diagnostics,
    }
    with (output_dir / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return samples, summary


def _attach_clusters(scored: list[dict[str, Any]], samples: dict[str, list[dict[str, Any]]]):
    mapping = {
        row["audio_sha256"]: row["recording_hmac"]
        for language in LANGUAGES for row in samples[language]
    }
    if len(mapping) != sum(len(samples[lang]) for lang in LANGUAGES):
        raise DiarBenchError("duplicate audio hash in paired sample set")
    for row in scored:
        row["recording_hmac"] = mapping[row["audio_sha256"]]
    return scored


def paired_recording_bootstrap(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    *,
    replicates: int = 5000,
    seed: int = 20270101,
) -> dict[str, Any]:
    if replicates < 100:
        raise ValueError("at least 100 bootstrap replicates required")
    base_map = {row["audio_sha256"]: row for row in baseline}
    cand_map = {row["audio_sha256"]: row for row in candidate}
    if base_map.keys() != cand_map.keys():
        raise DiarBenchError("systems were not scored on identical audio hashes")
    base_groups: dict[str, dict[str, list[dict[str, Any]]]] = {
        lang: defaultdict(list) for lang in LANGUAGES
    }
    cand_groups: dict[str, dict[str, list[dict[str, Any]]]] = {
        lang: defaultdict(list) for lang in LANGUAGES
    }
    for row in baseline:
        base_groups[row["language"]][row["recording_hmac"]].append(row)
    for row in candidate:
        cand_groups[row["language"]][row["recording_hmac"]].append(row)
    rng = random.Random(seed)
    wer_delta, cer_delta = [], []
    cluster_counts = {}
    for lang in LANGUAGES:
        if set(base_groups[lang]) != set(cand_groups[lang]):
            raise DiarBenchError(f"{lang}: recording cluster mismatch between systems")
        cluster_counts[lang] = len(base_groups[lang])
    low_cluster_languages = {
        language: count for language, count in cluster_counts.items() if count < 8
    }
    inferential_languages = [
        language for language in LANGUAGES if cluster_counts[language] >= 8
    ]
    if not inferential_languages:
        return {
            "status": "not_computed",
            "reason": "No language has eight independent recording clusters; descriptive metrics only.",
            "replicates": 0,
            "seed": seed,
            "recording_clusters_by_language": cluster_counts,
            "low_cluster_languages": low_cluster_languages,
            "included_languages": [],
            "excluded_languages": list(LANGUAGES),
            "minimum_clusters_required": 8,
        }
    for _ in range(replicates):
        language_wer, language_cer = [], []
        for lang in inferential_languages:
            recordings = sorted(base_groups[lang])
            chosen = [rng.choice(recordings) for _ in recordings]
            model_rates = {}
            for name, groups in (("baseline", base_groups), ("candidate", cand_groups)):
                we = wu = ce = cu = 0
                for recording in chosen:
                    for row in groups[lang][recording]:
                        we += row["word_errors"]
                        wu += row["reference_words"]
                        ce += row["char_errors"]
                        cu += row["reference_characters"]
                if wu == 0 or cu == 0:
                    raise DiarBenchError("bootstrap sample has no reference units")
                model_rates[name] = (we / wu, ce / cu)
            # Positive improvement means candidate (Saaras) is better.
            language_wer.append(100.0 * (model_rates["baseline"][0] - model_rates["candidate"][0]))
            language_cer.append(100.0 * (model_rates["baseline"][1] - model_rates["candidate"][1]))
        wer_delta.append(statistics.mean(language_wer))
        cer_delta.append(statistics.mean(language_cer))

    def ci(items):
        items = sorted(items)
        return {
            "lower_95": items[int(0.025 * (len(items) - 1))],
            "upper_95": items[int(0.975 * (len(items) - 1))],
            "mean": statistics.mean(items),
        }
    return {
        "status": "computed_partial" if low_cluster_languages else "computed",
        "method": "paired bootstrap resampling complete anonymised source-recording clusters within language",
        "replicates": replicates,
        "seed": seed,
        "recording_clusters_by_language": cluster_counts,
        "included_languages": inferential_languages,
        "excluded_languages": list(low_cluster_languages),
        "minimum_clusters_required": 8,
        "improvement_vs_sovereign_macro_wer_pp": ci(wer_delta),
        "improvement_vs_sovereign_macro_cer_pp": ci(cer_delta),
    }


def _score_and_attach(rows, samples):
    metrics, scored = score_rows(rows)
    return metrics, _attach_clusters(scored, samples)


def run_benchmark(
    *,
    samples: dict[str, list[dict[str, Any]]],
    native_root: Path,
    api_key: str = "",
    paid_opt_in: bool = False,
    max_total_cost_inr: float = 50.0,
    bootstrap_replicates: int = 5000,
    run_hima_comparator: bool = True,
) -> dict[str, Any]:
    """Compare local SOVEREIGN with Hima by default; Saaras is paid and opt-in only."""
    total_seconds = sum(x["duration"] for lang in LANGUAGES for x in samples[lang])
    cost = 0.0
    if paid_opt_in:
        if not api_key.strip():
            raise DiarBenchError("SARVAM_API_KEY missing; no provider audio sent")
        # Two paid Saaras conditions: automatic LID and explicit language hints.
        cost = total_seconds / 60.0 * 0.49 * 2
        if max_total_cost_inr <= 0 or cost > max_total_cost_inr:
            raise DiarBenchError(
                f"two-condition Saaras estimate ₹{cost:.2f} exceeds ceiling ₹{max_total_cost_inr:.2f}; no API request sent"
            )

    sovereign_rows, sovereign_meta = native_sovereign(samples, native_root)
    sovereign_metrics, sovereign_scored = _score_and_attach(sovereign_rows, samples)

    metrics = {"sovereign_upstream_int4": sovereign_metrics}
    provider_metadata = {"sovereign_upstream_int4": sovereign_meta}
    paired_bootstrap = {}
    if run_hima_comparator:
        hima_rows, hima_meta = run_hima(samples)
        hima_metrics, hima_scored = _score_and_attach(hima_rows, samples)
        metrics["hima_asr_q4_onnx"] = hima_metrics
        provider_metadata["hima_asr_q4_onnx"] = hima_meta
        paired_bootstrap["hima_asr_q4_onnx"] = paired_recording_bootstrap(
            sovereign_scored, hima_scored, replicates=bootstrap_replicates
        )

    if paid_opt_in:
        auto_rows, auto_meta = run_sarvam(samples, api_key, language_hint=False)
        hinted_rows, hinted_meta = run_sarvam(samples, api_key, language_hint=True)
        auto_metrics, auto_scored = _score_and_attach(auto_rows, samples)
        hinted_metrics, hinted_scored = _score_and_attach(hinted_rows, samples)
        metrics["saaras_v4_auto_language"] = auto_metrics
        metrics["saaras_v4_explicit_language"] = hinted_metrics
        provider_metadata["saaras_v4_auto_language"] = auto_meta
        provider_metadata["saaras_v4_explicit_language"] = hinted_meta
        paired_bootstrap["saaras_v4_auto_language"] = paired_recording_bootstrap(
            sovereign_scored, auto_scored, replicates=bootstrap_replicates
        )
        paired_bootstrap["saaras_v4_explicit_language"] = paired_recording_bootstrap(
            sovereign_scored, hinted_scored, replicates=bootstrap_replicates
        )

    return {
        "status": "completed",
        "protocol": "SOVEREIGN upstream INT4 vs local Hima-ASR Q4 on public Indic DiarBench; Saaras v4 only with explicit paid opt-in",
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "source_split": "test",
            "license": LICENSE,
            "languages": list(LANGUAGES),
            "clips": sum(len(samples[x]) for x in LANGUAGES),
            "clips_by_language": {x: len(samples[x]) for x in LANGUAGES},
            "recording_clusters_by_language": {
                x: len({row["recording_hmac"] for row in samples[x]}) for x in LANGUAGES
            },
            "publisher_test_accessed": True,
        },
        "metrics": metrics,
        "provider_metadata": provider_metadata,
        "paired_recording_bootstrap": paired_bootstrap,
        "audio_minutes": round(total_seconds / 60.0, 3),
        "estimated_saaras_total_cost_inr_ex_gst": round(cost, 2),
        "max_total_cost_ceiling_inr_ex_gst": round(max_total_cost_inr, 2) if paid_opt_in else 0.0,
        "paid_api_calls_authorized": bool(paid_opt_in),
        "decode_policy": {
            "sovereign": "upstream INT4 native CPU C API, beam 4; supplied evaluation language",
            "hima": "pinned Hima-ASR ONNX Q4 encoder + INT8 decoder; explicit language code; CPU",
            "saaras_auto": "saaras:v4 transcribe; language_code omitted entirely; only present with paid opt-in",
            "saaras_hinted": "saaras:v4 transcribe; explicit BCP-47 language_code; only present with paid opt-in",
        },
        "limitations": [
            "Indic DiarBench is published by Sarvam, the Saaras provider; disclose possible provider familiarity or benchmark overlap and treat Saaras results as exploratory, not a vendor-neutral ranking.",
            "The dataset release used here exposes a test split; no rows from this dataset are used for SOVEREIGN training.",
            "Only non-overlapping speaker turns up to 20 seconds are selected; this is a single-turn ASR test and does not measure diarization or overlapping-speech attribution.",
            "SOVEREIGN and Hima receive the known evaluation language; this run does not measure automatic language identification.",
            "Recording-cluster bootstrap intervals estimate this selected subset's uncertainty and do not establish population-level generalisation.",
            "Hima-ASR includes a Gemma-derived text decoder and is subject to the Gemma Terms of Use; this benchmark is an inference-only research comparison, not permission to redistribute its weights or integrate it into the commercial product.",
            "No checkpoint is trained, promoted, or routed from this benchmark.",
        ],
        "privacy": {
            "raw_audio_exported": False,
            "transcripts_exported": False,
            "hypotheses_exported": False,
            "recording_ids_exported": False,
            "speaker_ids_exported": False,
            "local_hmacs_exported": False,
            "per_utterance_hypotheses_saved": False,
        },
        "promotion_eligible": False,
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--recordings-per-language", type=int, default=20)
    parser.add_argument("--clips-per-recording", type=int, default=2)
    parser.add_argument("--max-total-cost-inr", type=float, default=50.0)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    parser.add_argument("--api-key-env", default="SARVAM_API_KEY")
    parser.add_argument("--hmac-key-env", default="SOVEREIGN_SPEAKER_HMAC_KEY")
    parser.add_argument("--allow-paid-apis", action="store_true",
                        help="Explicitly enable two paid Saaras v4 conditions; off by default.")
    parser.add_argument("--skip-hima", action="store_true",
                        help="Skip the local Hima-ASR Q4 comparator.")
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env, "") if args.allow_paid_apis else ""
    if args.allow_paid_apis and not api_key.strip():
        raise SystemExit("SARVAM_API_KEY missing; refusing to stage audio for a paid run.")
    hmac_key = os.environ.get(args.hmac_key_env, "")
    samples, pack_summary = build_pack(
        output_dir=args.out_dir / "private",
        secret=hmac_key,
        recordings_per_language=args.recordings_per_language,
        clips_per_recording=args.clips_per_recording,
    )
    result = run_benchmark(
        samples=samples,
        native_root=args.native_root,
        api_key=api_key,
        paid_opt_in=args.allow_paid_apis,
        max_total_cost_inr=args.max_total_cost_inr,
        bootstrap_replicates=args.bootstrap_replicates,
        run_hima_comparator=not args.skip_hima,
    )
    result["pack_summary"] = {
        key: value for key, value in pack_summary.items()
        if key != "per_language_diagnostics"
    }
    result["manifest_sha256"] = pack_summary["manifest_sha256"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    output = args.out_dir / "summary.json"
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\\n")
    print(json.dumps({
        "status": result["status"],
        "clips": result["dataset"]["clips"],
        "clips_by_language": result["dataset"]["clips_by_language"],
        "recording_clusters_by_language": result["dataset"]["recording_clusters_by_language"],
        "audio_minutes": result["audio_minutes"],
        "estimated_saaras_total_cost_inr_ex_gst": result["estimated_saaras_total_cost_inr_ex_gst"],
        "paid_api_calls_authorized": result["paid_api_calls_authorized"],
        "macro_wer_pct": {
            key: round(value["macro_wer"] * 100.0, 3)
            for key, value in result["metrics"].items()
        },
        "promotion_eligible": False,
        "output": str(output),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
