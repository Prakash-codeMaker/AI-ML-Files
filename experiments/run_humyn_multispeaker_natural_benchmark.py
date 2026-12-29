#!/usr/bin/env python3
"""Recording-clustered CPU ASR evaluation on Humyn Labs' CC-BY-4.0 multi-speaker corpus.

This is an evaluation-only natural-speech track. The dataset's single train split
is not a publisher-held-out split; recordings are used only for a diagnostic
cross-model comparison and are never added to student training.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASET_ID = "humyn-labs/Indic-High-Fidelity-MultiSpeaker-ASR"
DATASET_REVISION = "2e4879d569bd57f675c227a41fecf4a2e56f467c"
DATASET_LICENSE = "CC-BY-4.0"
DATASET_ATTRIBUTION = "Humyn Labs, Indic-High-Fidelity-MultiSpeaker-ASR, CC BY 4.0"
TARGET_LANGUAGES = ("assamese", "bengali", "hindi")
DATASET_LANGUAGE_CODES = {"assamese": "as", "bengali": "bn", "hindi": "hi"}
SAMPLE_RATE = 16_000


def parse_timestamp(value: Any) -> float:
    """Convert seconds or HH:MM:SS[.mmm] timestamps to seconds."""
    if isinstance(value, (int, float)):
        result = float(value)
    else:
        text = str(value or "").strip()
        if not text:
            raise ValueError("empty timestamp")
        parts = text.split(":")
        if len(parts) == 1:
            result = float(parts[0])
        elif len(parts) == 3:
            result = float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        else:
            raise ValueError(f"unsupported timestamp format: {text!r}")
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"invalid timestamp value: {value!r}")
    return result


def parse_transcript_json(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, list):
        data = value
    elif isinstance(value, dict):
        data = value.get("segments") or value.get("transcript") or []
    elif isinstance(value, str):
        data = json.loads(value)
        if isinstance(data, str):
            data = json.loads(data)
    else:
        raise ValueError("transcript_json must be a list, mapping or JSON string")
    if isinstance(data, dict):
        data = data.get("segments") or data.get("transcript") or []
    if not isinstance(data, list):
        raise ValueError("transcript_json did not contain a segment list")
    return [item for item in data if isinstance(item, dict)]


def _recording_audio_to_array(audio: dict[str, Any], soundfile, np):
    raw = audio.get("bytes")
    path = audio.get("path")
    if raw is not None:
        source = io.BytesIO(raw)
    elif path:
        source = str(path)
    elif audio.get("array") is not None:
        array = np.asarray(audio["array"], dtype=np.float32)
        rate = int(audio.get("sampling_rate", 0))
        if rate != SAMPLE_RATE:
            raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {rate}")
        if array.ndim == 2:
            array = array.mean(axis=1)
        return np.ascontiguousarray(array, dtype=np.float32)
    else:
        raise ValueError("audio field has neither bytes, path nor decoded array")
    array, sample_rate = soundfile.read(source, dtype="float32", always_2d=True)
    if int(sample_rate) != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {sample_rate}")
    if array.size == 0:
        raise ValueError("empty source recording")
    return np.ascontiguousarray(array.mean(axis=1), dtype=np.float32)


def _select_recording_segments(
    segments: list[dict[str, Any]],
    *,
    recording_id: str,
    language: str,
    waveform,
    sample_count: int,
    seed: int,
    np,
) -> list[dict[str, Any]]:
    """Choose candidates round-robin over local speaker labels in one recording."""
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for segment in segments:
        text = str(segment.get("text") or "").strip()
        speaker = str(segment.get("speaker") or "").strip()
        start_value = segment.get("start_seconds", segment.get("start"))
        end_value = segment.get("end_seconds", segment.get("end"))
        if not text or not speaker or start_value is None or end_value is None:
            continue
        try:
            start, end = parse_timestamp(start_value), parse_timestamp(end_value)
        except (TypeError, ValueError):
            continue
        duration = end - start
        if duration < 0.6 or duration > 25.0:
            continue
        start_sample = max(0, int(round(start * SAMPLE_RATE)))
        end_sample = min(len(waveform), int(round(end * SAMPLE_RATE)))
        if end_sample <= start_sample:
            continue
        chunk = np.ascontiguousarray(waveform[start_sample:end_sample], dtype=np.float32)
        if not np.isfinite(chunk).all():
            continue
        if len(chunk) < 1600:
            continue
        by_speaker[speaker].append({
            "language": language,
            "recording_id": recording_id,
            "speaker_local": speaker,
            "reference": text,
            "audio": chunk,
            "audio_seconds": len(chunk) / SAMPLE_RATE,
            "segment_start_seconds": start,
        })
    if not by_speaker:
        return []
    rng = random.Random(seed)
    speaker_ids = sorted(by_speaker)
    for items in by_speaker.values():
        rng.shuffle(items)
    selected = []
    positions = {speaker: 0 for speaker in speaker_ids}
    while len(selected) < sample_count:
        progressed = False
        for speaker in speaker_ids:
            position = positions[speaker]
            if position < len(by_speaker[speaker]):
                selected.append(by_speaker[speaker][position])
                positions[speaker] += 1
                progressed = True
                if len(selected) >= sample_count:
                    break
        if not progressed:
            break
    return selected


def balanced_recording_sample(
    candidates_by_language: dict[str, dict[str, list[dict[str, Any]]]],
    sample_count: int,
    seed: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Sample equally across recordings; fail if the language lacks independent recordings."""
    selected: dict[str, list[dict[str, Any]]] = {}
    diagnostics = {}
    for lang in TARGET_LANGUAGES:
        recordings = candidates_by_language.get(lang, {})
        # Discard recordings that cannot contribute at least one segment from
        # each of their two local speakers.
        valid_recordings = {
            recording_id: list(items)
            for recording_id, items in recordings.items()
            if len({item.get("speaker_local") for item in items}) >= 2
            and len(items) >= 2
        }
        if len(valid_recordings) < 2:
            raise ValueError(
                f"{lang} requires at least two distinct two-speaker recordings; "
                f"found {len(valid_recordings)} eligible recordings"
            )
        # Each retained recording must contribute at least two clips. Cap the
        # number of recording clusters at floor(sample_count/2), while choosing
        # enough capacity to reach the requested sample size.
        candidate_ids = sorted(valid_recordings)
        rng = random.Random(seed + len(lang) * 1009)
        rng.shuffle(candidate_ids)
        record_ids = []
        total_capacity = 0
        max_recordings = sample_count // 2
        for recording_id in candidate_ids:
            if len(record_ids) >= max_recordings:
                break
            record_ids.append(recording_id)
            total_capacity += len(valid_recordings[recording_id])
            if len(record_ids) >= 2 and total_capacity >= sample_count:
                break
        if len(record_ids) < 2 or total_capacity < sample_count:
            raise ValueError(
                f"{lang} has only {total_capacity} eligible segments across "
                f"{len(record_ids)} selected two-speaker recordings; requested {sample_count}"
            )
        record_ids.sort()
        # _select_recording_segments already interleaves each recording's local
        # speakers. Preserve that order; another shuffle could drop a speaker.
        shuffled = {
            recording_id: valid_recordings[recording_id]
            for recording_id in record_ids
        }
        picks = []
        positions = {recording_id: 0 for recording_id in record_ids}
        while len(picks) < sample_count:
            progressed = False
            for recording_id in record_ids:
                pos = positions[recording_id]
                if pos < len(shuffled[recording_id]):
                    picks.append(shuffled[recording_id][pos])
                    positions[recording_id] += 1
                    progressed = True
                    if len(picks) >= sample_count:
                        break
            if not progressed:
                break
        if len(picks) < sample_count:
            raise ValueError(
                f"{lang} has only {len(picks)} eligible segments across "
                f"{len(record_ids)} recordings; requested {sample_count}"
            )
        recording_counts = defaultdict(int)
        speaker_counts = defaultdict(set)
        for item in picks:
            recording_counts[item["recording_id"]] += 1
            speaker_counts[item["recording_id"]].add(item["speaker_local"])
        if any(len(speaker_counts[rid]) < 2 for rid in record_ids if recording_counts[rid]):
            raise ValueError(f"{lang} sample must retain both local speakers within sampled recordings")
        selected[lang] = picks
        diagnostics[lang] = {
            "available_two_speaker_recordings": len(valid_recordings),
            "selected_recording_count": len(record_ids),
            "recording_ids_sha256": [
                hashlib.sha256(rid.encode("utf-8")).hexdigest() for rid in record_ids
            ],
            "sampled_clips": len(picks),
            "clips_per_recording": dict(recording_counts),
            "local_speakers_per_recording": {
                hashlib.sha256(rid.encode("utf-8")).hexdigest(): len(speakers)
                for rid, speakers in speaker_counts.items()
            },
        }
    return selected, diagnostics


def load_humyn_natural_samples(sample_count: int, seed: int):
    """Stream the pinned public corpus; keep only selected 3-language audio segments."""
    import numpy as np
    import soundfile
    from datasets import Audio, load_dataset

    dataset = load_dataset(
        DATASET_ID, split="train", revision=DATASET_REVISION, streaming=True,
    )
    dataset = dataset.cast_column("audio", Audio(decode=False))
    candidates: dict[str, dict[str, list[dict[str, Any]]]] = {
        lang: {} for lang in TARGET_LANGUAGES
    }
    seen_recordings = defaultdict(int)
    rows_seen = 0
    for row_index, row in enumerate(dataset):
        rows_seen += 1
        language = str(row.get("language") or "").strip().casefold()
        if language not in TARGET_LANGUAGES:
            continue
        recording_id = str(row.get("file_name") or row.get("recording_id") or "").strip()
        if not recording_id:
            raise ValueError(f"target-language row {row_index} lacks file_name/recording_id")
        segments = parse_transcript_json(row.get("transcript_json"))
        waveform = _recording_audio_to_array(row.get("audio") or {}, soundfile, np)
        clips = _select_recording_segments(
            segments,
            recording_id=recording_id,
            language=language,
            waveform=waveform,
            sample_count=max(sample_count, 30),
            seed=seed + row_index * 1009,
            np=np,
        )
        if clips:
            candidates[language][recording_id] = clips
            seen_recordings[language] += 1
        del waveform
    selected, diagnostics = balanced_recording_sample(candidates, sample_count, seed)
    for language, items in selected.items():
        seen = set()
        for item in items:
            import numpy as np
            digest = hashlib.sha256(np.ascontiguousarray(item["audio"]).tobytes()).hexdigest()
            if digest in seen:
                raise ValueError(f"duplicate audio segment in {language}")
            seen.add(digest)
            item["audio_sha256"] = digest
            item["recording_group_id"] = hashlib.sha256(
                item["recording_id"].encode("utf-8")
            ).hexdigest()
    return selected, {
        "id": DATASET_ID,
        "revision": DATASET_REVISION,
        "split": "train (entire corpus; recording-grouped diagnostic sample only)",
        "license": DATASET_LICENSE,
        "attribution": DATASET_ATTRIBUTION,
        "rows_seen": rows_seen,
        "target_language_recordings": dict(seen_recordings),
        "sample_count_per_language": sample_count,
        "seed": seed,
        "audio_sample_rate": SAMPLE_RATE,
        "speaker_metadata_used": "local Speaker 1/2 labels only for balanced sampling; local labels are not assumed unique across recordings",
        "evaluation_only": True,
        "training_used": False,
        "publisher_train_dev_test_split": None,
    }, diagnostics


def run_humyn_benchmark(samples_by_language, output_dir: Path, *, threads: int = 4, bootstrap_replicates: int = 5000):
    from experiments.run_fleurs_validation_four_language import (
        aggregate, paired_sentence_bootstrap, _load_indicconformer_int8,
        _transcribe_indicconformer_int8,
    )
    from sovereign_fast.transcribe import load_pravega, transcribe_one
    import numpy as np
    import torch

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    scored: dict[str, list[dict[str, Any]]] = {
        "pravega_beam": [],
        "indicconformer_int8_ctc": [],
        "indicconformer_int8_rnnt": [],
    }
    load_seconds = {}
    for lang in TARGET_LANGUAGES:
        started = time.perf_counter()
        pravega, _ = load_pravega(lang, "beam", threads, offline=False)
        load_seconds.setdefault("pravega_beam", {})[lang] = time.perf_counter() - started
        route = {"backend": "pravega", "decoder": "beam", "language": lang}
        for item in samples_by_language[lang]:
            hypothesis, elapsed, _ = transcribe_one(
                pravega, route, item["audio"], item["audio_seconds"],
            )
            from experiments.run_fleurs_validation_four_language import score_pair
            counts = score_pair(item["reference"], hypothesis)
            scored["pravega_beam"].append({
                **counts, "language": lang,
                "sentence_group_id": item["recording_group_id"],
                "audio_sha256": item["audio_sha256"],
                "latency_seconds": elapsed, "audio_seconds": item["audio_seconds"],
            })
        del pravega

    started = time.perf_counter()
    indic = _load_indicconformer_int8(offline=False)
    indic_load_seconds = time.perf_counter() - started
    load_seconds["indicconformer_int8_ctc"] = {"all_languages": indic_load_seconds}
    load_seconds["indicconformer_int8_rnnt"] = {"all_languages": indic_load_seconds}
    from experiments.run_fleurs_validation_four_language import score_pair
    for lang in TARGET_LANGUAGES:
        for item in samples_by_language[lang]:
            for model_name, decoding in (
                ("indicconformer_int8_ctc", "ctc"),
                ("indicconformer_int8_rnnt", "rnnt"),
            ):
                hypothesis, elapsed = _transcribe_indicconformer_int8(
                    indic, item["audio"], lang, decoding,
                )
                counts = score_pair(item["reference"], hypothesis)
                scored[model_name].append({
                    **counts, "language": lang,
                    "sentence_group_id": item["recording_group_id"],
                    "audio_sha256": item["audio_sha256"],
                    "latency_seconds": elapsed, "audio_seconds": item["audio_seconds"],
                })
    del indic

    metrics = {name: aggregate(rows) for name, rows in scored.items()}
    # aggregate() intentionally withholds its four-language macro fields when
    # coverage is partial. This separate three-language track explicitly
    # reports macro over its own declared languages without mislabelling it.
    for summary_metrics in metrics.values():
        summary_metrics["natural_track_macro_WER"] = summary_metrics["macro_WER_on_covered_languages"]
        summary_metrics["natural_track_macro_CER"] = summary_metrics["macro_CER_on_covered_languages"]
    bootstrap = paired_sentence_bootstrap(
        scored, "pravega_beam", bootstrap_replicates, 20261229,
    )
    for comparison in bootstrap.get("comparisons", {}).values():
        comparison["method"] = (
            "paired bootstrap resampling whole source recordings within language; "
            "recordings are the resampling clusters; two speaker turns remain nested inside each source recording"
        )
    summary = {
        "status": "completed",
        "protocol": "SOVEREIGN Humyn multi-speaker conversational CPU development benchmark",
        "dataset": {
            "id": DATASET_ID, "revision": DATASET_REVISION,
            "split": "train (single corpus split; used for diagnostic evaluation only)",
            "license": DATASET_LICENSE, "attribution": DATASET_ATTRIBUTION,
            "speaker_disjoint": False,
            "source_recording_disjoint_bootstrap": True,
            "sample_count_per_language": len(samples_by_language[TARGET_LANGUAGES[0]]),
            "target_languages": list(TARGET_LANGUAGES),
        "dataset_language_codes": DATASET_LANGUAGE_CODES,
        "coverage_note": "This dataset release declares Assamese, Bengali and Hindi but no Odia rows; this is a three-language natural-speech evaluation track, not a four-language replacement.",
            "rows_seen": None,
            "publisher_test_split_available": False,
        },
        "metrics": metrics,
        "reported_macro_definition": "unweighted mean across the three declared natural-speech target languages: Assamese, Bengali and Hindi; not a four-language SOVEREIGN macro",
        "recording_cluster_diagnostics": {
            lang: {
                "recording_groups": len({
                    x["sentence_group_id"] for x in scored["pravega_beam"]
                    if x["language"] == lang
                }),
                "paired_clips": sum(
                    1 for x in scored["pravega_beam"] if x["language"] == lang
                ),
            }
            for lang in TARGET_LANGUAGES
        },
        "paired_recording_group_bootstrap": bootstrap,
        "model_load_seconds": load_seconds,
        "source_audio_exported": False,
        "transcripts_exported": False,
        "references_or_hypotheses_exported": False,
        "limitations": [
            "This dataset exposes one train split only; this is a diagnostic evaluation sample, not publisher-held-out testing.",
            "All target-language recordings were evaluated; bootstrap resamples whole recordings within language, not speakers.",
            "Two local speaker turns are nested within a source recording; speaker IDs are not assumed globally unique.",
            "The dataset release has no Odia rows and this benchmark therefore covers Assamese, Bengali and Hindi only.",
            "There may be only a few recordings per target language; recording-cluster bootstrap intervals will be coarse.",
            "No data from this benchmark is used for SOVEREIGN training.",
            "This conversational corpus does not replace a larger independently curated speaker-disjoint production test.",
        ],
    }
    (output_dir / "prediction_metrics.jsonl").write_text(
        "\n".join(
            json.dumps({**row, "model": model}, ensure_ascii=False)
            for model, rows in scored.items() for row in rows
        ) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--clips-per-language", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=5000)
    args = parser.parse_args()
    if not 10 <= args.clips_per_language <= 50:
        raise SystemExit("--clips-per-language must be between 10 and 50")
    samples, dataset_info, diagnostics = load_humyn_natural_samples(
        args.clips_per_language, args.seed,
    )
    result = run_humyn_benchmark(
        samples, args.out_dir, threads=args.threads,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    result["dataset"].update(dataset_info)
    result["recording_cluster_diagnostics"] = diagnostics
    (args.out_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "status": result["status"],
        "dataset": result["dataset"],
        "macro_WER": {
            name: value["natural_track_macro_WER"] for name, value in result["metrics"].items()
        },
        "macro_CER": {
            name: value["natural_track_macro_CER"] for name, value in result["metrics"].items()
        },
        "recording_cluster_bootstrap": result["paired_recording_group_bootstrap"],
        "output": str(args.out_dir / "summary.json"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
