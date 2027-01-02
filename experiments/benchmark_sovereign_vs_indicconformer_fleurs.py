#!/usr/bin/env python3
"""Matched four-language SOVEREIGN vs IndicConformer-600M FLEURS benchmark.

Uses the public FLEURS TEST split and AI4Bharat's public .nemo checkpoint.
Only aggregate metrics and hashes are written; audio, references, hypotheses,
speaker IDs and speaker HMACs remain in runner memory / ephemeral storage.
This is a read-speech evaluation, not the gated IndicVoices natural-speech study.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import resource
import secrets
import statistics
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from benchmark_indic_competitors import native_sovereign, score_rows
from run_indicvoices_speaker_disjoint_benchmark import paired_speaker_bootstrap

DATASET_ID = "google/fleurs"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LANGUAGES = {
    "as": ("assamese", "as_in"),
    "bn": ("bengali", "bn_in"),
    "hi": ("hindi", "hi_in"),
    "or": ("odia", "or_in"),
}
SAMPLE_RATE = 16_000
EXPECTED_CHECKPOINT_SHA256 = "5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426"
EXPECTED_MODEL_CLASS = "EncDecHybridRNNTCTCBPEModel"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def speaker_digest(language: str, speaker_id: str, key: bytes) -> str:
    message = f"{DATASET_ID}|{language}|{speaker_id}".encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).hexdigest()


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


def load_speaker_disjoint_fleurs(
    *,
    output_dir: Path,
    speakers_per_language: int = 20,
    clips_per_speaker: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    """Select stable test speakers without exporting their source IDs."""
    from datasets import Audio, load_dataset

    if speakers_per_language < 20 or speakers_per_language > 100:
        raise ValueError("speakers_per_language must be between 20 and 100")
    if clips_per_speaker != 2:
        raise ValueError("This protocol fixes exactly two clips per speaker")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing non-empty audio directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    key = secrets.token_bytes(32)
    samples: dict[str, list[dict[str, Any]]] = {}

    for language, (language_name, config) in LANGUAGES.items():
        # First pass reads speaker metadata only. No audio is decoded here.
        metadata = load_dataset(
            DATASET_ID,
            name=config,
            split="test",
            revision=DATASET_REVISION,
            streaming=True,
        ).select_columns(["speaker_id"])

        indices_by_speaker: dict[str, list[int]] = {}
        for row_index, row in enumerate(metadata):
            speaker_id = str(row.get("speaker_id") or "").strip()
            if speaker_id:
                bucket = indices_by_speaker.setdefault(speaker_id, [])
                if len(bucket) < clips_per_speaker:
                    bucket.append(row_index)

        eligible = [
            speaker_id for speaker_id, indices in indices_by_speaker.items()
            if len(indices) == clips_per_speaker
        ]
        ranked = sorted(
            eligible,
            key=lambda speaker_id: hashlib.sha256(
                f"{DATASET_ID}|{language}|{speaker_id}".encode("utf-8")
            ).digest(),
        )
        if len(ranked) < speakers_per_language:
            raise RuntimeError(
                f"{config}: only {len(ranked)} TEST speakers have two clips; "
                f"need {speakers_per_language}"
            )
        chosen = ranked[:speakers_per_language]
        selected: dict[int, tuple[str, str]] = {}
        for speaker_id in chosen:
            digest = speaker_digest(language, speaker_id, key)
            for row_index in indices_by_speaker[speaker_id]:
                selected[row_index] = (speaker_id, digest)
        del indices_by_speaker, ranked, eligible

        # Second pass decodes only selected rows. FLEURS TEST is public.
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
        for row_index, row in enumerate(dataset):
            identity = selected.get(row_index)
            if identity is None:
                continue
            source_speaker_id, speaker_hmac = identity
            waveform = read_audio_object(row.get("audio"))
            audio_hash = hashlib.sha256(waveform.tobytes()).hexdigest()
            if audio_hash in seen_hashes:
                raise RuntimeError(f"{config}: duplicate waveform hash in selected TEST clips")
            seen_hashes.add(audio_hash)
            audio_path = lang_dir / f"{speaker_hmac[:16]}-{row_index:08d}.wav"
            sf.write(audio_path, waveform, SAMPLE_RATE, subtype="PCM_16")
            reference = str(row.get("transcription") or "").strip()
            if not reference:
                raise ValueError(f"{config}: selected clip has an empty reference")
            rows.append({
                "audio_path": audio_path,
                "text": reference,
                "duration": len(waveform) / SAMPLE_RATE,
                "audio_sha256": audio_hash,
                "speaker_hmac": speaker_hmac,
            })
            if len(rows) == len(selected):
                break

        if len(rows) != speakers_per_language * clips_per_speaker:
            raise RuntimeError(
                f"{config}: materialized {len(rows)} selected clips; "
                f"expected {speakers_per_language * clips_per_speaker}"
            )
        samples[language] = rows
        print(
            f"Selected {len(rows)} held-out {language_name} clips across "
            f"{speakers_per_language} speaker clusters.",
            flush=True,
        )

    return samples


def attach_speaker_hmacs(
    scored_rows: list[dict[str, Any]],
    samples: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    by_audio = {
        row["audio_sha256"]: row["speaker_hmac"]
        for language in samples
        for row in samples[language]
    }
    for row in scored_rows:
        try:
            row["speaker_hmac"] = by_audio[row["audio_sha256"]]
        except KeyError as exc:
            raise ValueError("Scored clip has no matching FLEURS speaker cluster") from exc
    return scored_rows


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
    speakers_per_language: int = 20,
    clips_per_speaker: int = 2,
    bootstrap_replicates: int = 2000,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite benchmark report: {output_path}")
    audio_root = output_path.parent / "fleurs-private-audio"
    samples = load_speaker_disjoint_fleurs(
        output_dir=audio_root,
        speakers_per_language=speakers_per_language,
        clips_per_speaker=clips_per_speaker,
    )
    total_clips = sum(len(items) for items in samples.values())
    total_audio_seconds = sum(
        row["duration"] for items in samples.values() for row in items
    )

    baseline_rows, baseline_meta = native_sovereign(samples, native_root)
    if len(baseline_rows) != total_clips:
        raise RuntimeError("SOVEREIGN did not return one transcript for every selected clip")
    baseline_metrics, baseline_scored = score_rows(baseline_rows)
    baseline_scored = attach_speaker_hmacs(baseline_scored, samples)

    teacher_rows, teacher_meta = run_indicconformer_nemo(samples, checkpoint)
    if len(teacher_rows) != total_clips:
        raise RuntimeError("IndicConformer did not return one transcript for every selected clip")
    teacher_metrics, teacher_scored = score_rows(teacher_rows)
    teacher_scored = attach_speaker_hmacs(teacher_scored, samples)

    paired = paired_speaker_bootstrap(
        baseline_scored,
        teacher_scored,
        candidate_name="IndicConformer-600M (NeMo CTC)",
        replicates=bootstrap_replicates,
        seed=20270102,
    )

    result = {
        "status": "completed",
        "protocol": "matched public FLEURS TEST read-speech; four languages; speaker-clustered sample",
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "source_split": "test",
            "license": "CC-BY-4.0",
            "languages": list(LANGUAGES),
            "clips": total_clips,
            "speakers_per_language": speakers_per_language,
            "clips_per_speaker": clips_per_speaker,
            "speaker_counts": {language: speakers_per_language for language in LANGUAGES},
            "audio_minutes": round(total_audio_seconds / 60.0, 3),
        },
        "metrics": {
            "sovereign_upstream_int4": baseline_metrics,
            "indicconformer_600m_nemo_ctc": teacher_metrics,
        },
        "models": {
            "sovereign": baseline_meta,
            "indicconformer_600m": teacher_meta,
        },
        "paired_speaker_bootstrap": paired,
        "limitations": [
            "FLEURS is read speech and does not replace natural conversational or noisy field evaluation.",
            "The sample is speaker-clustered but selected from the public publisher TEST split; it is not blind against public benchmark exposure.",
            "SOVEREIGN and IndicConformer both receive the known language label; language identification is not evaluated.",
            "No SraVaani model is included in this no-token fallback comparison.",
            "No audio, transcript, hypothesis, local path, speaker ID or HMAC is exported.",
            "No training, student promotion or production routing change is performed.",
        ],
        "publisher_test_accessed": True,
        "audio_exported": False,
        "transcripts_exported": False,
        "speaker_ids_exported": False,
        "speaker_hmacs_exported": False,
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
        "speakers_per_language": speakers_per_language,
        "paired_comparison": "baseline minus candidate; positive favours IndicConformer-600M",
        "report": str(output_path),
        "promotion_eligible": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speakers-per-language", type=int, default=20)
    parser.add_argument("--clips-per-speaker", type=int, default=2)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    summary = run(
        native_root=args.native_root,
        checkpoint=args.checkpoint,
        output_path=args.output,
        speakers_per_language=args.speakers_per_language,
        clips_per_speaker=args.clips_per_speaker,
        bootstrap_replicates=args.bootstrap_replicates,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
