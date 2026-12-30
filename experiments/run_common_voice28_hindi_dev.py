#!/usr/bin/env python3
"""Speaker-disjoint Hindi Common Voice 28 DEV benchmark for TinyASR.

Only the local canonical TRAIN/DEV manifest is read; TEST is never opened.
The benchmark scores all DEV clips on identical audio with three CPU systems:
Pravega beam, IndicConformer INT8 CTC, and TinyASR INT4. Uncertainty is
bootstrapped by opaque speaker-HMAC clusters. Only aggregate counts and metrics
are written. Audio is decoded into a temporary float32 spool, deleted in
finally, and never uploaded. Transcripts/hypotheses remain memory-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import regex

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

from run_fleurs_validation_four_language import (  # noqa: E402
    edit_distance,
    normalize_text,
    _load_indicconformer_int8,
    _transcribe_indicconformer_int8,
)
from sovereign_fast.transcribe import (  # noqa: E402
    INDICCONFORMER_REV,
    PRAVEGA_REV,
    load_pravega,
    transcribe_one,
)
from sovereign_fast.tinyasr_capi import TinyASRPack  # noqa: E402
from run_tinyasr_fleurs_comparison import (  # noqa: E402
    TINYASR_RUNTIME_COMMIT,
    TINYASR_WEIGHTS_REPO,
    TINYASR_WEIGHTS_REVISION,
    TINYASR_API_VERSION,
    load_asset_checksum_manifest,
    require_pack_paths,
    sha256_file,
)
from tinyasr_unicode_diagnostics import (  # noqa: E402
    aggregate_unicode_profiles,
    unicode_error_profile,
)

DATASET_ID = "cmxnvf0jj00a107o0f9rcrwis"
DATASET_REVISION = "cv-corpus-28.0-2026-12-04"
DATASET_LICENSE = "CC0-1.0"
DATASET_URL = f"https://mozilladatacollective.com/datasets/{DATASET_ID}"
SAMPLE_RATE = 16_000
LANGUAGE = "hindi"
LANGUAGE_CODE = "hi"
HMAC_FIELD = "speaker_hmac"


def _is_sha256(value: Any) -> bool:
    text = str(value or "").lower()
    return len(text) == 64 and all(ch in "0123456789abcdef" for ch in text)


def read_speaker_disjoint_manifest(
    manifest_path: Path,
    corpus_root: Path,
    *,
    minimum_dev_speakers: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read only canonical TRAIN/DEV rows and prove zero speaker/audio leakage."""
    manifest_path = Path(manifest_path).expanduser().resolve()
    root = Path(corpus_root).expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Canonical Common Voice manifest not found: {manifest_path}")
    if not root.is_dir():
        raise NotADirectoryError(root)
    if minimum_dev_speakers < 2:
        raise ValueError("minimum_dev_speakers must be at least 2")

    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    seen_audio: dict[str, str] = {}
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"manifest line {line_no}: expected JSON object")
            forbidden_fields = {
                "client_id", "speaker_id", "raw_speaker_id", "speaker_name",
                "age", "gender", "accent", "accents",
            }
            leaked_fields = forbidden_fields.intersection(row)
            if leaked_fields:
                raise ValueError(
                    f"manifest line {line_no}: raw contributor or demographic fields are forbidden"
                )
            split = str(row.get("split") or "").lower()
            if split not in {"train", "dev"}:
                raise ValueError(f"manifest line {line_no}: only TRAIN/DEV are allowed; found {split!r}")
            if row.get("dataset_id") != DATASET_ID or row.get("dataset_revision") != DATASET_REVISION:
                raise ValueError(f"manifest line {line_no}: unexpected Common Voice dataset pin")
            if row.get("license") != DATASET_LICENSE:
                raise ValueError(f"manifest line {line_no}: expected CC0-1.0")
            if str(row.get("language") or "").casefold() != "hindi":
                raise ValueError(f"manifest line {line_no}: expected Hindi only")
            speaker = str(row.get(HMAC_FIELD) or "").lower()
            if not _is_sha256(speaker):
                raise ValueError(f"manifest line {line_no}: speaker HMAC must be 64 hex characters")
            audio_hash = str(row.get("audio_sha256") or "").lower()
            if not _is_sha256(audio_hash):
                raise ValueError(f"manifest line {line_no}: audio_sha256 must be 64 hex characters")
            audio_rel = str(row.get("audio_path") or "").strip()
            if not audio_rel or "\\" in audio_rel:
                raise ValueError(f"manifest line {line_no}: invalid relative audio path")
            audio_path = (root / audio_rel).resolve()
            if root != audio_path and root not in audio_path.parents:
                raise ValueError(f"manifest line {line_no}: audio path escapes corpus root")
            if not audio_path.is_file():
                raise FileNotFoundError(f"manifest line {line_no}: local audio file missing")
            if split == "dev" and not str(row.get("transcript") or "").strip():
                raise ValueError(f"manifest line {line_no}: every DEV row requires a validated transcript")
            if split == "train" and "transcript" not in row and row.get("source_bucket") != "other_unlabelled":
                raise ValueError(f"manifest line {line_no}: unlabelled TRAIN row has an unexpected source")
            prior_split = seen_audio.get(audio_hash)
            if prior_split is not None:
                raise ValueError(f"duplicate audio hash appears more than once ({prior_split}/{split})")
            seen_audio[audio_hash] = split
            normalized = dict(row)
            normalized["speaker_hmac"] = speaker
            normalized["audio_sha256"] = audio_hash
            normalized["audio_path_absolute"] = str(audio_path)
            (train_rows if split == "train" else dev_rows).append(normalized)

    if not train_rows or not dev_rows:
        raise ValueError("both TRAIN and DEV must contain rows")
    train_speakers = {row[HMAC_FIELD] for row in train_rows}
    dev_speakers = {row[HMAC_FIELD] for row in dev_rows}
    overlap = train_speakers & dev_speakers
    if overlap:
        raise ValueError(f"TRAIN/DEV speaker leakage detected: {len(overlap)} opaque keys")
    if len(dev_speakers) < minimum_dev_speakers:
        raise ValueError(
            f"DEV has only {len(dev_speakers)} speakers; minimum is {minimum_dev_speakers}"
        )
    stats = {
        "train_rows": len(train_rows),
        "dev_rows": len(dev_rows),
        "train_speaker_clusters": len(train_speakers),
        "dev_speaker_clusters": len(dev_speakers),
        "train_dev_speaker_overlap": 0,
        "train_dev_audio_hash_overlap": 0,
        "test_manifest_opened": False,
        "raw_client_ids_exported": False,
        "audio_or_transcript_rows_uploaded": False,
    }
    return dev_rows, stats


def decode_mp3_ffmpeg(path: Path) -> np.ndarray:
    """Decode one source clip to mono float32 16 kHz without a persistent copy."""
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "pipe:1",
    ]
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace")[-500:]
        raise RuntimeError(f"ffmpeg failed to decode a Common Voice clip: {detail}")
    audio = np.frombuffer(result.stdout, dtype="<f4").astype(np.float32, copy=True)
    if audio.size < 1600 or not np.isfinite(audio).all():
        raise ValueError("decoded Common Voice clip is empty, too short, or non-finite")
    return audio


def score_pair_grapheme(reference: str, hypothesis: str) -> dict[str, int]:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        raise ValueError("reference is empty after normalization")
    ref_words, hyp_words = ref.split(), hyp.split()
    ref_graphemes = regex.findall(r"\X", ref)
    hyp_graphemes = regex.findall(r"\X", hyp)
    return {
        "wer_errors": edit_distance(ref_words, hyp_words),
        "wer_units": len(ref_words),
        "cer_errors": edit_distance(ref_graphemes, hyp_graphemes),
        "cer_units": len(ref_graphemes),
    }


def _spool_dev_audio(dev_rows: list[dict[str, Any]], spool_path: Path) -> list[dict[str, Any]]:
    result = []
    with spool_path.open("wb") as handle:
        for row in dev_rows:
            audio_path = Path(row["audio_path_absolute"])
            if sha256_file(audio_path) != row["audio_sha256"]:
                raise ValueError("Common Voice audio SHA-256 does not match the prepared manifest")
            audio = decode_mp3_ffmpeg(audio_path)
            offset = handle.tell()
            handle.write(audio.astype("<f4", copy=False).tobytes())
            result.append({
                "audio_sha256": row["audio_sha256"],
                "speaker_hmac": row["speaker_hmac"],
                "reference": str(row["transcript"]),
                "audio_offset_bytes": offset,
                "audio_samples": int(audio.size),
                "audio_seconds": float(audio.size) / SAMPLE_RATE,
            })
            del audio
        handle.flush()
    return result


def _load_spooled_audio(spool_path: Path, item: Mapping[str, Any]) -> np.ndarray:
    offset = int(item["audio_offset_bytes"])
    count = int(item["audio_samples"])
    if offset < 0 or count < 1600 or offset % 4:
        raise ValueError("invalid temporary float32 spool descriptor")
    if spool_path.stat().st_size < offset + count * 4:
        raise ValueError("temporary audio spool is truncated")
    mapped = np.memmap(spool_path, mode="r", dtype="<f4", offset=offset, shape=(count,))
    audio = np.array(mapped, dtype=np.float32, copy=True)
    del mapped
    if not np.isfinite(audio).all():
        raise ValueError("temporary audio spool contains non-finite samples")
    return audio


def _record(scored: dict[str, list[dict[str, Any]]], model: str,
            item: Mapping[str, Any], hypothesis: str, elapsed: float) -> None:
    counts = score_pair_grapheme(str(item["reference"]), hypothesis)
    scored[model].append({
        **counts,
        "language": LANGUAGE,
        "speaker_hmac": str(item["speaker_hmac"]),
        "audio_sha256": str(item["audio_sha256"]),
        "latency_seconds": float(elapsed),
        "audio_seconds": float(item["audio_seconds"]),
        "unicode_error_profile": unicode_error_profile(
            str(item["reference"]), hypothesis
        ),
    })


def aggregate_model(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        raise ValueError("cannot aggregate an empty Hindi result set")
    wer_errors = sum(row["wer_errors"] for row in rows)
    wer_units = sum(row["wer_units"] for row in rows)
    cer_errors = sum(row["cer_errors"] for row in rows)
    cer_units = sum(row["cer_units"] for row in rows)
    latency = [row["latency_seconds"] for row in rows]
    rtf = [row["latency_seconds"] / row["audio_seconds"] for row in rows if row["audio_seconds"] > 0]
    ordered_latency = sorted(latency)

    def percentile(values: list[float], q: float) -> float | None:
        if not values:
            return None
        pos = (len(values) - 1) * q
        low, high = math.floor(pos), math.ceil(pos)
        if low == high:
            return values[low]
        return values[low] * (high - pos) + values[high] * (pos - low)

    return {
        "clips": len(rows),
        "speaker_clusters": len({row["speaker_hmac"] for row in rows}),
        "WER": wer_errors / wer_units if wer_units else None,
        "CER_grapheme": cer_errors / cer_units if cer_units else None,
        "wer_errors": wer_errors,
        "wer_units": wer_units,
        "cer_grapheme_errors": cer_errors,
        "cer_grapheme_units": cer_units,
        "latency_seconds_mean": float(np.mean(latency)),
        "latency_seconds_p50": percentile(ordered_latency, 0.5),
        "latency_seconds_p90": percentile(ordered_latency, 0.9),
        "RTF_mean": float(np.mean(rtf)) if rtf else None,
    }


def _group_by_speaker(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["speaker_hmac"])].append(row)
    return grouped


def paired_speaker_bootstrap(
    scored_by_model: Mapping[str, list[dict[str, Any]]],
    *,
    baseline: str = "indicconformer_int8_ctc",
    replicates: int = 2000,
    seed: int = 20261230,
) -> dict[str, Any]:
    if baseline not in scored_by_model:
        raise ValueError(f"baseline {baseline!r} is missing")
    if replicates < 1000:
        raise ValueError("at least 1000 speaker-cluster bootstrap replicates are required")
    base = scored_by_model[baseline]
    base_hashes = {row["audio_sha256"] for row in base}
    base_groups = _group_by_speaker(base)
    output = {}
    for model, rows in scored_by_model.items():
        if model == baseline:
            continue
        model_hashes = {row["audio_sha256"] for row in rows}
        if len(base_hashes) != len(base) or len(model_hashes) != len(rows):
            raise ValueError("duplicate DEV audio hash in scored model output")
        if model_hashes != base_hashes:
            raise ValueError(f"{model} did not process the exact same DEV audio set")
        groups = _group_by_speaker(rows)
        if set(groups) != set(base_groups):
            raise ValueError(f"{model} speaker clusters differ from baseline")
        for speaker in base_groups:
            if {x["audio_sha256"] for x in base_groups[speaker]} != {
                x["audio_sha256"] for x in groups[speaker]
            }:
                raise ValueError(f"{model} audio membership differs for an opaque speaker cluster")

        def rate(sampled, grouped):
            errors = units = 0
            for speaker in sampled:
                for row in grouped[speaker]:
                    errors += row["wer_errors"]
                    units += row["wer_units"]
            if units == 0:
                raise ValueError("bootstrap draw has zero WER units")
            return errors / units

        keys = sorted(base_groups)
        rng = random.Random(seed)
        draws = []
        for _ in range(replicates):
            sampled = [rng.choice(keys) for _ in keys]
            draws.append((rate(sampled, base_groups) - rate(sampled, groups)) * 100.0)
        base_errors = sum(row["wer_errors"] for row in base)
        base_units = sum(row["wer_units"] for row in base)
        candidate_errors = sum(row["wer_errors"] for row in rows)
        candidate_units = sum(row["wer_units"] for row in rows)
        if min(base_units, candidate_units) <= 0:
            raise ValueError("scored DEV result has zero reference WER units")
        point = (
            base_errors / base_units - candidate_errors / candidate_units
        ) * 100.0
        ordered = sorted(draws)
        def pct(q: float) -> float:
            position = (len(ordered) - 1) * q
            lo, hi = math.floor(position), math.ceil(position)
            return ordered[lo] if lo == hi else ordered[lo] * (hi - position) + ordered[hi] * (position - lo)
        output[model] = {
            "baseline": baseline,
            "candidate": model,
            "speaker_clusters": len(keys),
            "paired_dev_clips": len(base_hashes),
            "WER_improvement_percentage_points": point,
            "speaker_cluster_bootstrap_improvement_pp_95_ci": [
                pct(0.025), pct(0.975)
            ],
            "method": "paired speaker-HMAC-cluster bootstrap; speaker keys never exported",
        }
    return {"replicates": replicates, "seed": seed, "comparisons": output}


def _set_cpu_threads(threads: int) -> None:
    import torch
    if not 1 <= threads <= 16:
        raise ValueError("CPU thread count must be between 1 and 16")
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def run_benchmark(
    *,
    manifest_path: Path,
    corpus_root: Path,
    library_path: Path,
    models_dir: Path,
    output_dir: Path,
    threads: int = 4,
    offline: bool = False,
    bootstrap_replicates: int = 2000,
    minimum_dev_speakers: int = 10,
) -> dict[str, Any]:
    if not 1 <= threads <= 16:
        raise ValueError("threads must be between 1 and 16")
    if bootstrap_replicates < 1000:
        raise ValueError("at least 1000 speaker-cluster bootstrap replicates are required")
    output_dir = Path(output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("output directory must be empty")

    dev_rows, split_stats = read_speaker_disjoint_manifest(
        manifest_path, corpus_root, minimum_dev_speakers=minimum_dev_speakers
    )
    group_1, group_2, vad = require_pack_paths(models_dir)
    if not library_path.is_file():
        raise FileNotFoundError(library_path)
    asset_manifest = load_asset_checksum_manifest(models_dir, (group_1, group_2, vad))
    _set_cpu_threads(threads)

    output_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix="sovereign-cv28-hindi-"))
    spool_path = work_dir / "hindi-dev-audio.f32"
    try:
        inference_items = _spool_dev_audio(dev_rows, spool_path)
        if len(inference_items) != len(dev_rows):
            raise RuntimeError("DEV audio spool count mismatch")

        scored: dict[str, list[dict[str, Any]]] = {
            "pravega_beam": [],
            "indicconformer_int8_ctc": [],
            "tinyasr_int4": [],
        }
        model_load_seconds: dict[str, Any] = {}

        started = time.perf_counter()
        pravega, _ = load_pravega(LANGUAGE, "beam", threads, offline=offline)
        model_load_seconds["pravega_beam"] = time.perf_counter() - started
        route = {"backend": "pravega", "decoder": "beam", "language": LANGUAGE}
        try:
            for item in inference_items:
                audio = _load_spooled_audio(spool_path, item)
                try:
                    hypothesis, elapsed, _ = transcribe_one(
                        pravega, route, audio, item["audio_seconds"]
                    )
                finally:
                    del audio
                _record(scored, "pravega_beam", item, hypothesis, elapsed)
        finally:
            del pravega

        started = time.perf_counter()
        indic = _load_indicconformer_int8(offline=offline)
        model_load_seconds["indicconformer_int8_ctc"] = time.perf_counter() - started
        try:
            for item in inference_items:
                audio = _load_spooled_audio(spool_path, item)
                try:
                    hypothesis, elapsed = _transcribe_indicconformer_int8(
                        indic, audio, LANGUAGE, "ctc"
                    )
                finally:
                    del audio
                _record(scored, "indicconformer_int8_ctc", item, hypothesis, elapsed)
        finally:
            del indic

        started = time.perf_counter()
        with TinyASRPack(library_path, group_2, vad, threads=threads) as tinyasr:
            if int(tinyasr.lib.sovereign_tinyasr_version()) != TINYASR_API_VERSION:
                raise RuntimeError("TinyASR C API version mismatch")
            if LANGUAGE_CODE not in {x.lower() for x in tinyasr.languages}:
                raise RuntimeError("pinned TinyASR Hindi pack does not declare hi")
            model_load_seconds["tinyasr_int4"] = time.perf_counter() - started
            for item in inference_items:
                audio = _load_spooled_audio(spool_path, item)
                started_decode = time.perf_counter()
                try:
                    hypothesis = tinyasr.transcribe(audio, LANGUAGE_CODE, beam=4)
                    elapsed = time.perf_counter() - started_decode
                finally:
                    del audio
                _record(scored, "tinyasr_int4", item, hypothesis, elapsed)

        metrics = {name: aggregate_model(rows) for name, rows in scored.items()}
        bootstrap = paired_speaker_bootstrap(
            scored, baseline="indicconformer_int8_ctc",
            replicates=bootstrap_replicates, seed=20261230,
        )
        unicode_diagnostics = {
            name: aggregate_unicode_profiles(rows)
            for name, rows in scored.items()
        }
        summary = {
            "status": "completed",
            "protocol": "SOVEREIGN Common Voice 28 Hindi speaker-disjoint DEV comparison",
            "dataset": {
                "id": DATASET_ID,
                "revision": DATASET_REVISION,
                "license": DATASET_LICENSE,
                "language": LANGUAGE,
                "evaluation_split": "speaker-disjoint DEV only",
                "test_tsv_opened": False,
                "test_manifest_opened": False,
                "publisher_test_used_for_training": False,
                "publisher_test_used_for_tuning": False,
                "train_dev_speaker_overlap": split_stats["train_dev_speaker_overlap"],
                "train_speaker_clusters": split_stats["train_speaker_clusters"],
                "dev_speaker_clusters": split_stats["dev_speaker_clusters"],
                "dev_clips": split_stats["dev_rows"],
                "source_audio_exported": False,
                "transcripts_exported": False,
                "hypotheses_exported": False,
                "speaker_identifiers_exported": False,
                "audio_spool_uploaded": False,
                "terms_guardrails": [
                    "CC0-1.0",
                    "Do not attempt to identify contributors",
                    "Do not clone or imitate speaker voices",
                    "Do not re-host or re-share source audio",
                ],
            },
            "models": {
                "pravega_beam": {
                    "repository": "dheeyantra/pravega-streaming-asr-v1",
                    "revision": PRAVEGA_REV,
                    "decoding": "beam+LM",
                },
                "indicconformer_int8_ctc": {
                    "repository": "yashwork-byte/indic-conformer-600m-int8-onnx",
                    "revision": INDICCONFORMER_REV,
                    "decoding": "CTC CPU",
                },
                "tinyasr_int4": {
                    "repository": TINYASR_WEIGHTS_REPO,
                    "revision": TINYASR_WEIGHTS_REVISION,
                    "runtime_commit": TINYASR_RUNTIME_COMMIT,
                    "api_version": TINYASR_API_VERSION,
                    "decoding": "native C API full-context file mode, beam 4",
                    "weights_pack": group_2.name,
                    "weights_sha256": sha256_file(group_2),
                    "weights_bytes": group_2.stat().st_size,
                    "asset_checksum_manifest": asset_manifest,
                },
            },
            "inference": {
                "sample_rate_hz": SAMPLE_RATE,
                "channels": 1,
                "threads": threads,
                "wer_units": "space-delimited words after NFC/casefold/punctuation normalization",
                "cer_units": "Unicode extended grapheme clusters (regex \\X)",
                "uncertainty": "paired speaker-HMAC-cluster bootstrap",
                "audio_decode": "ffmpeg to mono float32 16 kHz",
            },
            "model_load_seconds": model_load_seconds,
            "metrics": metrics,
            "paired_speaker_cluster_bootstrap_vs_indicconformer_ctc": bootstrap,
            "unicode_error_diagnostics": unicode_diagnostics,
            "limitations": [
                "Common Voice is scripted/read speech, not conversational speech.",
                "This is DEV-only model diagnosis; it is not publisher TEST or a final population estimate.",
                "Opaque contributor keys are used only for speaker-disjoint grouping; no attempt is made to identify any person.",
                "All source clips are local; only aggregate numerical output is retained.",
                "TinyASR uses explicit Hindi language selection and full-context file mode, not automatic language identification or streaming.",
                "This comparison does not train or alter any checkpoint.",
            ],
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return summary
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="canonical_manifest.jsonl produced by prepare_common_voice28_hindi.py")
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True,
                        help="compiled libsovereign_tinyasr.so")
    parser.add_argument("--models-dir", type=Path, required=True,
                        help="uncompressed pinned TinyASR assets and asset_checksums.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--minimum-dev-speakers", type=int, default=10)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    result = run_benchmark(
        manifest_path=args.manifest,
        corpus_root=args.corpus_root,
        library_path=args.library,
        models_dir=args.models_dir,
        output_dir=args.out_dir,
        threads=args.threads,
        offline=args.offline,
        bootstrap_replicates=args.bootstrap_replicates,
        minimum_dev_speakers=args.minimum_dev_speakers,
    )
    print(json.dumps({
        "status": result["status"],
        "dataset_id": result["dataset"]["id"],
        "dev_clips": result["dataset"]["dev_clips"],
        "dev_speakers": result["dataset"]["dev_speaker_clusters"],
        "metrics": {
            name: {
                "WER": value["WER"],
                "CER_grapheme": value["CER_grapheme"],
                "latency_seconds_mean": value["latency_seconds_mean"],
                "RTF_mean": value["RTF_mean"],
            }
            for name, value in result["metrics"].items()
        },
        "test_opened": result["dataset"]["test_tsv_opened"],
        "output": str(args.out_dir / "summary.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
