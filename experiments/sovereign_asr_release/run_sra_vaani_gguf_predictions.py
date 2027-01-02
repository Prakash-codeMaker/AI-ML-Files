#!/usr/bin/env python3
"""Run the public Q8_0 SraVaani 1.5 GGUF conversion through pinned transcribe.cpp.

This is an unofficial quantized derivative of ARTPARK-IISc/SraVaani-1.5,
not the official FP16 TorchScript or ONNX checkpoint. Its language hint is
documented as a no-op, so decoding is unrestricted/automatic.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import time
import wave
from pathlib import Path
from typing import Any

MODEL_ID = "V3SPER/sravaani-1.5-gguf"
MODEL_REVISION = "1743db46ad155c009afa3ed26cdbca123df5c869"
SOURCE_MODEL_ID = "ARTPARK-IISc/SraVaani-1.5"
SOURCE_MODEL_REVISION = "5b421b22c0476987a216619b3705981d294826ad"
MODEL_SHA256 = "481eef11594ddc04934834f7609eff35fb297e1575700bb5fb559d4b29bb2fd7"
RUNTIME_REPO = "https://github.com/handy-computer/transcribe.cpp"
RUNTIME_REVISION = "af4ea6d44ebf23ab6b70b6d698b8bb50d2ec3982"
FIELDS = [
    "model", "model_revision", "source_model", "source_model_revision",
    "quantization", "runtime", "runtime_revision", "sample_id", "language",
    "speaker_id", "reference_raw", "hypothesis", "audio_seconds",
    "source_audio_sha256", "source_sample_rate_hz", "audio_preprocessing",
    "latency_seconds", "status", "error",
]


def read_manifest(path: Path, corpus: str) -> list[dict[str, Any]]:
    if corpus == "bhojpuri":
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no}: expected an object")
                if str(row.get("lang") or row.get("language") or "").lower() not in {"bho", "bhojpuri"}:
                    raise ValueError(f"non-Bhojpuri row: {row.get('id')}")
                if str(row.get("split") or "test").lower() != "test":
                    raise ValueError(f"non-test row rejected: {row.get('id')}")
                rows.append({
                    "sample_id": str(row.get("id") or ""),
                    "language": "bho",
                    "speaker_id": str(row.get("speaker_id") or ""),
                    "reference": str(row.get("text") or ""),
                    "audio_path": str(row.get("audio_filepath") or ""),
                    "source_audio_path": str(row.get("source_audio_filepath") or ""),
                    "audio_sha256": str(row.get("audio_sha256") or ""),
                    "source_sample_rate": str(row.get("source_sample_rate") or ""),
                    "audio_preprocessing": str(row.get("audio_preprocessing") or ""),
                    "reference_duration": float(row.get("duration") or 0),
                })
        return rows

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        source = list(csv.DictReader(handle))
    rows = []
    for row in source:
        if row.get("split") != "test":
            raise ValueError(f"non-test row rejected: {row.get('sample_id')}")
        rows.append({
            "sample_id": row.get("sample_id", ""),
            "language": row.get("language", ""),
            "speaker_id": row.get("speaker_id", "unknown"),
            "reference": row.get("reference", ""),
            # The raw dataset WAV stays at audio_path for source-hash checks;
            # the model runner reads only the separate PCM16 inference copy.
            "audio_path": row.get("inference_audio_path") or row.get("audio_path", ""),
            "source_audio_path": row.get("audio_path", ""),
            "audio_sha256": row.get("audio_sha256", ""),
            "source_sample_rate": "",
            "audio_preprocessing": row.get("audio_preprocessing", ""),
            "reference_duration": float(row.get("reference_duration") or 0.0),
        })
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", choices=("bhojpuri", "fleurs"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--cli", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all manifest rows")
    parser.add_argument("--max-per-language", type=int, default=0, help="FLEURS smoke cap applied independently to each language")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    if args.max_samples < 0 or args.max_per_language < 0 or args.threads < 1:
        raise ValueError("sample caps must be >= 0 and threads must be >= 1")
    if args.max_samples and args.max_per_language:
        raise ValueError("use only one sample cap")
    if args.max_per_language and args.corpus != "fleurs":
        raise ValueError("--max-per-language is only supported for FLEURS")
    root = args.root.resolve()
    model = args.model.resolve()
    cli = args.cli.resolve()
    if not model.is_file() or sha256_file(model) != MODEL_SHA256:
        raise ValueError("GGUF missing or SHA-256 mismatch; refusing inference")
    if not cli.is_file():
        raise FileNotFoundError(cli)

    rows = read_manifest(args.manifest.resolve(), args.corpus)
    if not rows:
        raise ValueError("empty manifest")
    if args.corpus == "fleurs":
        expected_langs = {"as", "bn", "gu", "hi"}
        if len(rows) != 200 or {r["language"] for r in rows} != expected_langs:
            raise ValueError("FLEURS manifest must contain exactly 200 held-out rows across as/bn/gu/hi")
    seen = set()
    for row in rows:
        sid = row["sample_id"]
        if not sid or sid in seen:
            raise ValueError(f"missing or duplicate sample_id: {sid!r}")
        seen.add(sid)
        if not row["reference"].strip():
            raise ValueError(f"empty reference for {sid}")
        if args.corpus == "bhojpuri" and not row["speaker_id"]:
            raise ValueError(f"missing speaker_id for {sid}")
        relative = Path(row["audio_path"])
        wav = (root / relative).resolve()
        if root not in wav.parents or not wav.is_file():
            raise ValueError(f"missing or unsafe inference audio path for {sid}: {wav}")

        # The original Bhojpuri sample ID is the SHA-256 prefix of the raw
        # dataset WAV. Keep that original separately from the 16 kHz mono
        # PCM inference copy required by transcribe.cpp.
        if args.corpus == "bhojpuri":
            source_relative = Path(row.get("source_audio_path") or "")
            if not row.get("source_audio_path") or source_relative.is_absolute() or ".." in source_relative.parts:
                raise ValueError(f"missing or unsafe original source WAV path for {sid}")
            source_wav = (root / source_relative).resolve()
            if root not in source_wav.parents or not source_wav.is_file():
                raise ValueError(f"missing or unsafe original source WAV for {sid}: {source_wav}")
            original_digest = sha256_file(source_wav)
            expected_digest = str(row.get("audio_sha256") or "")
            if not expected_digest or original_digest != expected_digest:
                raise ValueError(f"original source WAV SHA-256 mismatch for {sid}")
            if not sid.endswith(original_digest[:20]):
                raise ValueError(f"original source audio hash / sample ID mismatch: {sid}")
            with wave.open(str(source_wav), "rb") as source_audio:
                if source_audio.getnframes() <= 0 or source_audio.getframerate() <= 0:
                    raise ValueError(f"invalid original source WAV header for {sid}")
                source_duration = source_audio.getnframes() / source_audio.getframerate()
                row["__source_sample_rate"] = source_audio.getframerate()
            expected_source_duration = float(row.get("reference_duration") or 0)
            if expected_source_duration <= 0 or abs(source_duration - expected_source_duration) > max(0.25, expected_source_duration * 0.01):
                raise ValueError(f"original source WAV duration mismatch for {sid}")
            row["__source_audio_sha256"] = original_digest
            row["__audio_preprocessing"] = row.get("audio_preprocessing") or ""

        elif args.corpus == "fleurs":
            source_relative = Path(row.get("source_audio_path") or "")
            if not row.get("source_audio_path") or source_relative.is_absolute() or ".." in source_relative.parts:
                raise ValueError(f"missing or unsafe original FLEURS source path for {sid}")
            source_wav = (root / source_relative).resolve()
            if root not in source_wav.parents or not source_wav.is_file():
                raise ValueError(f"missing or unsafe original FLEURS source audio for {sid}: {source_wav}")
            original_digest = sha256_file(source_wav)
            expected_digest = str(row.get("audio_sha256") or "")
            if not expected_digest or original_digest != expected_digest:
                raise ValueError(f"original FLEURS source SHA-256 mismatch for {sid}")
            import soundfile as sf
            source_info = sf.info(str(source_wav))
            if source_info.frames <= 0 or source_info.samplerate <= 0 or source_info.channels <= 0:
                raise ValueError(f"invalid original FLEURS source audio metadata for {sid}")
            source_duration = float(source_info.duration)
            expected_source_duration = float(row.get("reference_duration") or 0.0)
            if expected_source_duration <= 0 or abs(source_duration - expected_source_duration) > max(0.25, expected_source_duration * 0.01):
                raise ValueError(f"original FLEURS source duration mismatch for {sid}")
            row["__source_audio_sha256"] = original_digest
            row["__source_sample_rate"] = int(source_info.samplerate)
            row["__audio_preprocessing"] = row.get("audio_preprocessing") or ""

        with wave.open(str(wav), "rb") as audio:
            if (
                audio.getnframes() <= 0
                or audio.getframerate() != 16000
                or audio.getnchannels() != 1
                or audio.getsampwidth() != 2
                or audio.getcomptype() != "NONE"
            ):
                raise ValueError(f"inference WAV must be 16 kHz mono PCM S16LE for {sid}")
            row["__audio_seconds"] = audio.getnframes() / audio.getframerate()
            row["__wav"] = str(wav)
        expected_duration = float(row.get("reference_duration") or row["__audio_seconds"])
        if abs(row["__audio_seconds"] - expected_duration) > max(0.25, expected_duration * 0.01):
            raise ValueError(f"inference WAV duration mismatch for {sid}")

    if args.max_per_language:
        requested = []
        for language in sorted({r["language"] for r in rows}):
            requested.extend([r for r in rows if r["language"] == language][:args.max_per_language])
    else:
        requested = rows[:args.max_samples] if args.max_samples else rows
    by_path = {Path(r["__wav"]).resolve(): r for r in requested}
    if len(by_path) != len(requested):
        raise ValueError("two manifest rows resolve to the same audio path")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    file_list = args.output.with_suffix(".wav-list.txt")
    file_list.write_text("".join(r["__wav"] + "\n" for r in requested), encoding="utf-8")

    command = [
        str(cli), "--model", str(model), "--backend", "cpu",
        "--threads", str(args.threads), "--timestamps", "none",
        "--batch", str(file_list), "--batch-jsonl", "--batch-size", "1",
    ]
    started = time.time()
    proc = subprocess.run(command, capture_output=True, text=True, check=False)
    elapsed = time.time() - started
    file_list.unlink(missing_ok=True)
    if proc.stderr:
        print(proc.stderr[-12000:])
    if proc.returncode != 0:
        raise RuntimeError(f"transcribe-cli exited {proc.returncode}: {proc.stderr[-3000:]}")

    results: dict[Path, dict[str, Any]] = {}
    for line_no, line in enumerate(proc.stdout.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            raise RuntimeError(f"non-JSON stdout from transcribe-cli at line {line_no}: {line[:300]}")
        if item.get("type") == "batch_header":
            continue
        if not item.get("file"):
            raise RuntimeError(f"transcribe-cli JSONL row missing file: {item}")
        wav = Path(item["file"]).resolve()
        if wav not in by_path:
            raise RuntimeError(f"unexpected audio path in CLI output: {wav}")
        if wav in results:
            raise RuntimeError(f"duplicate CLI output for {wav}")
        results[wav] = item

    missing = set(by_path) - set(results)
    if missing:
        raise RuntimeError(f"transcribe-cli omitted {len(missing)} utterances; first={next(iter(missing))}")

    out_rows = []
    errors = []
    for row in requested:
        item = results[Path(row["__wav"]).resolve()]
        hyp = " ".join(str(item.get("text") or "").split())
        err = str(item.get("error") or "")
        status = "ok" if hyp and not err else "error"
        if status != "ok":
            errors.append({"sample_id": row["sample_id"], "error": err or "empty hypothesis"})
        total_ms = sum(float(item.get(k) or 0.0) for k in ("mel_ms", "encode_ms", "decode_ms"))
        out_rows.append({
            "model": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "source_model": SOURCE_MODEL_ID,
            "source_model_revision": SOURCE_MODEL_REVISION,
            "quantization": "Q8_0",
            "runtime": "transcribe.cpp",
            "runtime_revision": RUNTIME_REVISION,
            "sample_id": row["sample_id"],
            "language": row["language"],
            "speaker_id": row["speaker_id"],
            "reference_raw": row["reference"],
            "hypothesis": hyp,
            "audio_seconds": f"{row['__audio_seconds']:.4f}",
            "source_audio_sha256": row.get("__source_audio_sha256", ""),
            "source_sample_rate_hz": row.get("__source_sample_rate", ""),
            "audio_preprocessing": row.get("__audio_preprocessing", ""),
            "latency_seconds": f"{total_ms / 1000.0:.4f}",
            "status": status,
            "error": err or ("empty hypothesis" if not hyp else ""),
        })

    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)

    metadata = {
        "status": "PREDICTIONS_COMPLETED" if not errors else "PREDICTIONS_WITH_ERRORS",
        "corpus": args.corpus,
        "requested_rows": len(requested),
        "predictions_ok": len(out_rows) - len(errors),
        "prediction_errors": errors,
        "wall_seconds_including_model_load": round(elapsed, 3),
        "sum_model_reported_audio_compute_seconds": round(sum(float(r["latency_seconds"]) for r in out_rows), 3),
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_sha256": MODEL_SHA256,
        "source_model": SOURCE_MODEL_ID,
        "source_model_revision": SOURCE_MODEL_REVISION,
        "quantization": "Q8_0",
        "language_restriction": "not implemented in this unofficial GGUF conversion; automatic/unrestricted decoding",
        "runtime": RUNTIME_REPO,
        "runtime_revision": RUNTIME_REVISION,
        "command": command,
        "audio_included_in_output": False,
        "audio_preprocessing_policy": "Original source bytes are preserved and SHA-256 checked against the manifest; a separate ffmpeg-resampled mono 16 kHz PCM S16LE copy is used for transcribe.cpp inference.",
    }
    args.output.with_suffix(".metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    if errors:
        raise RuntimeError(f"{len(errors)} inference rows failed; see {args.output.with_suffix('.metadata.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
