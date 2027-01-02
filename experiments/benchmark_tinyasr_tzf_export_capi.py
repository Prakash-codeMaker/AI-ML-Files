#!/usr/bin/env python3
"""Compare exported TinyASR TZF7 CPU packs against the pinned upstream INT4 pack.

Uses the same FLEURS DEV clips for all packs and emits aggregate-only metrics.
Never reads publisher TEST and never writes hypotheses or transcripts.
"""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import unicodedata

import numpy as np
import soundfile as sf


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize(text: str) -> str:
    value = unicodedata.normalize("NFC", str(text or "")).casefold()
    chars = []
    for char in value:
        category = unicodedata.category(char)
        chars.append(char if category[0] in {"L", "N", "M"} or char.isspace() else " ")
    return " ".join("".join(chars).split())


def edit_distance(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (x != y),
            ))
        previous = current
    return previous[-1]


def aggregate(rows):
    by_language = {}
    all_word_errors = all_words = all_char_errors = all_chars = 0
    elapsed = audio_seconds = 0.0
    for language, reference, hypothesis, duration, latency in rows:
        ref = normalize(reference)
        hyp = normalize(hypothesis)
        ref_words, hyp_words = ref.split(), hyp.split()
        word_errors = edit_distance(ref_words, hyp_words)
        char_errors = edit_distance(ref, hyp)
        item = by_language.setdefault(language, {
            "examples": 0, "word_errors": 0, "reference_words": 0,
            "char_errors": 0, "reference_characters": 0,
            "latency_seconds": 0.0, "audio_seconds": 0.0,
        })
        item["examples"] += 1
        item["word_errors"] += word_errors
        item["reference_words"] += len(ref_words)
        item["char_errors"] += char_errors
        item["reference_characters"] += len(ref)
        item["latency_seconds"] += latency
        item["audio_seconds"] += duration
        all_word_errors += word_errors
        all_words += len(ref_words)
        all_char_errors += char_errors
        all_chars += len(ref)
        elapsed += latency
        audio_seconds += duration
    for item in by_language.values():
        item["wer"] = item["word_errors"] / max(1, item["reference_words"])
        item["cer"] = item["char_errors"] / max(1, item["reference_characters"])
        item["mean_latency_seconds"] = item["latency_seconds"] / max(1, item["examples"])
        item["real_time_factor"] = item["latency_seconds"] / max(1e-9, item["audio_seconds"])
        del item["latency_seconds"]
        del item["audio_seconds"]
    return {
        "examples": len(rows),
        "macro_wer": float(np.mean([x["wer"] for x in by_language.values()])),
        "macro_cer": float(np.mean([x["cer"] for x in by_language.values()])),
        "micro_wer": all_word_errors / max(1, all_words),
        "micro_cer": all_char_errors / max(1, all_chars),
        "mean_latency_seconds": elapsed / max(1, len(rows)),
        "real_time_factor": elapsed / max(1e-9, audio_seconds),
        "total_audio_seconds": audio_seconds,
        "total_inference_seconds": elapsed,
        "languages": by_language,
    }


def ensure_plain(source: Path, destination: Path) -> Path:
    if destination.is_file() and destination.stat().st_size:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix == ".gz":
        with gzip.open(source, "rb") as inp, destination.open("wb") as out:
            shutil.copyfileobj(inp, out, length=1024 * 1024)
    else:
        shutil.copy2(source, destination)
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"Failed to prepare model asset {source}")
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--int8-model", type=Path, required=True)
    parser.add_argument("--int4-model", type=Path, required=True)
    parser.add_argument("--adapted-int8-model", type=Path)
    parser.add_argument("--adapted-int4-model", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips-per-language", type=int, default=30)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--beam", type=int, default=4)
    args = parser.parse_args()

    native_root = args.native_root.resolve()
    sys.path.insert(0, str(native_root))
    from sovereign_fast.tinyasr_capi import TinyASRPack

    models_dir = native_root / "models"
    library = native_root / "lib" / "libsovereign_tinyasr.so"
    vad = ensure_plain(models_dir / "silero_vad.onnx.gz", models_dir / "silero_vad.onnx")
    baseline = ensure_plain(
        models_dir / "gu-bn-pa-si-or-as.tzf.gz",
        models_dir / "gu-bn-pa-si-or-as-baseline.tzf",
    )
    packs = {
        "upstream_int4": baseline,
        "exported_int8": args.int8_model.resolve(),
        "exported_int4": args.int4_model.resolve(),
    }
    if bool(args.adapted_int8_model) != bool(args.adapted_int4_model):
        raise ValueError("Provide both --adapted-int8-model and --adapted-int4-model together")
    if args.adapted_int8_model and args.adapted_int4_model:
        packs["adapted_int8"] = args.adapted_int8_model.resolve()
        packs["adapted_int4"] = args.adapted_int4_model.resolve()
    for path in packs.values():
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)

    validation_dir = args.validation_dir.resolve()
    manifest_paths = {
        language: validation_dir / "manifests" / "validation" / f"{language}.jsonl"
        for language in ("as", "bn", "or")
    }
    samples = {}
    for language, path in manifest_paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            audio_path = Path(row["audio_filepath"]).resolve()
            if not audio_path.is_file():
                raise FileNotFoundError(audio_path)
            rows.append({"audio_path": audio_path, "text": row["text"], "duration": float(row["duration"])})
        if len(rows) < args.clips_per_language:
            raise ValueError(f"{language}: need {args.clips_per_language} DEV rows, found {len(rows)}")
        samples[language] = rows[:args.clips_per_language]

    results = {}
    for pack_name, model_path in packs.items():
        pack_rows = []
        with TinyASRPack(library, model_path, vad, threads=args.threads) as pack:
            available = {language.lower() for language in pack.languages}
            if not {"as", "bn", "or"}.issubset(available):
                raise RuntimeError(f"{pack_name} lacks target languages: {available}")
            for language, rows in samples.items():
                for row in rows:
                    audio, sample_rate = sf.read(row["audio_path"], dtype="float32", always_2d=False)
                    if sample_rate != 16000:
                        raise ValueError(f"Expected 16 kHz FLEURS audio: {row['audio_path']}")
                    if audio.ndim == 2:
                        audio = audio.mean(axis=1)
                    audio = np.ascontiguousarray(audio, dtype=np.float32)
                    start = time.perf_counter()
                    hypothesis = pack.transcribe(audio, language, beam=args.beam, chunk_samples=80000)
                    latency = time.perf_counter() - start
                    pack_rows.append((language, row["text"], hypothesis, row["duration"], latency))
        metrics = aggregate(pack_rows)
        results[pack_name] = {
            "model_path": model_path.name,
            "model_bytes": model_path.stat().st_size,
            "model_sha256": sha256(model_path),
            "beam": args.beam,
            "threads": args.threads,
            **metrics,
        }
        print(json.dumps({
            "pack": pack_name,
            "macro_wer": metrics["macro_wer"],
            "macro_cer": metrics["macro_cer"],
            "mean_latency_seconds": metrics["mean_latency_seconds"],
            "real_time_factor": metrics["real_time_factor"],
            "model_bytes": model_path.stat().st_size,
        }, indent=2), flush=True)

    baseline_wer = results["upstream_int4"]["macro_wer"]
    baseline_cer = results["upstream_int4"]["macro_cer"]
    summary = {
        "status": "completed",
        "dataset": "google/fleurs",
        "split": "validation",
        "languages": ["as", "bn", "or"],
        "clips_per_language": args.clips_per_language,
        "publisher_test_split_accessed": False,
        "evaluation": "Same held-out FLEURS validation audio for each TZF7 pack; native TinyASR CPU C API; beam search.",
        "models": results,
        "candidate_minus_upstream_int4": {
            name: {
                "macro_wer_delta": results[name]["macro_wer"] - baseline_wer,
                "macro_cer_delta": results[name]["macro_cer"] - baseline_cer,
                "latency_ratio_vs_upstream": results[name]["mean_latency_seconds"] / max(1e-9, results["upstream_int4"]["mean_latency_seconds"]),
            }
            for name in (name for name in results if name != "upstream_int4")
        },
        "promotion_eligible": False,
        "interpretation": "Quantization/export feasibility and same-clip CPU comparison only; no universal superiority or release promotion claim.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": summary["status"],
        "publisher_test_split_accessed": False,
        "candidate_minus_upstream_int4": summary["candidate_minus_upstream_int4"],
        "output": str(args.output),
    }, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
