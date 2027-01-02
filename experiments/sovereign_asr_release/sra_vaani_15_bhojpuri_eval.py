#!/usr/bin/env python3
"""Evaluate SraVaani 1.5 on the frozen SOVEREIGN Bhojpuri held-out test split.

Inference is CPU-only by default. It requires the operator to have accepted
the gated model conditions and reviewed the model's custom remote Python code.
No test audio or reference transcript is uploaded to a hosted API.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import time
import wave
from pathlib import Path
from typing import Any

MODEL_ID = "ARTPARK-IISc/SraVaani-1.5"
MODEL_KEY = "sravaani-1.5"
LANGUAGE_NAME = "bhojpuri"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def append_csv(path: Path, row: dict[str, Any], fields: list[str]) -> None:
    new_file = not path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fields})
        handle.flush()
        os.fsync(handle.fileno())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="Corpus root containing audio/ and the split manifests.")
    parser.add_argument("--test-manifest", type=Path, required=True,
                        help="Frozen test.jsonl; no train/dev rows are accepted.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Optional smoke-test cap; 0 means the complete test split.")
    parser.add_argument("--model-revision", default="main",
                        help="Hub revision to resolve once; resolved commit SHA is recorded.")
    parser.add_argument("--language", default=LANGUAGE_NAME,
                        help="SraVaani language restriction; Bhojpuri by default.")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Explicit acknowledgement that CPU inference can be slow.")
    parser.add_argument("--acknowledge-gated-model-access", action="store_true",
                        help="Confirms the operator accepted SraVaani 1.5 conditions on Hugging Face.")
    parser.add_argument("--acknowledge-model-code", action="store_true",
                        help="Confirms the operator reviewed and trusts the model repo's custom Python code.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Verify manifest, speaker split, WAV headers and hashes without downloading/loading the model.")
    return parser.parse_args()


def validate_rows(root: Path, manifest: Path, max_samples: int = 0) -> tuple[list[dict[str, Any]], float]:
    rows = read_jsonl(manifest)
    if not rows:
        raise ValueError("test manifest is empty")
    if max_samples < 0:
        raise ValueError("--max-samples must be >= 0")
    if max_samples:
        rows = rows[:max_samples]

    ids = [str(row.get("id") or "") for row in rows]
    if any(not sid for sid in ids) or len(ids) != len(set(ids)):
        raise ValueError("sample IDs must be non-empty and unique")
    speakers = [str(row.get("speaker_id") or "") for row in rows]
    if any(not s for s in speakers):
        raise ValueError("every test row must have a speaker_id")
    if len(speakers) < 2:
        raise ValueError("at least two test speakers are required")
    if any(not str(row.get("text") or "").strip() for row in rows):
        raise ValueError("test references must be non-empty")
    for row in rows:
        lang = str(row.get("lang") or row.get("language") or "").lower()
        if lang not in {"bho", "bhojpuri"}:
            raise ValueError(f"unexpected language for {row.get('id')}: {lang}")
        if str(row.get("split") or "test").lower() != "test":
            raise ValueError(f"non-test row rejected: {row.get('id')}")

    # Ensure no speaker appears in another supplied split file, when present.
    split_dir = manifest.parent
    for other_name in ("train.jsonl", "dev.jsonl"):
        other_path = split_dir / other_name
        if other_path.is_file():
            other_speakers = {
                str(row.get("speaker_id") or "")
                for row in read_jsonl(other_path)
            }
            overlap = set(speakers) & other_speakers
            if overlap:
                raise ValueError(f"speaker overlap with {other_name}: {sorted(overlap)[:5]}")

    total_seconds = 0.0
    root = root.resolve()
    for row in rows:
        sid = str(row["id"])
        wav_path = (root / str(row["audio_filepath"])).resolve()
        if root not in wav_path.parents or not wav_path.is_file():
            raise ValueError(f"missing or unsafe WAV path for {sid}: {wav_path}")
        digest = sha256_file(wav_path)
        if not sid.endswith(digest[:20]):
            raise ValueError(f"sample ID/audio hash mismatch: {sid}")
        with wave.open(str(wav_path), "rb") as audio:
            if audio.getnframes() <= 0 or audio.getframerate() <= 0:
                raise ValueError(f"invalid WAV header: {sid}")
            duration = audio.getnframes() / audio.getframerate()
        expected_duration = float(row.get("duration") or duration)
        if abs(duration - expected_duration) > max(0.25, duration * 0.01):
            raise ValueError(f"WAV duration differs from manifest for {sid}")
        row["__audio_path"] = str(wav_path)
        row["__duration"] = duration
        total_seconds += duration
    return rows, total_seconds


def extract_text(value: Any) -> str:
    text = value if isinstance(value, str) else getattr(value, "text", "")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("SraVaani returned an empty or unrecognised hypothesis.")
    return " ".join(text.split())


def main() -> int:
    args = parse_args()
    root = args.root.expanduser().resolve()
    manifest = args.test_manifest.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    try:
        rows, audio_seconds = validate_rows(root, manifest, args.max_samples)
        print(
            f"Validated {len(rows)} Bhojpuri test clips from "
            f"{len({str(r['speaker_id']) for r in rows})} speakers; "
            f"{audio_seconds / 3600:.3f} audio hours.",
            flush=True,
        )
        if args.dry_run:
            print("DRY RUN: no model download, remote code import, or inference.")
            return 0
        if not args.acknowledge_gated_model_access:
            raise RuntimeError(
                "Accept the gated model conditions first: "
                "https://huggingface.co/ARTPARK-IISc/SraVaani-1.5"
            )
        if not args.acknowledge_model_code:
            raise RuntimeError(
                "Review the model repository's custom Python code, then pass "
                "--acknowledge-model-code. Loading uses trust_remote_code=True."
            )
        if not args.allow_cpu:
            raise RuntimeError("Pass --allow-cpu to explicitly authorize CPU inference.")
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        if not token:
            raise RuntimeError("Set HF_TOKEN as a protected environment secret; never commit it.")

        import torch
        from huggingface_hub import HfApi
        from transformers import AutoModel

        # Fixed CPU device: this workflow never silently provisions GPU compute.
        device = "cpu"
        info = HfApi(token=token).model_info(MODEL_ID, revision=args.model_revision)
        revision = info.sha
        model = AutoModel.from_pretrained(
            MODEL_ID,
            revision=revision,
            trust_remote_code=True,
            token=token,
        ).to(device).eval()

        config = {
            "model_id": MODEL_ID,
            "model_revision": revision,
            "model_key": MODEL_KEY,
            "device": device,
            "torch_version": torch.__version__,
            "language_restriction": args.language,
            "dataset": "ai4bharat/Rural_Women_ASR_v2",
            "split": "test",
            "sample_count": len(rows),
            "speaker_count": len({str(r["speaker_id"]) for r in rows}),
            "audio_seconds": audio_seconds,
            "normalization": "same strict Bhojpuri baseline scoring normalization; angle-tag removal only",
            "audio_uploaded": False,
            "automatic_training_or_tuning": False,
        }
        (output / "decode_config.json").write_text(
            json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        pred_path = output / "predictions.csv"
        metric_path = output / "per_sample_metrics.csv"
        pred_fields = [
            "model", "model_revision", "sample_id", "speaker_id",
            "reference_raw", "hypothesis", "audio_seconds", "latency_seconds", "status", "error",
        ]
        metric_fields = [
            "sample_id", "speaker_id", "scorable", "reference_words",
            "word_edits", "wer", "reference_graphemes", "char_edits", "cer",
            "hypothesis_words_on_empty_reference", "hypothesis_graphemes_on_empty_reference",
        ]
        already_done: set[str] = set()
        if pred_path.exists():
            with pred_path.open("r", encoding="utf-8-sig", newline="") as h:
                already_done = {r["sample_id"] for r in csv.DictReader(h) if r.get("status") == "ok"}

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from run_bhojpuri_open_baseline import score, speaker_cluster_bootstrap_ci

        latency_total = 0.0
        errors = 0
        pending = [r for r in rows if str(r["id"]) not in already_done]
        for index, row in enumerate(pending, 1):
            sid = str(row["id"])
            started = time.perf_counter()
            try:
                hypotheses = model.transcribe(
                    [row["__audio_path"]],
                    return_hypotheses=True,
                    languages=[args.language],
                )
                if not hypotheses:
                    raise ValueError("SraVaani returned no hypotheses.")
                hypothesis = extract_text(hypotheses[0])
                status, error_text = "ok", ""
                metric = score(str(row["text"]), hypothesis)
            except Exception as exc:
                hypothesis = ""
                status = "error"
                error_text = f"{type(exc).__name__}: {exc}"
                errors += 1
                metric = None
            latency = time.perf_counter() - started
            latency_total += latency
            append_csv(pred_path, {
                "model": MODEL_ID, "model_revision": revision, "sample_id": sid,
                "speaker_id": row["speaker_id"], "reference_raw": row["text"],
                "hypothesis": hypothesis, "audio_seconds": f"{row['__duration']:.4f}",
                "latency_seconds": f"{latency:.4f}", "status": status, "error": error_text,
            }, pred_fields)
            if metric is not None:
                append_csv(metric_path, {"sample_id": sid, "speaker_id": row["speaker_id"], **metric}, metric_fields)
            print(f"[{index}/{len(pending)}] {sid}: {status}; {latency:.2f}s", flush=True)

        predictions = []
        with pred_path.open("r", encoding="utf-8-sig", newline="") as h:
            predictions = list(csv.DictReader(h))
        metrics = []
        with metric_path.open("r", encoding="utf-8-sig", newline="") as h:
            metrics = list(csv.DictReader(h))
        scorable = [r for r in metrics if r["scorable"].lower() == "true"]
        if not scorable:
            raise RuntimeError("No scorable rows were generated.")
        ref_words = sum(int(r["reference_words"]) for r in scorable)
        word_edits = sum(int(r["word_edits"]) for r in scorable)
        ref_chars = sum(int(r["reference_graphemes"]) for r in scorable)
        char_edits = sum(int(r["char_edits"]) for r in scorable)
        metric_rows = []
        for row in scorable:
            metric_rows.append({
                "speaker_id": row["speaker_id"],
                "scorable": True,
                "reference_words": int(row["reference_words"]),
                "word_edits": int(row["word_edits"]),
                "wer": float(row["wer"]),
                "reference_graphemes": int(row["reference_graphemes"]),
                "char_edits": int(row["char_edits"]),
                "cer": float(row["cer"]),
            })
        bootstrap = speaker_cluster_bootstrap_ci(metric_rows)
        summary = {
            "status": "COMPLETED" if errors == 0 else "COMPLETED_WITH_ERRORS",
            "model": MODEL_ID,
            "model_revision": revision,
            "language_restriction": args.language,
            "device": device,
            "samples_requested": len(rows),
            "predictions_ok": sum(r["status"] == "ok" for r in predictions),
            "scorable_samples": len(scorable),
            "failed_samples": errors,
            "speakers": len({str(r["speaker_id"]) for r in rows}),
            "audio_hours": audio_seconds / 3600,
            "wer_micro": word_edits / ref_words if ref_words else None,
            "wer_macro": statistics.mean(float(r["wer"]) for r in scorable),
            "cer_micro": char_edits / ref_chars if ref_chars else None,
            "cer_macro": statistics.mean(float(r["cer"]) for r in scorable),
            "reference_words": ref_words,
            "word_edits": word_edits,
            "reference_graphemes": ref_chars,
            "char_edits": char_edits,
            "speaker_cluster_bootstrap_95_ci": bootstrap,
            "latency_seconds_total_this_invocation": latency_total,
            "interpretation": "Same-audio comparison against the frozen OpenVoiceOS Whisper-small baseline; not a SOVEREIGN-trained model result.",
            "caveats": [
                "The held-out test set has previously been opened for the historical Whisper-small baseline.",
                "No test examples were used for training, tuning or model selection in this run.",
                "WER/CER use the same scoring code as the historical Whisper-small baseline; angle-bracket annotation tags only are removed.",
                "SraVaani uses Bhojpuri-restricted decoding; its code-switch output format may differ from the source transcript convention.",
                "Published aggregate scores from other datasets are not directly comparable to this result.",
            ],
        }
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return 0 if errors == 0 else 1
    except Exception as exc:
        print(f"SRAVAANI 1.5 EVALUATION FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
