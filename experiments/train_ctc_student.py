#!/usr/bin/env python3
"""Small, reproducible Hugging Face CTC student baseline for SOVEREIGN.

Training targets may be ground truth or abstention-filtered teacher-consensus
sequences from distillation_data.py. A separate DEV manifest is mandatory.
TEST is never accepted by this script.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCTC, AutoProcessor

from ctc_distillation import weighted_ctc_loss
from teacher_complementarity import score


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no}: expected object")
                rows.append(row)
    return rows


def validate_split(rows: list[dict[str, Any]], expected_split: str, require_target: bool) -> None:
    if not rows:
        raise ValueError(f"{expected_split} manifest is empty")
    seen_audio: set[str] = set()
    for i, row in enumerate(rows, 1):
        if row.get("split") != expected_split:
            raise ValueError(f"{expected_split} manifest row {i} has split={row.get('split')!r}")
        for field in ("audio_sha256", "audio_path", "language", "speaker_hmac", "license",
                      "license_source", "dataset_id", "dataset_revision"):
            if not str(row.get(field) or "").strip():
                raise ValueError(f"{expected_split} manifest row {i} is missing {field}")
        speaker = str(row["speaker_hmac"]).lower()
        if len(speaker) != 64 or any(c not in "0123456789abcdef" for c in speaker):
            raise ValueError(f"{expected_split} manifest row {i} speaker_hmac is not HMAC-SHA256 hex")
        digest = str(row["audio_sha256"])
        if digest in seen_audio:
            raise ValueError(f"duplicate audio hash in {expected_split} manifest: {digest}")
        seen_audio.add(digest)
        target = row.get("target_text") if require_target else row.get("transcript")
        if not str(target or "").strip():
            raise ValueError(f"{expected_split} manifest row {i} has an empty target")
        if not Path(row["audio_path"]).is_file():
            raise FileNotFoundError(f"audio file missing in {expected_split} manifest row {i}: {row['audio_path']}")


def load_audio(path: str, sample_rate: int) -> np.ndarray:
    audio, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Audio is empty or non-finite: {path}")
    mono = np.ascontiguousarray(audio.mean(axis=1), dtype=np.float32)
    if int(source_rate) != sample_rate:
        divisor = math.gcd(int(source_rate), sample_rate)
        mono = resample_poly(mono, sample_rate // divisor, int(source_rate) // divisor).astype(np.float32)
    return mono


class AudioTextDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], processor, sample_rate: int, train: bool, uniform_weights: bool = False):
        self.rows, self.processor, self.sample_rate, self.train = rows, processor, sample_rate, train
        self.uniform_weights = uniform_weights

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        audio = load_audio(row["audio_path"], self.sample_rate)
        encoded = self.processor.feature_extractor(
            audio, sampling_rate=self.sample_rate, return_attention_mask=False, return_tensors="pt"
        )
        values = encoded.input_values.squeeze(0)
        target = row["target_text"] if self.train else row["transcript"]
        token_ids = self.processor.tokenizer(str(target), add_special_tokens=False).input_ids
        if not token_ids:
            raise ValueError(f"Tokenizer produced an empty CTC target for audio {row['audio_sha256']}")
        weight = float(row.get("target_confidence", 1.0)) if self.train and not self.uniform_weights else 1.0
        weight = min(1.0, max(0.1, weight))
        return {"input_values": values, "labels": token_ids, "sample_weight": weight,
                "audio_sha256": row["audio_sha256"], "reference": str(target)}


class CTCBatchCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, items):
        padded = self.processor.feature_extractor.pad(
            [{"input_values": item["input_values"]} for item in items],
            padding=True, return_attention_mask=True, return_tensors="pt"
        )
        max_length = max(len(item["labels"]) for item in items)
        blank_id = self.processor.tokenizer.pad_token_id
        if blank_id is None:
            raise ValueError("CTC tokenizer must define pad_token_id as the blank token")
        labels = torch.full((len(items), max_length), -100, dtype=torch.long)
        for i, item in enumerate(items):
            labels[i, :len(item["labels"])] = torch.tensor(item["labels"], dtype=torch.long)
        return {"input_values": padded.input_values, "attention_mask": padded.get("attention_mask"),
                "labels": labels, "target_lengths": torch.tensor([len(x["labels"]) for x in items]),
                "sample_weights": torch.tensor([x["sample_weight"] for x in items], dtype=torch.float32)}


def output_lengths(model, attention_mask: torch.Tensor, logits_frames: int) -> torch.Tensor:
    if hasattr(model, "_get_feat_extract_output_lengths"):
        lengths = model._get_feat_extract_output_lengths(attention_mask.sum(-1)).to(torch.long)
    else:
        raise RuntimeError("Selected AutoModelForCTC has no _get_feat_extract_output_lengths; refusing unsafe CTC lengths")
    return lengths.clamp(min=1, max=logits_frames)


@torch.inference_mode()
def evaluate(model, processor, rows, device, sample_rate):
    model.eval()
    total_we = total_rw = total_ce = total_rc = 0
    per_language: dict[str, dict[str, int]] = {}
    for row in rows:
        audio = load_audio(row["audio_path"], sample_rate)
        encoded = processor.feature_extractor(audio, sampling_rate=sample_rate,
                                              return_attention_mask=True, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in encoded.items() if k in {"input_values", "attention_mask"}}
        logits = model(**inputs).logits
        mask = inputs.get("attention_mask")
        if mask is None:
            raise RuntimeError("DEV evaluation requires an attention mask to compute valid CTC frames")
        length = int(output_lengths(model, mask, logits.shape[1])[0].item())
        token_ids = logits[0, :length].argmax(-1).detach().cpu().tolist()
        hypothesis = processor.tokenizer.decode(token_ids, skip_special_tokens=True)
        metrics = score(row["transcript"], hypothesis)
        total_we += metrics["we"]; total_rw += metrics["rw"]
        total_ce += metrics["ce"]; total_rc += metrics["rc"]
        agg = per_language.setdefault(row["language"], {"we": 0, "rw": 0, "ce": 0, "rc": 0, "clips": 0})
        agg["we"] += metrics["we"]; agg["rw"] += metrics["rw"]
        agg["ce"] += metrics["ce"]; agg["rc"] += metrics["rc"]; agg["clips"] += 1
    details = {lang: {"clips": x["clips"], "WER": 100*x["we"]/max(1,x["rw"]),
                      "CER": 100*x["ce"]/max(1,x["rc"])} for lang,x in per_language.items()}
    return {"clips": len(rows), "micro_WER_percent": 100*total_we/max(1,total_rw),
            "micro_CER_percent": 100*total_ce/max(1,total_rc), "per_language": details}


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a reproducible sequence-distilled CTC student baseline.")
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--model-id", required=True, help="Choose a compatible pretrained CTC checkpoint explicitly after teacher benchmarking.")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--processor-id", default=None)
    parser.add_argument("--processor-revision", default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional hard update cap; 0 means full epochs.")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--ground-truth-only", action="store_true", help="Supervised-only ablation; drop teacher pseudo-label rows.")
    parser.add_argument("--uniform-target-weights", action="store_true", help="Disable confidence weighting as an ablation.")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.max_steps < 0:
        raise SystemExit("epochs/batch-size must be positive, learning-rate positive, max-steps non-negative")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but CUDA is unavailable")
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    train_rows, dev_rows = read_jsonl(args.train_manifest), read_jsonl(args.dev_manifest)
    validate_split(train_rows, "train", require_target=True)
    if args.ground_truth_only:
        train_rows = [row for row in train_rows if row.get("target_source") == "ground_truth"]
        if not train_rows:
            raise ValueError("--ground-truth-only selected but the training manifest has no ground-truth rows")
    validate_split(dev_rows, "dev", require_target=False)
    train_speakers = {str(x["speaker_hmac"]) for x in train_rows}
    dev_speakers = {str(x["speaker_hmac"]) for x in dev_rows}
    overlap = train_speakers & dev_speakers
    if overlap:
        raise ValueError(f"Speaker leakage between train and DEV manifests: {len(overlap)} HMAC speaker IDs")
    train_audio = {x["audio_sha256"] for x in train_rows}
    dev_audio = {x["audio_sha256"] for x in dev_rows}
    if train_audio & dev_audio:
        raise ValueError("Audio SHA-256 leakage between train and DEV manifests")

    processor_id = args.processor_id or args.model_id
    processor_kwargs = {"revision": args.processor_revision or args.revision} if (args.processor_revision or args.revision) else {}
    model_kwargs = {"revision": args.revision} if args.revision else {}
    processor = AutoProcessor.from_pretrained(processor_id, **processor_kwargs)
    model = AutoModelForCTC.from_pretrained(args.model_id, **model_kwargs)
    blank_id = processor.tokenizer.pad_token_id
    if blank_id is None or model.config.pad_token_id != blank_id:
        raise ValueError("Student model config and processor tokenizer must agree on CTC blank/pad token ID")
    if getattr(model.config, "vocab_size", None) != len(processor.tokenizer):
        raise ValueError(f"Student checkpoint vocab_size={model.config.vocab_size} does not match tokenizer size={len(processor.tokenizer)}")

    device = torch.device(args.device)
    model.to(device)
    train_dataset = AudioTextDataset(train_rows, processor, args.sample_rate, train=True, uniform_weights=args.uniform_target_weights)
    collator = CTCBatchCollator(processor)
    loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=collator, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_dev_wer = float("inf"); global_step = 0; history = []
    started_all = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train(); losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            input_values = batch["input_values"].to(device)
            attention_mask = batch["attention_mask"]
            if attention_mask is None:
                raise RuntimeError("Training requires a feature-extractor attention mask for safe CTC lengths")
            attention_mask = attention_mask.to(device)
            labels = batch["labels"].to(device)
            logits = model(input_values=input_values, attention_mask=attention_mask).logits
            input_lens = output_lengths(model, attention_mask, logits.shape[1])
            target_lens = batch["target_lengths"].to(device)
            weights = batch["sample_weights"].to(device)
            loss = weighted_ctc_loss(logits, labels, input_lens, target_lens, blank_id, weights)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite weighted CTC loss; stopping rather than silently continuing")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            global_step += 1; losses.append(float(loss.detach().cpu()))
            if global_step % 10 == 0:
                print(f"[train] epoch={epoch} step={global_step} loss={statistics.mean(losses[-10:]):.4f}", flush=True)
            if args.max_steps and global_step >= args.max_steps:
                break
        dev_metrics = evaluate(model, processor, dev_rows, device, args.sample_rate)
        epoch_result = {"epoch": epoch, "steps": global_step,
                        "mean_train_ctc_loss": statistics.mean(losses) if losses else None,
                        "dev": dev_metrics}
        history.append(epoch_result)
        print(json.dumps(epoch_result, ensure_ascii=False), flush=True)
        if dev_metrics["micro_WER_percent"] < best_dev_wer:
            best_dev_wer = dev_metrics["micro_WER_percent"]
            model.save_pretrained(args.output_dir / "best")
            processor.save_pretrained(args.output_dir / "best")
            (args.output_dir / "best" / "training_metadata.json").write_text(json.dumps({
                "model_id": args.model_id, "revision": args.revision,
                "processor_id": processor_id, "processor_revision": args.processor_revision or args.revision,
                "seed": args.seed, "sample_rate": args.sample_rate, "epoch": epoch,
                "global_step": global_step, "dev_metrics": dev_metrics,
                "train_examples": len(train_rows), "dev_examples": len(dev_rows),
                "test_accessed": False, "objective": "confidence-weighted sequence-level CTC pseudo-label/supervised training",
                "posterior_kd_enabled": False, "ground_truth_only": args.ground_truth_only,
                "uniform_target_weights": args.uniform_target_weights,
            }, indent=2), encoding="utf-8")
        if args.max_steps and global_step >= args.max_steps:
            break

    summary = {"status": "completed", "global_step": global_step,
               "best_dev_wer_percent": best_dev_wer, "history": history,
               "wall_seconds": time.perf_counter() - started_all,
               "test_accessed": False, "device": str(device),
               "note": "Sequence-level teacher pseudo-label training; no cross-model logits were averaged.",
               "posterior_kd": "not enabled; requires identical tokenizer hash and exact frame alignment",
               "ground_truth_only": args.ground_truth_only,
               "uniform_target_weights": args.uniform_target_weights}
    (args.output_dir / "training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
