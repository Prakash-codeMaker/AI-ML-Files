#!/usr/bin/env python3
"""Conservative CPU-only CTC-head adaptation of the SOVEREIGN 600M base.

The encoder and prediction network remain frozen. Only the CTC decoder/head is
updated. This is an engineering feasibility experiment, not full fine-tuning.
Only pinned FLEURS publisher TRAIN and VALIDATION are read; TEST is never loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from fleurs14_manifest_contract import (
    DATASET_ID, DATASET_LICENSE, DATASET_REVISION, FLEURS14_CONFIGS,
)
from prepare_fleurs14_manifest import _load_exclusion_ledger
from teacher_complementarity import score

EXPECTED_CHECKPOINT_SHA256 = "5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426"
LANGUAGES = tuple(sorted(FLEURS14_CONFIGS.values()))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no}: expected JSON object")
                rows.append(row)
    return rows


def validate_manifests(train_path: Path, dev_path: Path, audio_root: Path,
                       ledger_path: Path) -> tuple[list[dict], list[dict], dict]:
    train_rows = read_manifest(train_path)
    dev_rows = read_manifest(dev_path)
    if not train_rows or not dev_rows:
        raise ValueError("TRAIN and DEV manifests must both be non-empty")
    audio_root = audio_root.resolve()
    if not audio_root.is_dir():
        raise NotADirectoryError(audio_root)

    ledger, _, _, old_validation_global, publisher_test_global = _load_exclusion_ledger(ledger_path)
    ledger_hash = sha256_file(ledger_path)
    if ledger.get("dataset_id") != DATASET_ID or ledger.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("Exclusion ledger dataset revision mismatch")

    split_hashes: dict[str, dict[str, set[str]]] = {
        "train": {"audio_sha256": set(), "source_audio_sha256": set(), "source_waveform_sha256": set()},
        "validation": {"audio_sha256": set(), "source_audio_sha256": set(), "source_waveform_sha256": set()},
    }
    counts = {"train": {lang: 0 for lang in LANGUAGES}, "validation": {lang: 0 for lang in LANGUAGES}}
    normalized = {"train": [], "validation": []}

    for split_name, rows, expected_source_split in (
        ("train", train_rows, "train"),
        ("validation", dev_rows, "validation"),
    ):
        for index, row in enumerate(rows, 1):
            if row.get("dataset") != DATASET_ID or row.get("dataset_revision") != DATASET_REVISION:
                raise ValueError(f"{split_name} row {index}: dataset/revision mismatch")
            if row.get("license") != DATASET_LICENSE:
                raise ValueError(f"{split_name} row {index}: unexpected dataset licence")
            if row.get("source_split") != expected_source_split:
                raise ValueError(f"{split_name} row {index}: publisher split boundary violation")
            lang = str(row.get("lang", ""))
            if lang not in LANGUAGES:
                raise ValueError(f"{split_name} row {index}: language not in FLEURS14 allowlist")
            if row.get("exclusion_ledger_sha256") != ledger_hash:
                raise ValueError(f"{split_name} row {index}: exclusion-ledger hash mismatch")
            text = str(row.get("text") or "").strip()
            if not text:
                raise ValueError(f"{split_name} row {index}: empty transcript")
            audio_path = Path(str(row.get("audio_filepath", ""))).resolve()
            if not audio_path.is_file() or audio_root not in audio_path.parents:
                raise ValueError(f"{split_name} row {index}: audio path missing or escapes root")
            audio_hash = sha256_file(audio_path)
            if audio_hash != row.get("audio_sha256"):
                raise ValueError(f"{split_name} row {index}: staged audio hash mismatch")

            for field in ("audio_sha256", "source_audio_sha256", "source_waveform_sha256"):
                value = str(row.get(field) or "").lower()
                if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
                    raise ValueError(f"{split_name} row {index}: invalid {field}")
                if value in split_hashes[split_name][field]:
                    raise ValueError(f"{split_name} row {index}: duplicate {field}")
                if value in old_validation_global:
                    raise ValueError(f"{split_name} row {index}: historically exposed DEV audio")
                if value in publisher_test_global:
                    raise ValueError(f"{split_name} row {index}: historical publisher TEST audio")
                split_hashes[split_name][field].add(value)

            row_copy = dict(row)
            row_copy["audio_filepath"] = str(audio_path)
            normalized[split_name].append(row_copy)
            counts[split_name][lang] += 1

    if set(train_rows[0].keys()) is None:  # keeps the contract intentionally row-based
        raise AssertionError("unreachable")
    if set(LANGUAGES) != {lang for lang, count in counts["train"].items() if count}:
        raise ValueError("Every allowlisted language needs TRAIN examples")
    if set(LANGUAGES) != {lang for lang, count in counts["validation"].items() if count}:
        raise ValueError("Every allowlisted language needs DEV examples")
    for field in split_hashes["train"]:
        overlap = split_hashes["train"][field] & split_hashes["validation"][field]
        if overlap:
            raise ValueError(f"TRAIN/DEV leakage in {field}: {len(overlap)} hashes")

    return normalized["train"], normalized["validation"], {
        "dataset": DATASET_ID, "revision": DATASET_REVISION, "license": DATASET_LICENSE,
        "languages": list(LANGUAGES), "train_examples": len(train_rows),
        "dev_examples": len(dev_rows), "train_by_language": counts["train"],
        "dev_by_language": counts["validation"], "exclusion_ledger_sha256": ledger_hash,
        "historical_validation_exposures_excluded": len(old_validation_global),
        "historical_publisher_test_exposures_excluded": len(publisher_test_global),
        "publisher_test_split_accessed": False, "audio_transcripts_logged": False,
    }


def load_audio(path: str, sample_rate: int) -> np.ndarray:
    waveform, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError(f"Empty or non-finite waveform: {path}")
    mono = np.ascontiguousarray(waveform.mean(axis=1), dtype=np.float32)
    if int(source_rate) != sample_rate:
        divisor = math.gcd(int(source_rate), sample_rate)
        mono = resample_poly(mono, sample_rate // divisor, int(source_rate) // divisor).astype(np.float32)
    return np.clip(mono, -1.0, 1.0)


def make_balanced_order(rows: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    groups = {lang: [] for lang in LANGUAGES}
    for row in rows:
        groups[row["lang"]].append(row)
    for items in groups.values():
        rng.shuffle(items)
    order = []
    max_count = max(len(items) for items in groups.values())
    for index in range(max_count):
        langs = list(LANGUAGES)
        rng.shuffle(langs)
        for lang in langs:
            if index < len(groups[lang]):
                order.append(groups[lang][index])
    return order


def forward_ctc(model, row: dict, sample_rate: int, blank_idx: int,
                criterion: torch.nn.CTCLoss, trainable: bool):
    waveform = load_audio(row["audio_filepath"], sample_rate)
    signal = torch.from_numpy(waveform).unsqueeze(0)
    signal_length = torch.tensor([waveform.size], dtype=torch.long)
    with torch.no_grad():
        processed, processed_length = model.preprocessor(input_signal=signal, length=signal_length)
        encoded, encoded_length = model.encoder(audio_signal=processed, length=processed_length)
    logits = model.ctc_decoder(encoder_output=encoded, language_ids=[row["lang"]])
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
        raise RuntimeError("Unexpected CTC decoder output; expected [batch,time,classes]")
    if blank_idx < 0 or blank_idx >= logits.shape[-1]:
        raise RuntimeError(f"Invalid CTC blank index {blank_idx} for {logits.shape[-1]} classes")
    target_ids = model.tokenizer.text_to_ids(str(row["text"]), row["lang"])
    if not target_ids:
        raise ValueError("Tokenizer produced an empty training target")
    if any(int(token) < 0 or int(token) >= logits.shape[-1] or int(token) == blank_idx for token in target_ids):
        raise ValueError("Target contains out-of-range or CTC blank token IDs")
    time_length = min(int(encoded_length[0].item()), int(logits.shape[1]))
    if time_length < len(target_ids):
        return None
    log_probs = torch.log_softmax(logits[:, :time_length, :].float(), dim=-1).transpose(0, 1).contiguous()
    targets = torch.tensor(target_ids, dtype=torch.long)
    input_lengths = torch.tensor([time_length], dtype=torch.long)
    target_lengths = torch.tensor([len(target_ids)], dtype=torch.long)
    loss = criterion(log_probs, targets, input_lengths, target_lengths)
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite CTC loss")
    return loss


@torch.no_grad()
def evaluate_dev(model, rows, sample_rate, blank_idx, criterion):
    """Compute CTC loss and greedy-decoded WER/CER on DEV without logging text."""
    model.ctc_decoder.eval()
    overall_loss = 0.0
    scored = 0
    totals = {"we": 0, "rw": 0, "ce": 0, "rc": 0}
    per_language = {
        lang: {"loss_sum": 0.0, "examples": 0, "skipped_alignments": 0,
               "we": 0, "rw": 0, "ce": 0, "rc": 0}
        for lang in LANGUAGES
    }
    for row in rows:
        waveform = load_audio(row["audio_filepath"], sample_rate)
        signal = torch.from_numpy(waveform).unsqueeze(0)
        signal_length = torch.tensor([waveform.size], dtype=torch.long)
        processed, processed_length = model.preprocessor(
            input_signal=signal, length=signal_length
        )
        encoded, encoded_length = model.encoder(
            audio_signal=processed, length=processed_length
        )
        logits = model.ctc_decoder(
            encoder_output=encoded, language_ids=[row["lang"]]
        )
        if logits.ndim != 3:
            raise RuntimeError("Unexpected CTC decoder output during DEV evaluation")
        time_length = min(int(encoded_length[0].item()), int(logits.shape[1]))
        target_ids = model.tokenizer.text_to_ids(str(row["text"]), row["lang"])
        stat = per_language[row["lang"]]
        if not target_ids or time_length < len(target_ids):
            stat["skipped_alignments"] += 1
            continue
        log_probs = torch.log_softmax(
            logits[:, :time_length, :].float(), dim=-1
        ).transpose(0, 1).contiguous()
        loss = criterion(
            log_probs,
            torch.tensor(target_ids, dtype=torch.long),
            torch.tensor([time_length], dtype=torch.long),
            torch.tensor([len(target_ids)], dtype=torch.long),
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite DEV CTC loss")
        best_texts, _ = model.ctc_decoding.ctc_decoder_predictions_tensor(
            logits.detach(),
            torch.tensor([time_length], dtype=torch.long),
            return_hypotheses=False,
            lang_ids=[row["lang"]],
        )
        if not best_texts or not isinstance(best_texts[0], str):
            raise RuntimeError("NeMo CTC decoder returned no transcript string")
        metrics = score(str(row["text"]), best_texts[0])
        value = float(loss.item())
        overall_loss += value
        scored += 1
        stat["loss_sum"] += value
        stat["examples"] += 1
        for key in totals:
            totals[key] += int(metrics[key])
            stat[key] += int(metrics[key])
    if scored == 0:
        raise RuntimeError("No DEV samples had a valid CTC alignment")
    per_language_result = {}
    for lang, item in per_language.items():
        n = max(1, item["examples"])
        per_language_result[lang] = {
            "examples": item["examples"],
            "skipped_alignments": item["skipped_alignments"],
            "mean_ctc_loss": item["loss_sum"] / n,
            "WER_percent": 100.0 * item["we"] / max(1, item["rw"]),
            "CER_percent": 100.0 * item["ce"] / max(1, item["rc"]),
        }
    return {
        "examples_scored": scored,
        "mean_ctc_loss": overall_loss / scored,
        "micro_WER_percent": 100.0 * totals["we"] / max(1, totals["rw"]),
        "micro_CER_percent": 100.0 * totals["ce"] / max(1, totals["rc"]),
        "per_language": per_language_result,
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--exclusion-ledger", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    if not 1 <= args.steps <= 1000 or not 1e-7 <= args.learning_rate <= 1e-3:
        raise ValueError("steps must be 1..1000 and learning rate 1e-7..1e-3")

    checkpoint = args.checkpoint.resolve()
    checkpoint_sha = sha256_file(checkpoint)
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"600M checkpoint SHA-256 mismatch: {checkpoint_sha}")

    train_rows, dev_rows, data_report = validate_manifests(
        args.train_manifest, args.dev_manifest, args.audio_root, args.exclusion_ledger
    )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)

    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel
    model = EncDecHybridRNNTCTCBPEModel.restore_from(
        restore_path=str(checkpoint), map_location=torch.device("cpu")
    )
    model.to(torch.device("cpu"))
    model.eval()

    tokenizer_languages = set(str(x) for x in model.tokenizer.tokenizers_dict.keys())
    missing = sorted(set(LANGUAGES) - tokenizer_languages)
    if missing:
        raise RuntimeError(f"600M checkpoint tokenizer is missing languages: {missing}")

    total_params = sum(parameter.numel() for parameter in model.parameters())
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable_params = []
    for parameter in model.ctc_decoder.parameters():
        parameter.requires_grad_(True)
        trainable_params.append(parameter)
    trainable_count = sum(parameter.numel() for parameter in trainable_params)
    if not trainable_params or trainable_count == 0:
        raise RuntimeError("CTC decoder exposes no trainable parameters")

    probe = next(iter(train_rows))
    waveform = load_audio(probe["audio_filepath"], int(model.cfg.sample_rate))
    with torch.no_grad():
        signal = torch.from_numpy(waveform).unsqueeze(0)
        signal_length = torch.tensor([waveform.size], dtype=torch.long)
        processed, processed_length = model.preprocessor(input_signal=signal, length=signal_length)
        encoded, encoded_length = model.encoder(audio_signal=processed, length=processed_length)
        probe_logits = model.ctc_decoder(encoder_output=encoded, language_ids=[probe["lang"]])
    blank_idx = getattr(model.ctc_decoder, "blank_idx", None)
    if blank_idx is None:
        blank_idx = probe_logits.shape[-1] - 1
    blank_idx = int(blank_idx)
    del probe_logits, waveform, signal, processed, encoded
    torch.set_grad_enabled(True)

    criterion = torch.nn.CTCLoss(blank=blank_idx, reduction="mean", zero_infinity=True)
    order = make_balanced_order(train_rows, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_dev = evaluate_dev(model, dev_rows, int(model.cfg.sample_rate), blank_idx, criterion)
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, weight_decay=1e-4)
    model.ctc_decoder.train()
    losses = []
    skipped = 0
    started = time.perf_counter()

    for step in range(args.steps):
        row = order[step % len(order)]
        optimizer.zero_grad(set_to_none=True)
        loss = forward_ctc(model, row, int(model.cfg.sample_rate), blank_idx, criterion, trainable=True)
        if loss is None:
            skipped += 1
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        value = float(loss.detach().cpu())
        losses.append(value)
        if (step + 1) % 10 == 0:
            print(json.dumps({"step": step + 1, "mean_train_ctc_loss_last10": float(np.mean(losses[-10:])),
                              "skipped_ctc_alignments": skipped}), flush=True)
    if len(losses) < max(1, args.steps // 2):
        raise RuntimeError(f"Too few valid optimizer updates: {len(losses)} of {args.steps}")

    final_dev = evaluate_dev(model, dev_rows, int(model.cfg.sample_rate), blank_idx, criterion)
    adapter_path = args.output_dir / "sovereign_indicconformer_600m_ctc_head_cpu_adapter.pt"
    torch.save({key: value.detach().cpu() for key, value in model.ctc_decoder.state_dict().items()}, adapter_path)
    report = {
        "status": "completed", "base_model": "AI4Bharat IndicConformer 600M Hybrid RNNT/CTC",
        "base_checkpoint_sha256": checkpoint_sha, "base_checkpoint_bytes": checkpoint.stat().st_size,
        "parameter_count_total": int(total_params), "parameter_count_trainable_ctc_head": int(trainable_count),
        "parameter_count_frozen": int(total_params - trainable_count), "encoder_frozen": True,
        "updated_component": "CTC decoder/head only", "training_device": "cpu",
        "steps_requested": args.steps, "optimizer_updates_completed": len(losses),
        "skipped_ctc_alignments": skipped, "mean_train_ctc_loss": float(np.mean(losses)),
        "learning_rate": args.learning_rate, "seed": args.seed,
        "base_dev_ctc_loss": base_dev, "adapted_dev_ctc_loss": final_dev,
        "adapter_file": adapter_path.name, "adapter_sha256": sha256_file(adapter_path),
        "dataset": data_report, "publisher_test_split_accessed": False,
        "full_encoder_finetuning": False, "promotion_eligible": False,
        "interpretation": "Engineering proof of a real CTC-head optimizer update on the 600M base. DEV CTC loss is not WER/CER; this adapter is not a complete replacement checkpoint.",
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
