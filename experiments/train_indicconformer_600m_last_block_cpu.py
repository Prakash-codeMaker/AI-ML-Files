#!/usr/bin/env python3
"""Conservative 600M CPU pilot: train CTC head plus only the final Conformer block."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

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
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{n}: expected object")
                rows.append(row)
    return rows


def validate_data(train_path: Path, dev_path: Path, audio_root: Path,
                  ledger_path: Path) -> tuple[list[dict], list[dict], dict]:
    train, dev = read_jsonl(train_path), read_jsonl(dev_path)
    if not train or not dev:
        raise ValueError("TRAIN and DEV must be non-empty")
    root = audio_root.resolve()
    ledger, _, _, old_dev, old_test = _load_exclusion_ledger(ledger_path)
    ledger_sha = sha256_file(ledger_path)
    if ledger.get("dataset_id") != DATASET_ID or ledger.get("dataset_revision") != DATASET_REVISION:
        raise ValueError("Exclusion ledger revision mismatch")

    sets = {s: {k: set() for k in ("audio_sha256", "source_audio_sha256", "source_waveform_sha256")}
            for s in ("train", "validation")}
    counts = {s: {lang: 0 for lang in LANGUAGES} for s in ("train", "validation")}
    normalized = {"train": [], "validation": []}
    for split, rows, expected in (("train", train, "train"), ("validation", dev, "validation")):
        for i, row in enumerate(rows, 1):
            if row.get("dataset") != DATASET_ID or row.get("dataset_revision") != DATASET_REVISION:
                raise ValueError(f"{split} row {i}: dataset revision mismatch")
            if row.get("license") != DATASET_LICENSE or row.get("source_split") != expected:
                raise ValueError(f"{split} row {i}: license/split boundary violation")
            lang = str(row.get("lang", ""))
            if lang not in LANGUAGES:
                raise ValueError(f"{split} row {i}: language outside FLEURS14 allowlist")
            if row.get("exclusion_ledger_sha256") != ledger_sha:
                raise ValueError(f"{split} row {i}: stale exclusion ledger")
            if not str(row.get("text") or "").strip():
                raise ValueError(f"{split} row {i}: empty transcript")
            audio = Path(str(row.get("audio_filepath", ""))).resolve()
            if not audio.is_file() or root not in audio.parents:
                raise ValueError(f"{split} row {i}: missing/escaping audio path")
            if sha256_file(audio) != row.get("audio_sha256"):
                raise ValueError(f"{split} row {i}: staged audio checksum mismatch")
            for field in sets[split]:
                digest = str(row.get(field) or "").lower()
                if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                    raise ValueError(f"{split} row {i}: invalid {field}")
                if digest in sets[split][field] or digest in old_dev or digest in old_test:
                    raise ValueError(f"{split} row {i}: duplicate or historically exposed {field}")
                sets[split][field].add(digest)
            copy = dict(row)
            copy["audio_filepath"] = str(audio)
            normalized[split].append(copy)
            counts[split][lang] += 1

    for split in ("train", "validation"):
        if set(lang for lang, n in counts[split].items() if n) != set(LANGUAGES):
            raise ValueError(f"{split} must cover all 14 allowlisted languages")
    for field in sets["train"]:
        if sets["train"][field] & sets["validation"][field]:
            raise ValueError(f"TRAIN/DEV leakage in {field}")
    report = {
        "dataset": DATASET_ID, "revision": DATASET_REVISION, "license": DATASET_LICENSE,
        "languages": list(LANGUAGES), "train_examples": len(train), "dev_examples": len(dev),
        "train_by_language": counts["train"], "dev_by_language": counts["validation"],
        "exclusion_ledger_sha256": ledger_sha,
        "historical_validation_exposures_excluded": len(old_dev),
        "historical_publisher_test_exposures_excluded": len(old_test),
        "publisher_test_split_accessed": False, "audio_transcripts_logged": False,
    }
    return normalized["train"], normalized["validation"], report


def read_audio(path: str, sample_rate: int) -> np.ndarray:
    waveform, rate = sf.read(path, dtype="float32", always_2d=True)
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError(f"Invalid waveform: {path}")
    mono = np.ascontiguousarray(waveform.mean(axis=1), dtype=np.float32)
    if int(rate) != sample_rate:
        g = math.gcd(int(rate), sample_rate)
        mono = resample_poly(mono, sample_rate // g, int(rate) // g).astype(np.float32)
    return np.clip(mono, -1.0, 1.0)


def balanced_order(rows: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    groups = {lang: [] for lang in LANGUAGES}
    for row in rows:
        groups[row["lang"]].append(row)
    for items in groups.values():
        rng.shuffle(items)
    result = []
    for i in range(max(len(v) for v in groups.values())):
        langs = list(LANGUAGES)
        rng.shuffle(langs)
        for lang in langs:
            if i < len(groups[lang]):
                result.append(groups[lang][i])
    return result


def make_inputs(row: dict, sample_rate: int):
    waveform = read_audio(row["audio_filepath"], sample_rate)
    signal = torch.from_numpy(waveform).unsqueeze(0)
    lengths = torch.tensor([waveform.size], dtype=torch.long)
    return signal, lengths


def encode_ctc(model, row: dict, sample_rate: int, train_encoder: bool):
    signal, lengths = make_inputs(row, sample_rate)
    with torch.no_grad():
        processed, processed_len = model.preprocessor(input_signal=signal, length=lengths)
    if train_encoder:
        # All encoder parameters except the final block are frozen. Autograd is
        # enabled so it records gradients only for that final block.
        with torch.enable_grad():
            encoded, encoded_len = model.encoder(audio_signal=processed, length=processed_len)
    else:
        with torch.no_grad():
            encoded, encoded_len = model.encoder(audio_signal=processed, length=processed_len)
    logits = model.ctc_decoder(encoder_output=encoded, language_ids=[row["lang"]])
    return logits, encoded_len


def ctc_loss_and_targets(model, row, logits, encoded_len, blank, criterion):
    if not isinstance(logits, torch.Tensor) or logits.ndim != 3:
        raise RuntimeError("Expected CTC logits [batch,time,classes]")
    if blank < 0 or blank >= logits.shape[-1]:
        raise RuntimeError("CTC blank index is out of range")
    ids = model.tokenizer.text_to_ids(str(row["text"]), row["lang"])
    time_len = min(int(encoded_len[0].item()), int(logits.shape[1]))
    if not ids or time_len < len(ids):
        return None
    logp = torch.log_softmax(logits[:, :time_len, :].float(), dim=-1).transpose(0, 1).contiguous()
    loss = criterion(
        logp, torch.tensor(ids, dtype=torch.long),
        torch.tensor([time_len], dtype=torch.long), torch.tensor([len(ids)], dtype=torch.long)
    )
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite CTC loss")
    return loss, time_len


@torch.no_grad()
def evaluate(model, rows, sample_rate, blank, criterion):
    model.eval()
    total_loss = 0.0
    count = 0
    total = {"we": 0, "rw": 0, "ce": 0, "rc": 0}
    langs = {lang: {"loss": 0.0, "n": 0, "we": 0, "rw": 0, "ce": 0, "rc": 0, "skipped": 0}
             for lang in LANGUAGES}
    for row in rows:
        logits, encoded_len = encode_ctc(model, row, sample_rate, train_encoder=False)
        result = ctc_loss_and_targets(model, row, logits, encoded_len, blank, criterion)
        stat = langs[row["lang"]]
        if result is None:
            stat["skipped"] += 1
            continue
        loss, time_len = result
        texts, _ = model.ctc_decoding.ctc_decoder_predictions_tensor(
            logits.detach(), torch.tensor([time_len], dtype=torch.long),
            return_hypotheses=False, lang_ids=[row["lang"]]
        )
        if not texts or not isinstance(texts[0], str):
            raise RuntimeError("Greedy CTC decoder returned no transcript")
        metrics = score(str(row["text"]), texts[0])
        total_loss += float(loss.item())
        count += 1
        stat["loss"] += float(loss.item())
        stat["n"] += 1
        for k in total:
            total[k] += int(metrics[k])
            stat[k] += int(metrics[k])
    if not count:
        raise RuntimeError("No aligned DEV examples")
    per_language = {}
    for lang, x in langs.items():
        n = max(1, x["n"])
        per_language[lang] = {
            "examples": x["n"], "skipped_alignments": x["skipped"],
            "mean_ctc_loss": x["loss"] / n,
            "WER_percent": 100.0 * x["we"] / max(1, x["rw"]),
            "CER_percent": 100.0 * x["ce"] / max(1, x["rc"]),
        }
    return {
        "examples_scored": count, "mean_ctc_loss": total_loss / count,
        "micro_WER_percent": 100.0 * total["we"] / max(1, total["rw"]),
        "micro_CER_percent": 100.0 * total["ce"] / max(1, total["rc"]),
        "per_language": per_language,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--train-manifest", type=Path, required=True)
    p.add_argument("--dev-manifest", type=Path, required=True)
    p.add_argument("--audio-root", type=Path, required=True)
    p.add_argument("--exclusion-ledger", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--head-lr", type=float, default=1e-5)
    p.add_argument("--encoder-lr", type=float, default=5e-7)
    p.add_argument("--seed", type=int, default=20261230)
    args = p.parse_args()
    if not 1 <= args.steps <= 500 or not 1e-7 <= args.head_lr <= 1e-3 or not 1e-8 <= args.encoder_lr <= 1e-4:
        raise ValueError("Unsafe pilot hyperparameters")

    checkpoint = args.checkpoint.resolve()
    checkpoint_sha = sha256_file(checkpoint)
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"600M checkpoint checksum mismatch: {checkpoint_sha}")
    train_rows, dev_rows, data_report = validate_data(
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
        raise RuntimeError(f"Checkpoint tokenizer lacks languages: {missing}")

    layers = getattr(model.encoder, "layers", None)
    if layers is None or len(layers) < 1:
        raise RuntimeError("Expected model.encoder.layers to be a non-empty ModuleList")
    layer_index = len(layers) - 1
    final_block = layers[layer_index]
    total_params = sum(p.numel() for p in model.parameters())
    for p0 in model.parameters():
        p0.requires_grad_(False)
    head_params = [x for x in model.ctc_decoder.parameters() if x.requires_grad_(True) is None]
    # Rebuild explicit groups after enabling the selected components.
    for x in model.ctc_decoder.parameters():
        x.requires_grad_(True)
    for x in final_block.parameters():
        x.requires_grad_(True)
    head_params = list(model.ctc_decoder.parameters())
    block_params = list(final_block.parameters())
    if not head_params or not block_params:
        raise RuntimeError("Selected CTC head/final encoder block has no parameters")
    trainable_count = sum(x.numel() for x in head_params + block_params)
    if not any(x.requires_grad for x in head_params + block_params):
        raise RuntimeError("No trainable parameters were enabled")

    probe = train_rows[0]
    with torch.no_grad():
        logits, encoded_len = encode_ctc(model, probe, int(model.cfg.sample_rate), train_encoder=False)
    blank = getattr(model.ctc_decoder, "blank_idx", None)
    blank = int(blank if blank is not None else logits.shape[-1] - 1)
    del logits, encoded_len
    criterion = torch.nn.CTCLoss(blank=blank, reduction="mean", zero_infinity=True)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    baseline = evaluate(model, dev_rows, int(model.cfg.sample_rate), blank, criterion)
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": args.head_lr},
         {"params": block_params, "lr": args.encoder_lr}],
        weight_decay=1e-4
    )
    order = balanced_order(train_rows, args.seed)
    losses = []
    skipped = 0
    started = time.perf_counter()
    model.encoder.eval()
    model.ctc_decoder.train()
    final_block.train()
    for step in range(args.steps):
        row = order[step % len(order)]
        optimizer.zero_grad(set_to_none=True)
        logits, encoded_len = encode_ctc(model, row, int(model.cfg.sample_rate), train_encoder=True)
        result = ctc_loss_and_targets(model, row, logits, encoded_len, blank, criterion)
        if result is None:
            skipped += 1
            continue
        loss, _ = result
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head_params + block_params, 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if (step + 1) % 10 == 0:
            print(json.dumps({"step": step + 1, "mean_train_ctc_loss_last10": float(np.mean(losses[-10:])),
                              "skipped_alignments": skipped}), flush=True)
        del logits, encoded_len, result, loss
    if len(losses) < max(1, args.steps // 2):
        raise RuntimeError(f"Too few valid optimizer updates: {len(losses)} of {args.steps}")

    adapted = evaluate(model, dev_rows, int(model.cfg.sample_rate), blank, criterion)
    adapter_path = out / "sovereign_600m_last_block_ctc_adapter.pt"
    torch.save({
        "format": "SOVEREIGN-IndicConformer-600M-last-block-CTC-adapter-v1",
        "base_checkpoint_sha256": checkpoint_sha,
        "encoder_layer_index": layer_index,
        "encoder_layer_count": len(layers),
        "ctc_decoder": {k: v.detach().cpu() for k, v in model.ctc_decoder.state_dict().items()},
        "encoder_final_block": {k: v.detach().cpu() for k, v in final_block.state_dict().items()},
    }, adapter_path)
    report = {
        "status": "completed",
        "base_model": "AI4Bharat IndicConformer 600M Hybrid RNNT/CTC",
        "base_checkpoint_sha256": checkpoint_sha,
        "base_checkpoint_bytes": checkpoint.stat().st_size,
        "parameter_count_total": int(total_params),
        "parameter_count_trainable_head_and_final_encoder_block": int(trainable_count),
        "parameter_count_frozen": int(total_params - trainable_count),
        "encoder_layers_total": int(len(layers)),
        "encoder_layers_trainable": [int(layer_index)],
        "updated_components": ["CTC decoder/head", "final Conformer encoder block only"],
        "training_device": "cpu",
        "steps_requested": int(args.steps),
        "optimizer_updates_completed": len(losses),
        "skipped_ctc_alignments": skipped,
        "mean_train_ctc_loss": float(np.mean(losses)),
        "head_learning_rate": args.head_lr,
        "final_encoder_block_learning_rate": args.encoder_lr,
        "seed": args.seed,
        "base_dev": baseline,
        "adapted_dev": adapted,
        "adapter_file": adapter_path.name,
        "adapter_sha256": sha256_file(adapter_path),
        "dataset": data_report,
        "publisher_test_split_accessed": False,
        "full_encoder_finetuning": False,
        "full_model_finetuning": False,
        "promotion_eligible": False,
        "interpretation": "Small final-encoder-block plus CTC-head CPU pilot. It is not full-model fine-tuning or a complete replacement checkpoint. DEV metrics are exploratory and require independent speaker-disjoint confirmation.",
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    (out / "training_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
