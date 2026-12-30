#!/usr/bin/env python3
"""Restore a saved SOVEREIGN 600M adapter and replay the exact FLEURS DEV evaluation.

This validates adapter serialization/loading. It does not train, read publisher
TEST, export transcripts, or claim the adapter is a standalone model.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from experiments.train_indicconformer_600m_last_block_cpu import (
    EXPECTED_CHECKPOINT_SHA256,
    evaluate,
    make_inputs,
    sha256_file,
    validate_data,
)


def _close(a: float, b: float, tolerance: float = 0.05) -> bool:
    return abs(float(a) - float(b)) <= tolerance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--reference-summary", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--exclusion-ledger", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    adapter_path = args.adapter.resolve()
    reference_path = args.reference_summary.resolve()
    for path in (checkpoint, adapter_path, reference_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    checkpoint_sha = sha256_file(checkpoint)
    if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
        raise ValueError(f"Unexpected base checkpoint SHA-256: {checkpoint_sha}")

    train_rows, dev_rows, data_report = validate_data(
        args.train_manifest, args.dev_manifest, args.audio_root, args.exclusion_ledger
    )
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if reference.get("status") != "completed":
        raise ValueError("Reference training summary is not completed")
    if reference.get("base_checkpoint_sha256") != checkpoint_sha:
        raise ValueError("Reference summary base checkpoint mismatch")
    if int(reference.get("optimizer_updates_completed", -1)) != 500:
        raise ValueError("Reference summary is not the expected 500-update run")
    if reference.get("publisher_test_split_accessed") is not False:
        raise ValueError("Reference summary does not confirm publisher TEST exclusion")

    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(2)
    except RuntimeError:
        pass

    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

    started = time.perf_counter()
    model = EncDecHybridRNNTCTCBPEModel.restore_from(
        restore_path=str(checkpoint), map_location=torch.device("cpu")
    )
    model.to(torch.device("cpu"))
    model.eval()
    restore_seconds = time.perf_counter() - started

    adapter = torch.load(adapter_path, map_location="cpu", weights_only=True)
    if not isinstance(adapter, dict):
        raise TypeError("Adapter payload must be a dictionary")
    if adapter.get("format") != "SOVEREIGN-IndicConformer-600M-last-block-CTC-adapter-v1":
        raise ValueError("Unexpected adapter format")
    if adapter.get("base_checkpoint_sha256") != checkpoint_sha:
        raise ValueError("Adapter was created from a different base checkpoint")
    layer_index = int(adapter.get("encoder_layer_index", -1))
    layer_count = int(adapter.get("encoder_layer_count", -1))
    layers = getattr(model.encoder, "layers", None)
    if layers is None or layer_count != len(layers) or layer_index != len(layers) - 1:
        raise ValueError("Adapter encoder layer contract does not match the restored base model")

    model.ctc_decoder.load_state_dict(adapter["ctc_decoder"], strict=True)
    layers[layer_index].load_state_dict(adapter["encoder_final_block"], strict=True)
    model.eval()

    probe_signal, probe_lengths = make_inputs(dev_rows[0], int(model.cfg.sample_rate))
    with torch.no_grad():
        probe_processed, probe_processed_len = model.preprocessor(
            input_signal=probe_signal, length=probe_lengths
        )
        probe_encoded, probe_encoded_len = model.encoder(
            audio_signal=probe_processed, length=probe_processed_len
        )
        probe_logits = model.ctc_decoder(
            encoder_output=probe_encoded, language_ids=[dev_rows[0]["lang"]]
        )
    blank = getattr(model.ctc_decoder, "blank_idx", None)
    blank = int(blank if blank is not None else probe_logits.shape[-1] - 1)
    del probe_signal, probe_lengths, probe_processed, probe_processed_len
    del probe_encoded, probe_encoded_len, probe_logits
    criterion = torch.nn.CTCLoss(blank=blank, reduction="mean", zero_infinity=True)

    restored_metrics = evaluate(
        model, dev_rows, int(model.cfg.sample_rate), blank, criterion
    )
    expected_metrics = reference["adapted_dev"]
    comparisons = {
        "micro_WER_percent": {
            "expected": expected_metrics["micro_WER_percent"],
            "restored": restored_metrics["micro_WER_percent"],
        },
        "micro_CER_percent": {
            "expected": expected_metrics["micro_CER_percent"],
            "restored": restored_metrics["micro_CER_percent"],
        },
    }
    mismatches = []
    for metric, pair in comparisons.items():
        pair["absolute_difference"] = abs(pair["expected"] - pair["restored"])
        if not _close(pair["expected"], pair["restored"]):
            mismatches.append(metric)

    per_language = {}
    for lang, expected in expected_metrics["per_language"].items():
        actual = restored_metrics["per_language"].get(lang)
        if actual is None:
            mismatches.append(f"{lang}:missing")
            continue
        per_language[lang] = {}
        for metric in ("WER_percent", "CER_percent"):
            diff = abs(float(expected[metric]) - float(actual[metric]))
            per_language[lang][metric] = {
                "expected": expected[metric],
                "restored": actual[metric],
                "absolute_difference": diff,
            }
            if diff > 0.05:
                mismatches.append(f"{lang}:{metric}")

    output = {
        "status": "passed" if not mismatches else "failed",
        "protocol": "SOVEREIGN 600M adapter restore/replay validation",
        "training_run_id": 52810877255,
        "training_updates": 500,
        "base_checkpoint_sha256": checkpoint_sha,
        "adapter_sha256": sha256_file(adapter_path),
        "adapter_bytes": adapter_path.stat().st_size,
        "adapter_format": adapter["format"],
        "encoder_layer_index": layer_index,
        "encoder_layer_count": layer_count,
        "ctc_decoder_state_tensors": len(adapter["ctc_decoder"]),
        "final_encoder_block_state_tensors": len(adapter["encoder_final_block"]),
        "trainable_parameter_count": sum(
            tensor.numel()
            for group in ("ctc_decoder", "encoder_final_block")
            for tensor in adapter[group].values()
            if isinstance(tensor, torch.Tensor)
        ),
        "base_model_load_seconds": round(restore_seconds, 3),
        "dataset": data_report,
        "dev_examples_scored": restored_metrics["examples_scored"],
        "expected_vs_restored": comparisons,
        "per_language": per_language,
        "publisher_test_split_accessed": False,
        "source_audio_exported": False,
        "transcripts_or_hypotheses_exported": False,
        "promotion_eligible": False,
        "mismatches": mismatches,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
