#!/usr/bin/env python3
"""Merge a verified SOVEREIGN 600M CTC adapter into its pinned NeMo base.

This packages an experimental fine-tune as a full checkpoint. It does not claim
that the architecture or base weights were trained from scratch by SOVEREIGN.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

EXPECTED_BASE_SHA256 = "5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426"
ADAPTER_FORMAT = "SOVEREIGN-IndicConformer-600M-last-block-CTC-adapter-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return value


def validate_run_summary(summary: dict[str, Any], adapter_path: Path) -> dict[str, Any]:
    if summary.get("status") != "completed":
        raise ValueError("Source training summary is not completed")
    if summary.get("base_checkpoint_sha256") != EXPECTED_BASE_SHA256:
        raise ValueError("Training summary references an unexpected 600M base checkpoint")
    if summary.get("publisher_test_split_accessed") is not False:
        raise ValueError("Refusing to package a run that may have accessed publisher TEST")
    dataset = summary.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("publisher_test_split_accessed") is not False:
        raise ValueError("Dataset provenance does not confirm publisher TEST exclusion")
    if summary.get("training_device") != "cpu":
        raise ValueError("Unexpected training device for this bounded experiment")
    if int(summary.get("optimizer_updates_completed", 0)) < 1:
        raise ValueError("No optimizer updates were completed")
    expected_adapter_sha = str(summary.get("adapter_sha256") or "")
    actual_adapter_sha = sha256_file(adapter_path)
    if actual_adapter_sha != expected_adapter_sha:
        raise ValueError("Adapter SHA-256 does not match the training summary")
    return {
        "base_checkpoint_sha256": EXPECTED_BASE_SHA256,
        "adapter_sha256": actual_adapter_sha,
        "optimizer_updates_completed": int(summary["optimizer_updates_completed"]),
        "train_examples": int(dataset.get("train_examples", 0)),
        "dev_examples": int(dataset.get("dev_examples", 0)),
        "publisher_test_split_accessed": False,
        "source_metrics": {
            "base_dev": summary.get("base_dev"),
            "adapted_dev": summary.get("adapted_dev"),
        },
    }


def validate_adapter_payload(payload: Any, *, base_sha256: str, layer_count: int) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Adapter payload must be a mapping")
    if payload.get("format") != ADAPTER_FORMAT:
        raise ValueError("Unexpected SOVEREIGN adapter format")
    if payload.get("base_checkpoint_sha256") != base_sha256:
        raise ValueError("Adapter was created from a different base checkpoint")
    if int(payload.get("encoder_layer_count", -1)) != layer_count:
        raise ValueError("Adapter encoder layer count does not match the restored model")
    layer_index = int(payload.get("encoder_layer_index", -1))
    if not 0 <= layer_index < layer_count:
        raise ValueError("Adapter encoder layer index is out of range")
    ctc_state = payload.get("ctc_decoder")
    encoder_state = payload.get("encoder_final_block")
    if not isinstance(ctc_state, dict) or not ctc_state:
        raise ValueError("Adapter CTC decoder state is missing")
    if not isinstance(encoder_state, dict) or not encoder_state:
        raise ValueError("Adapter final encoder block state is missing")
    if any(not hasattr(value, "shape") for value in (*ctc_state.values(), *encoder_state.values())):
        raise ValueError("Adapter state entries must be tensor-like")
    return {
        "layer_index": layer_index,
        "layer_count": layer_count,
        "ctc_tensor_count": len(ctc_state),
        "encoder_tensor_count": len(encoder_state),
        "ctc_state": ctc_state,
        "encoder_state": encoder_state,
    }


def apply_adapter_payload(model: Any, payload: Any, *, base_sha256: str) -> dict[str, Any]:
    layers = getattr(getattr(model, "encoder", None), "layers", None)
    if layers is None or len(layers) < 1:
        raise ValueError("Restored model has no encoder layer collection")
    details = validate_adapter_payload(payload, base_sha256=base_sha256, layer_count=len(layers))
    ctc_decoder = getattr(model, "ctc_decoder", None)
    if ctc_decoder is None:
        raise ValueError("Restored hybrid model has no CTC decoder")
    ctc_result = ctc_decoder.load_state_dict(details["ctc_state"], strict=True)
    encoder_result = layers[details["layer_index"]].load_state_dict(details["encoder_state"], strict=True)
    if ctc_result.missing_keys or ctc_result.unexpected_keys:
        raise ValueError("CTC decoder adapter did not load strictly")
    if encoder_result.missing_keys or encoder_result.unexpected_keys:
        raise ValueError("Final encoder block adapter did not load strictly")
    return {
        "encoder_layer_index": details["layer_index"],
        "encoder_layer_count": details["layer_count"],
        "ctc_tensor_count": details["ctc_tensor_count"],
        "encoder_tensor_count": details["encoder_tensor_count"],
        "strict_state_load": True,
    }


def verify_reloaded_adapter(model: Any, payload: dict[str, Any], *, layer_index: int) -> None:
    import torch

    for component, live_state, saved_state in (
        ("ctc_decoder", model.ctc_decoder.state_dict(), payload["ctc_decoder"]),
        ("encoder_final_block", model.encoder.layers[layer_index].state_dict(), payload["encoder_final_block"]),
    ):
        if set(live_state) != set(saved_state):
            raise ValueError(f"Reloaded {component} has different tensor keys")
        for name in live_state:
            left = live_state[name].detach().cpu()
            right = saved_state[name].detach().cpu()
            if left.shape != right.shape or not torch.equal(left, right):
                raise ValueError(f"Reloaded {component}.{name} differs from the adapter")


def merge_checkpoint(
    *,
    base_checkpoint: Path,
    adapter_path: Path,
    training_summary_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    import torch
    from nemo.collections.asr.models import EncDecHybridRNNTCTCBPEModel

    base_checkpoint = base_checkpoint.expanduser().resolve()
    adapter_path = adapter_path.expanduser().resolve()
    training_summary_path = training_summary_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    base_sha = sha256_file(base_checkpoint)
    if base_sha != EXPECTED_BASE_SHA256:
        raise ValueError(f"600M base checkpoint SHA-256 mismatch: {base_sha}")
    summary = load_json(training_summary_path)
    run_validation = validate_run_summary(summary, adapter_path)
    payload = torch.load(adapter_path, map_location="cpu", weights_only=False)

    model = EncDecHybridRNNTCTCBPEModel.restore_from(
        restore_path=str(base_checkpoint),
        map_location=torch.device("cpu"),
    )
    model.to(torch.device("cpu"))
    model.eval()
    applied = apply_adapter_payload(model, payload, base_sha256=base_sha)
    model.eval()

    merged_path = output_dir / "sovereign_indicconformer_600m_ctc_merged.nemo"
    if merged_path.exists():
        raise FileExistsError(merged_path)
    model.save_to(str(merged_path))
    del model
    gc.collect()

    reloaded = EncDecHybridRNNTCTCBPEModel.restore_from(
        restore_path=str(merged_path),
        map_location=torch.device("cpu"),
    )
    reloaded.to(torch.device("cpu"))
    reloaded.eval()
    verify_reloaded_adapter(reloaded, payload, layer_index=applied["encoder_layer_index"])
    del reloaded
    gc.collect()

    merged_sha = sha256_file(merged_path)
    report = {
        "status": "merged_candidate_checkpoint",
        "checkpoint_file": merged_path.name,
        "checkpoint_sha256": merged_sha,
        "checkpoint_bytes": merged_path.stat().st_size,
        "base_checkpoint_sha256": base_sha,
        "adapter_sha256": run_validation["adapter_sha256"],
        "optimizer_updates_completed": run_validation["optimizer_updates_completed"],
        "train_examples": run_validation["train_examples"],
        "dev_examples": run_validation["dev_examples"],
        "updated_components": ["CTC decoder/head", "final Conformer encoder block only"],
        "encoder_layer_index": applied["encoder_layer_index"],
        "encoder_layer_count": applied["encoder_layer_count"],
        "ctc_tensor_count": applied["ctc_tensor_count"],
        "encoder_tensor_count": applied["encoder_tensor_count"],
        "strict_state_load": applied["strict_state_load"],
        "reload_verification": "adapter tensors matched exactly after saving and reloading the merged .nemo checkpoint",
        "base_architecture": "third-party AI4Bharat IndicConformer 600M Hybrid RNNT/CTC",
        "sovereign_ownership_boundary": "SOVEREIGN experimental fine-tune of the pinned third-party base; not an independently trained architecture",
        "publisher_test_split_accessed": False,
        "promotion_eligible": False,
        "source_metrics": run_validation["source_metrics"],
    }
    (output_dir / "merged_checkpoint_manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--training-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    merge_checkpoint(
        base_checkpoint=args.base_checkpoint,
        adapter_path=args.adapter,
        training_summary_path=args.training_summary,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
