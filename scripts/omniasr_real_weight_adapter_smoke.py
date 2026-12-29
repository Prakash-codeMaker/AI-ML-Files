#!/usr/bin/env python3
"""Verify SumRA and LoRA wrappers against an actual pinned OmniASR weight.

Only one copied 1024x1024 attention projection is used. The loaded backbone is
not modified; no audio, training data, optimizer step or fine-tuning is involved.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import statistics
import time
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

MODEL_ID = "hf-audio/omniasr-ctc-300m-v2"
MODEL_REVISION = "fb9c4942543c9f3dbfa09df7d448618dd47cd1b5"
TARGET_MODULE = "model.audio_tower.layers.0.attention.q_proj"
REPORT = Path("reports/omniasr_real_weight_adapter_smoke.json")


def tensor_sha256(tensor) -> str:
    import numpy as np
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def main() -> int:
    import numpy as np
    import torch
    from transformers import AutoModelForCTC
    from sovereign_speech_lab.lora_basis import LoRALinear
    from sovereign_speech_lab.sumra_basis import SumRALinear

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261229)
    np.random.seed(20261229)

    model = AutoModelForCTC.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to("cpu")
    model.eval()
    parameter_count = sum(int(p.numel()) for p in model.parameters())

    real_layer = model.get_submodule(TARGET_MODULE)
    if not isinstance(real_layer, torch.nn.Linear):
        raise TypeError(f"{TARGET_MODULE} is not nn.Linear")
    if tuple(real_layer.weight.shape) != (1024, 1024):
        raise ValueError(
            f"Unexpected target shape: {tuple(real_layer.weight.shape)}; "
            "the pinned checkpoint/module contract changed."
        )
    real_weight_sha256 = tensor_sha256(real_layer.weight)

    # Identical deterministic hidden states are used for both controls.
    hidden = torch.randn(2, 24, 1024, dtype=torch.float32)
    with torch.inference_mode():
        reference_output = real_layer(hidden)

    # SumRA exact-SVD basis on an independently copied, actual pretrained matrix.
    sumra_base = copy.deepcopy(real_layer)
    start = time.perf_counter()
    sumra = SumRALinear(sumra_base, rank=16, strategy="greedy")
    sumra_svd_seconds = time.perf_counter() - start
    with torch.inference_mode():
        sumra_initial_output = sumra(hidden)
    if not torch.equal(reference_output, sumra_initial_output):
        raise AssertionError("Zero-initialized real-weight SumRA changed base output")

    sumra_gram = sumra.A @ sumra.A.transpose(0, 1)
    sumra_off_diag = sumra_gram - torch.diag(torch.diagonal(sumra_gram))
    sumra_max_off_diag = float(sumra_off_diag.abs().max().item())
    if sumra_max_off_diag > 1e-4:
        raise AssertionError("Real-weight SumRA basis rows are not numerically orthogonal")
    if sumra.A.requires_grad:
        raise AssertionError("SumRA A must remain a frozen buffer")
    if any(p.requires_grad for p in sumra.base_layer.parameters()):
        raise AssertionError("SumRA base-layer parameters must remain frozen")
    sumra_parameters = sum(
        int(p.numel()) for p in sumra.parameters() if p.requires_grad
    )
    if sumra_parameters != 16_384:
        raise AssertionError(f"Unexpected SumRA parameter count: {sumra_parameters}")
    sumra(hidden).sum().backward()
    if sumra.B.grad is None or not bool(torch.any(sumra.B.grad != 0).item()):
        raise AssertionError("SumRA trainable B did not receive a gradient")
    if any(p.grad is not None for p in sumra.base_layer.parameters()):
        raise AssertionError("Frozen SumRA base parameters received gradients")

    # Standard LoRA rank 8 has the same A+B parameter count on a square layer.
    lora_base = copy.deepcopy(real_layer)
    lora = LoRALinear(lora_base, rank=8)
    with torch.inference_mode():
        lora_initial_output = lora(hidden)
    if not torch.equal(reference_output, lora_initial_output):
        raise AssertionError("Zero-initialized LoRA changed base output")
    if not lora.A.requires_grad or not lora.B.requires_grad:
        raise AssertionError("LoRA A and B must both be trainable")
    if any(p.requires_grad for p in lora.base_layer.parameters()):
        raise AssertionError("LoRA base-layer parameters must remain frozen")
    lora_parameters = sum(
        int(p.numel()) for p in lora.parameters() if p.requires_grad
    )
    if lora_parameters != 16_384:
        raise AssertionError(f"Unexpected LoRA parameter count: {lora_parameters}")
    if lora_parameters != sumra_parameters:
        raise AssertionError("SumRA/LoRA parameter counts must match exactly")
    lora(hidden).sum().backward()
    if lora.B.grad is None or not bool(torch.any(lora.B.grad != 0).item()):
        raise AssertionError("LoRA trainable B did not receive a gradient")
    if any(p.grad is not None for p in lora.base_layer.parameters()):
        raise AssertionError("Frozen LoRA base parameters received gradients")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "PASS",
        "scope": "single real pretrained OmniASR projection; wrapper self-check only",
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "parameter_count_loaded": parameter_count,
            "device": "cpu",
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_threads": torch.get_num_threads(),
        },
        "target": {
            "module": TARGET_MODULE,
            "weight_shape": list(real_layer.weight.shape),
            "weight_sha256": real_weight_sha256,
        },
        "sumra": {
            "rank": 16,
            "strategy": "greedy",
            "trainable_parameters": sumra_parameters,
            "exact_svd_seconds": sumra_svd_seconds,
            "zero_init_preserves_base_output": True,
            "A_is_frozen_buffer": True,
            "base_layer_is_frozen": True,
            "B_receives_gradient": True,
            "max_abs_off_diagonal_A_gram": sumra_max_off_diag,
            "svd_components": sumra.metadata["svd_components"],
        },
        "lora": {
            "rank": 8,
            "trainable_parameters": lora_parameters,
            "zero_init_preserves_base_output": True,
            "A_and_B_are_trainable": True,
            "base_layer_is_frozen": True,
            "B_receives_gradient": True,
        },
        "matched_parameter_count": True,
        "original_model_modified": False,
        "training_performed": False,
        "audio_loaded": False,
        "limitations": [
            "Only one copied attention projection was wrapped; no full-model injection was run.",
            "No optimizer step, fine-tuning, ASR inference or quality gain was measured.",
            "The SumRA adapter is a separate paper-aligned control, not the missing original PRISM 0.2.6 kernel.",
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "target": TARGET_MODULE,
        "sumra_rank": 16,
        "lora_rank": 8,
        "sumra_parameters": sumra_parameters,
        "lora_parameters": lora_parameters,
        "svd_seconds": round(sumra_svd_seconds, 4),
        "max_abs_off_diagonal_A_gram": sumra_max_off_diag,
        "report": str(REPORT),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
