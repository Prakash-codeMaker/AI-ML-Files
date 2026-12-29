#!/usr/bin/env python3
"""Verify matched SumRA/LoRA wrappers against all six real OmniASR block linears.

Only copied projection modules from transformer block 0 are wrapped. The
backbone is not modified; no audio, training data, optimizer step or fine-tuning
is involved. This extends the prior q_proj-only check to attention and FFN
matrices (including the 4096x1024 / 1024x4096 projections).
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

MODEL_ID = "hf-audio/omniasr-ctc-300m-v2"
MODEL_REVISION = "fb9c4942543c9f3dbfa09df7d448618dd47cd1b5"
TARGET_MODULES = (
    "model.audio_tower.layers.0.attention.q_proj",
    "model.audio_tower.layers.0.attention.k_proj",
    "model.audio_tower.layers.0.attention.v_proj",
    "model.audio_tower.layers.0.attention.out_proj",
    "model.audio_tower.layers.0.feed_forward.intermediate_dense",
    "model.audio_tower.layers.0.feed_forward.output_dense",
)
REPORT = Path("reports/omniasr_real_weight_adapter_smoke.json")


def tensor_sha256(tensor) -> str:
    array = tensor.detach().cpu().contiguous().numpy()
    return hashlib.sha256(array.tobytes()).hexdigest()


def check_module(model, module_path, torch, SumRALinear, LoRALinear):
    base_layer = model.get_submodule(module_path)
    if not isinstance(base_layer, torch.nn.Linear):
        raise TypeError(f"{module_path} is not nn.Linear")

    in_features = int(base_layer.in_features)
    out_features = int(base_layer.out_features)
    rank_sumra = 16
    rank_lora = 8
    if min(in_features, out_features) < rank_sumra:
        raise ValueError(f"Target dimension too small for rank 16: {module_path}")

    hidden = torch.randn(2, 3, in_features, dtype=base_layer.weight.dtype)
    with torch.inference_mode():
        reference_output = base_layer(hidden)
    weight_hash = tensor_sha256(base_layer.weight)

    sumra_base = copy.deepcopy(base_layer)
    start = time.perf_counter()
    sumra = SumRALinear(sumra_base, rank=rank_sumra, strategy="greedy")
    svd_seconds = time.perf_counter() - start
    with torch.inference_mode():
        sumra_output = sumra(hidden)
    if not torch.equal(reference_output, sumra_output):
        raise AssertionError(f"{module_path}: zero-init SumRA changed base output")

    gram = sumra.A @ sumra.A.transpose(0, 1)
    off_diagonal = gram - torch.diag(torch.diagonal(gram))
    max_off_diagonal = float(off_diagonal.abs().max().item())
    if max_off_diagonal > 1e-4:
        raise AssertionError(f"{module_path}: SumRA basis rows are not orthogonal")
    if sumra.A.requires_grad:
        raise AssertionError(f"{module_path}: SumRA A must be a frozen buffer")
    if any(p.requires_grad for p in sumra.base_layer.parameters()):
        raise AssertionError(f"{module_path}: SumRA base parameters must be frozen")
    sumra_parameters = sum(
        int(p.numel()) for p in sumra.parameters() if p.requires_grad
    )
    expected_sumra = out_features * rank_sumra
    if sumra_parameters != expected_sumra:
        raise AssertionError(
            f"{module_path}: SumRA parameters {sumra_parameters}, expected {expected_sumra}"
        )
    sumra(hidden).sum().backward()
    if sumra.B.grad is None or not bool(torch.any(sumra.B.grad != 0).item()):
        raise AssertionError(f"{module_path}: SumRA B did not receive gradients")
    if any(p.grad is not None for p in sumra.base_layer.parameters()):
        raise AssertionError(f"{module_path}: frozen SumRA base received gradients")

    del sumra
    del sumra_base
    gc.collect()

    lora_base = copy.deepcopy(base_layer)
    lora = LoRALinear(lora_base, rank=rank_lora)
    with torch.inference_mode():
        lora_output = lora(hidden)
    if not torch.equal(reference_output, lora_output):
        raise AssertionError(f"{module_path}: zero-init LoRA changed base output")
    if not lora.A.requires_grad or not lora.B.requires_grad:
        raise AssertionError(f"{module_path}: LoRA A and B must be trainable")
    if any(p.requires_grad for p in lora.base_layer.parameters()):
        raise AssertionError(f"{module_path}: LoRA base parameters must be frozen")
    lora_parameters = sum(
        int(p.numel()) for p in lora.parameters() if p.requires_grad
    )
    expected_lora = (in_features + out_features) * rank_lora
    if lora_parameters != expected_lora:
        raise AssertionError(
            f"{module_path}: LoRA parameters {lora_parameters}, expected {expected_lora}"
        )
    # Rectangular FFN up/down projections are not parameter-matched individually.
    # Their paired aggregate is checked across the entire transformer block below.
    lora(hidden).sum().backward()
    if lora.B.grad is None or not bool(torch.any(lora.B.grad != 0).item()):
        raise AssertionError(f"{module_path}: LoRA B did not receive gradients")
    if any(p.grad is not None for p in lora.base_layer.parameters()):
        raise AssertionError(f"{module_path}: frozen LoRA base received gradients")

    result = {
        "module": module_path,
        "weight_shape": [out_features, in_features],
        "weight_sha256": weight_hash,
        "sumra_rank": rank_sumra,
        "sumra_trainable_parameters": sumra_parameters,
        "sumra_exact_svd_seconds": svd_seconds,
        "sumra_zero_init_preserves_base_output": True,
        "sumra_A_is_frozen_buffer": True,
        "sumra_base_is_frozen": True,
        "sumra_B_receives_gradient": True,
        "sumra_max_abs_off_diagonal_A_gram": max_off_diagonal,
        "lora_rank": rank_lora,
        "lora_trainable_parameters": lora_parameters,
        "lora_zero_init_preserves_base_output": True,
        "lora_A_and_B_are_trainable": True,
        "lora_base_is_frozen": True,
        "lora_B_receives_gradient": True,
        "matched_parameter_count": sumra_parameters == lora_parameters,
    }
    del lora
    del lora_base
    del hidden
    del reference_output
    gc.collect()
    return result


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

    module_results = []
    for index, module_path in enumerate(TARGET_MODULES, 1):
        print(f"[{index}/{len(TARGET_MODULES)}] Checking {module_path}...", flush=True)
        module_results.append(
            check_module(model, module_path, torch, SumRALinear, LoRALinear)
        )

    attention_results = [x for x in module_results if ".attention." in x["module"]]
    feed_forward_results = [x for x in module_results if ".feed_forward." in x["module"]]
    total_sumra = sum(x["sumra_trainable_parameters"] for x in module_results)
    total_lora = sum(x["lora_trainable_parameters"] for x in module_results)
    attention_sumra = sum(x["sumra_trainable_parameters"] for x in attention_results)
    attention_lora = sum(x["lora_trainable_parameters"] for x in attention_results)
    feed_forward_sumra = sum(x["sumra_trainable_parameters"] for x in feed_forward_results)
    feed_forward_lora = sum(x["lora_trainable_parameters"] for x in feed_forward_results)
    if attention_sumra != attention_lora:
        raise AssertionError("Attention projection aggregate SumRA/LoRA budget mismatch")
    if feed_forward_sumra != feed_forward_lora:
        raise AssertionError("Paired FFN up/down aggregate SumRA/LoRA budget mismatch")
    if total_sumra != total_lora:
        raise AssertionError("Layer-0 aggregate SumRA/LoRA budget mismatch")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "PASS",
        "scope": "all six real pretrained OmniASR block-0 linears; copied wrappers only",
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
        "target_block": 0,
        "target_module_count": len(module_results),
        "modules": module_results,
        "aggregate": {
            "sumra_rank": "16 per projection",
            "lora_rank": "8 per projection",
            "attention": {
                "sumra_trainable_parameters": attention_sumra,
                "lora_trainable_parameters": attention_lora,
                "matched_parameter_count": attention_sumra == attention_lora,
            },
            "feed_forward_up_down_pair": {
                "sumra_trainable_parameters": feed_forward_sumra,
                "lora_trainable_parameters": feed_forward_lora,
                "matched_parameter_count": feed_forward_sumra == feed_forward_lora,
                "note": "The up and down matrices differ individually; the paired block aggregate matches exactly."
            },
            "sumra_trainable_parameters": total_sumra,
            "lora_trainable_parameters": total_lora,
            "matched_parameter_count_at_block_scope": total_sumra == total_lora,
            "all_zero_init_checks_passed": True,
            "all_gradient_and_freeze_checks_passed": True,
            "all_sumra_orthogonality_checks_passed": True,
        },
        "original_model_modified": False,
        "training_performed": False,
        "audio_loaded": False,
        "limitations": [
            "Six copied block-0 projections only; no full-model adapter injection was run.",
            "No optimizer step, fine-tuning, ASR inference or quality gain was measured.",
            "The SumRA adapter is a separate paper-aligned control, not the missing original PRISM 0.2.6 kernel.",
        ],
    }
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "target_module_count": len(module_results),
        "sumra_trainable_parameters": total_sumra,
        "lora_trainable_parameters": total_lora,
        "matched_parameter_count_at_block_scope": total_sumra == total_lora,
        "attention_parameter_count": attention_sumra,
        "feed_forward_pair_parameter_count": feed_forward_sumra,
        "max_abs_off_diagonal_A_gram": max(
            x["sumra_max_abs_off_diagonal_A_gram"] for x in module_results
        ),
        "report": str(REPORT),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
