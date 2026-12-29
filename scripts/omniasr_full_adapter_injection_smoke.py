#!/usr/bin/env python3
"""Inject matched SumRA and LoRA controls into the full pinned OmniASR backbone.

Runs on a standard CPU-only public GitHub runner. It checks all 132 selected
linear modules in the 22-layer uniform-control schedule, verifies exact
trainable parameter counts against loaded tensor shapes, and confirms that
zero-initialized adapters leave full-model logits unchanged on synthetic audio.

No real corpus, teacher, optimizer step, fine-tuning or ASR quality evaluation
is involved. The generated waveform is only a software-equivalence fixture.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL_ID = "hf-audio/omniasr-ctc-300m-v2"
MODEL_REVISION = "fb9c4942543c9f3dbfa09df7d448618dd47cd1b5"
SCHEDULE = "uniform_matched"
REPORT = Path("reports/omniasr_full_adapter_injection_smoke.json")
SAMPLE_RATE = 16_000
SAMPLE_SECONDS = 3


def load_model(torch):
    from transformers import AutoModelForCTC
    model = AutoModelForCTC.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to("cpu")
    model.eval()
    return model


def main() -> int:
    import torch
    from transformers import AutoProcessor
    from sovereign_speech_lab.omniasr_adapter_injection import (
        expected_trainable_parameters,
        inject_omniasr_adapters,
    )

    if torch.cuda.is_available():
        raise RuntimeError("The full adapter smoke test must remain CPU-only.")
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261229)
    np.random.seed(20261229)

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
    )
    # This deterministic synthetic waveform is solely a model-forward fixture.
    waveform = (
        np.random.standard_normal(SAMPLE_RATE * SAMPLE_SECONDS).astype(np.float32)
        * 0.01
    )
    inputs = processor(
        waveform,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
    )

    parameter_count = 325_982_768
    expected_budget = expected_trainable_parameters("sumra", SCHEDULE)
    if expected_budget != 3_244_032:
        raise AssertionError(f"Unexpected predeclared matched budget: {expected_budget}")

    results = {}
    for method in ("sumra", "lora"):
        print(f"Loading pinned OmniASR for full {method} injection...", flush=True)
        model = load_model(torch)
        loaded_count = sum(int(p.numel()) for p in model.parameters())
        if loaded_count != parameter_count:
            raise AssertionError(
                f"Loaded parameter count changed: expected {parameter_count}, "
                f"received {loaded_count}"
            )

        with torch.inference_mode():
            baseline_logits = model(**inputs).logits.detach().cpu()

        print(f"Injecting {method} into the 22 selected transformer blocks...", flush=True)
        injection_start = time.perf_counter()
        injection_report = inject_omniasr_adapters(
            model,
            method=method,
            schedule=SCHEDULE,
            sumra_strategy="greedy",
        )
        injection_seconds = time.perf_counter() - injection_start

        if injection_report["status"] != "PASS":
            raise AssertionError(f"{method} injection did not report PASS")
        if injection_report["target_module_count"] != 132:
            raise AssertionError(
                f"{method}: expected 132 wrapped modules, received "
                f"{injection_report['target_module_count']}"
            )
        if injection_report["actual_trainable_parameters"] != expected_budget:
            raise AssertionError(
                f"{method}: incorrect trainable parameter count "
                f"{injection_report['actual_trainable_parameters']}"
            )
        if not injection_report["ctc_head_frozen"]:
            raise AssertionError(f"{method}: CTC head was not frozen")
        if not injection_report["subsampling_projection_frozen"]:
            raise AssertionError(f"{method}: subsampling projection was not frozen")
        if injection_report["unexpected_trainable_parameters"]:
            raise AssertionError(f"{method}: unexpected trainable tensors detected")

        print(f"Checking full-model zero-init equivalence for {method}...", flush=True)
        with torch.inference_mode():
            adapted_logits = model(**inputs).logits.detach().cpu()
        max_abs_logit_difference = float(
            (baseline_logits - adapted_logits).abs().max().item()
        )
        if max_abs_logit_difference > 1e-6:
            raise AssertionError(
                f"{method}: zero-init changed full-model logits; "
                f"max abs diff={max_abs_logit_difference}"
            )

        results[method] = {
            "status": "PASS",
            "schedule": SCHEDULE,
            "sumra_strategy": "greedy" if method == "sumra" else None,
            "target_module_count": injection_report["target_module_count"],
            "actual_trainable_parameters": injection_report["actual_trainable_parameters"],
            "expected_trainable_parameters": expected_budget,
            "injection_seconds": injection_seconds,
            "max_abs_full_model_logit_difference_at_initialization": max_abs_logit_difference,
            "ctc_head_frozen": injection_report["ctc_head_frozen"],
            "subsampling_projection_frozen": injection_report["subsampling_projection_frozen"],
            "all_non_adapter_parameters_frozen": injection_report["all_non_adapter_parameters_frozen"],
            "unexpected_trainable_parameters": injection_report["unexpected_trainable_parameters"],
            "rank_by_layer": injection_report["rank_by_layer"],
            "target_module_paths": injection_report["target_module_paths"],
            "module_shapes": injection_report["module_shapes"],
        }
        del model
        del baseline_logits
        del adapted_logits
        gc.collect()

    if results["sumra"]["actual_trainable_parameters"] != results["lora"]["actual_trainable_parameters"]:
        raise AssertionError("Full-model SumRA and LoRA parameter budgets differ")
    if results["sumra"]["target_module_paths"] != results["lora"]["target_module_paths"]:
        raise AssertionError("SumRA and LoRA targeted different module paths")

    report = {
        "status": "PASS",
        "scope": "full 22-layer uniform-control adapter injection; synthetic full-model forward only",
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "parameter_count": parameter_count,
            "device": "cpu",
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_threads": torch.get_num_threads(),
        },
        "input_fixture": {
            "type": "synthetic deterministic Gaussian waveform",
            "sample_rate_hz": SAMPLE_RATE,
            "duration_seconds": SAMPLE_SECONDS,
            "audio_uploaded": False,
            "real_speech_evaluation": False,
        },
        "matched_parameter_budget": {
            "fraction_of_full_model": expected_budget / parameter_count,
            "fraction_percent": expected_budget / parameter_count * 100,
            "sumra": results["sumra"]["actual_trainable_parameters"],
            "lora": results["lora"]["actual_trainable_parameters"],
            "matched_exactly": True,
        },
        "results": results,
        "training_performed": False,
        "optimizer_step_performed": False,
        "real_audio_or_dataset_loaded": False,
        "quality_gain_claimed": False,
        "limitations": [
            "This validates module replacement, freeze policy, trainable counts and zero-init equivalence only.",
            "No backward/update step was performed in this full-model test.",
            "No real audio WER/CER or adaptation benefit was measured.",
            "This is SumRA/LoRA control code; it is not a restoration of the missing original SOVEREIGN PRISM 0.2.6 kernel.",
        ],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "wrapped_modules_per_method": results["sumra"]["target_module_count"],
        "sumra_trainable_parameters": results["sumra"]["actual_trainable_parameters"],
        "lora_trainable_parameters": results["lora"]["actual_trainable_parameters"],
        "fraction_percent": report["matched_parameter_budget"]["fraction_percent"],
        "sumra_max_logit_diff": results["sumra"]["max_abs_full_model_logit_difference_at_initialization"],
        "lora_max_logit_diff": results["lora"]["max_abs_full_model_logit_difference_at_initialization"],
        "report": str(REPORT),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
