#!/usr/bin/env python3
"""Full-model CPU-only zero-init injection audit for SumRA and LoRA controls.

Tests the 22-layer uniform-matched schedule and the 24-layer DAMA-inspired
U schedule. It loads the exact pinned OmniASR checkpoint, wraps every target
block projection, verifies actual trainable parameter counts against live
module dimensions, and checks full-model logits are unchanged at zero init.

The forward check uses one deterministic synthetic waveform only. No corpus,
training data, optimizer step, fine-tuning or quality evaluation is involved.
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
SCHEDULES = ("uniform_matched", "dama_inspired_u")
METHODS = ("sumra", "lora")
REPORT = Path("reports/omniasr_full_adapter_injection_smoke.json")
SAMPLE_RATE = 16_000
SAMPLE_SECONDS = 3
MODEL_PARAMETER_COUNT = 325_982_768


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

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    waveform = (
        np.random.standard_normal(SAMPLE_RATE * SAMPLE_SECONDS).astype(np.float32)
        * 0.01
    )
    inputs = processor(
        waveform,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
    )

    results = {}
    for schedule in SCHEDULES:
        results[schedule] = {}
        for method in METHODS:
            print(f"Loading OmniASR for {schedule}/{method}...", flush=True)
            model = load_model(torch)
            loaded_count = sum(int(p.numel()) for p in model.parameters())
            if loaded_count != MODEL_PARAMETER_COUNT:
                raise AssertionError(
                    f"Loaded parameter count changed: expected {MODEL_PARAMETER_COUNT}, "
                    f"received {loaded_count}"
                )

            with torch.inference_mode():
                baseline_logits = model(**inputs).logits.detach().cpu()

            print(f"Injecting {method} using {schedule}...", flush=True)
            injection_start = time.perf_counter()
            injection_report = inject_omniasr_adapters(
                model,
                method=method,
                schedule=schedule,
                sumra_strategy="greedy",
            )
            injection_seconds = time.perf_counter() - injection_start

            expected_budget = expected_trainable_parameters(method, schedule)
            if injection_report["status"] != "PASS":
                raise AssertionError(f"{schedule}/{method} injection did not report PASS")
            if injection_report["expected_trainable_parameters_from_loaded_shapes"] != expected_budget:
                raise AssertionError(f"{schedule}/{method} loaded-shape budget mismatch")
            if injection_report["actual_trainable_parameters"] != expected_budget:
                raise AssertionError(f"{schedule}/{method} trainable count mismatch")
            expected_module_count = 132 if schedule == "uniform_matched" else 144
            if injection_report["target_module_count"] != expected_module_count:
                raise AssertionError(
                    f"{schedule}/{method}: expected {expected_module_count} modules, "
                    f"received {injection_report['target_module_count']}"
                )
            if not injection_report["ctc_head_frozen"]:
                raise AssertionError(f"{schedule}/{method}: CTC head was not frozen")
            if not injection_report["subsampling_projection_frozen"]:
                raise AssertionError(f"{schedule}/{method}: subsampling projection was not frozen")
            if injection_report["unexpected_trainable_parameters"]:
                raise AssertionError(f"{schedule}/{method}: unexpected trainable parameters")

            print(f"Checking full-model zero-init equivalence for {schedule}/{method}...", flush=True)
            with torch.inference_mode():
                adapted_logits = model(**inputs).logits.detach().cpu()
            max_abs_difference = float(
                (baseline_logits - adapted_logits).abs().max().item()
            )
            if max_abs_difference > 1e-6:
                raise AssertionError(
                    f"{schedule}/{method}: zero-init changed full-model logits "
                    f"(max abs diff={max_abs_difference})"
                )

            results[schedule][method] = {
                "status": "PASS",
                "target_module_count": injection_report["target_module_count"],
                "actual_trainable_parameters": injection_report["actual_trainable_parameters"],
                "expected_trainable_parameters": expected_budget,
                "fraction_percent": expected_budget / MODEL_PARAMETER_COUNT * 100,
                "injection_seconds": injection_seconds,
                "max_abs_full_model_logit_difference_at_initialization": max_abs_difference,
                "ctc_head_frozen": injection_report["ctc_head_frozen"],
                "subsampling_projection_frozen": injection_report["subsampling_projection_frozen"],
                "all_non_adapter_parameters_frozen": injection_report["all_non_adapter_parameters_frozen"],
                "unexpected_trainable_parameters": injection_report["unexpected_trainable_parameters"],
                "rank_by_layer": injection_report["rank_by_layer"],
                "target_module_paths": injection_report["target_module_paths"],
                "module_shapes": injection_report["module_shapes"],
                "sumra_strategy": "greedy" if method == "sumra" else None,
                "method_label": (
                    "paper-aligned SumRA control"
                    if method == "sumra"
                    else "standard LoRA control"
                ),
                "schedule_label": (
                    "uniform matched control"
                    if schedule == "uniform_matched"
                    else "DAMA-inspired OmniASR U schedule; not paper-faithful DAMA"
                ),
            }
            del model
            del baseline_logits
            del adapted_logits
            gc.collect()

        sumra_count = results[schedule]["sumra"]["actual_trainable_parameters"]
        lora_count = results[schedule]["lora"]["actual_trainable_parameters"]
        if sumra_count != lora_count:
            raise AssertionError(f"{schedule}: SumRA and LoRA budgets do not match")

    summary = {}
    for schedule in SCHEDULES:
        sumra = results[schedule]["sumra"]
        lora = results[schedule]["lora"]
        summary[schedule] = {
            "sumra_trainable_parameters": sumra["actual_trainable_parameters"],
            "lora_trainable_parameters": lora["actual_trainable_parameters"],
            "matched_parameter_count": (
                sumra["actual_trainable_parameters"] == lora["actual_trainable_parameters"]
            ),
            "target_modules_per_method": sumra["target_module_count"],
            "budget_percent": sumra["fraction_percent"],
            "max_abs_logit_diff_sumra": sumra["max_abs_full_model_logit_difference_at_initialization"],
            "max_abs_logit_diff_lora": lora["max_abs_full_model_logit_difference_at_initialization"],
        }

    report = {
        "status": "PASS",
        "scope": "full-model CPU-only injection and zero-init equivalence for both matched schedules",
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "parameter_count": MODEL_PARAMETER_COUNT,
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
        "schedule_summary": summary,
        "results": results,
        "training_performed": False,
        "optimizer_step_performed": False,
        "real_audio_or_dataset_loaded": False,
        "quality_gain_claimed": False,
        "limitations": [
            "This validates module replacement, freeze policy, trainable counts and zero-init equivalence only.",
            "No optimizer step, gradient update or fine-tuning was performed in this full-model test.",
            "No real audio WER/CER or adaptation benefit was measured.",
            "The U schedule is a DAMA-inspired OmniASR ablation, not a faithful reproduction of the Whisper-based DAMA paper.",
            "SumRA/LoRA controls are not the missing original SOVEREIGN PRISM 0.2.6 kernel.",
        ],
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "schedule_summary": summary,
        "report": str(REPORT),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
