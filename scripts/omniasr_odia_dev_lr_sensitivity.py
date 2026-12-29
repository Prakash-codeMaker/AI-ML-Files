#!/usr/bin/env python3
"""DEV-only Odia SumRA learning-rate sensitivity; deliberately never reads TEST."""
from __future__ import annotations

import importlib.util
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRAINING_SCRIPT = ROOT / "scripts" / "omniasr_odia_adapter_training_pilot.py"
OUTPUT = Path("reports/omniasr_odia_dev_lr_sensitivity.json")
SUMRA_RATES = (1e-4, 5e-5, 2e-5)
LORA_REFERENCE_RATE = 1e-4


def load_training_module():
    spec = importlib.util.spec_from_file_location("sovereign_odia_train_module", TRAINING_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load the shared Odia training implementation")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    import numpy as np
    import regex
    import soundfile
    import torch
    from transformers import AutoProcessor

    pilot = load_training_module()
    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("DEV sensitivity must use CPU only")
    np.random.seed(pilot.TRAINING_SEED)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    print("Loading pinned processor and existing TRAIN/DEV-only sample...", flush=True)
    processor = AutoProcessor.from_pretrained(
        pilot.MODEL_ID,
        revision=pilot.MODEL_REVISION,
    )
    train_rows, train_rows_seen, train_unique = pilot.sample_unique_sentences(
        "train", pilot.TRAIN_SENTENCES, pilot.TRAIN_SAMPLE_SEED, soundfile
    )
    dev_rows, dev_rows_seen, dev_unique = pilot.sample_unique_sentences(
        "validation", pilot.DEV_SENTENCES, pilot.DEV_SAMPLE_SEED, soundfile
    )
    train_ids = {x["sentence_id"] for x in train_rows}
    dev_ids = {x["sentence_id"] for x in dev_rows}
    train_hashes = {x["audio_sha256"] for x in train_rows}
    dev_hashes = {x["audio_sha256"] for x in dev_rows}
    train_texts = {x["text"] for x in train_rows}
    dev_texts = {x["text"] for x in dev_rows}
    if train_ids & dev_ids or train_hashes & dev_hashes or train_texts & dev_texts:
        raise RuntimeError("TRAIN/DEV sample overlap detected")

    print("Evaluating frozen base on DEV only...", flush=True)
    base_model = pilot.load_model(torch)
    base_dev, _ = pilot.evaluate(base_model, processor, dev_rows, regex, torch)
    del base_model
    import gc
    gc.collect()

    results = {}
    run_order = [("sumra", rate) for rate in SUMRA_RATES]
    run_order.append(("lora_reference", LORA_REFERENCE_RATE))

    for label, learning_rate in run_order:
        method = "sumra" if label == "sumra" else "lora"
        print(
            f"Running DEV sensitivity arm {label}; lr={learning_rate:g}; "
            f"{pilot.TRAIN_STEPS} updates; no TEST split will be opened.",
            flush=True,
        )
        pilot.LEARNING_RATE = learning_rate
        pilot.MAX_GRAD_NORM = 1.0
        outcome = pilot.train_adapter(
            method,
            train_rows,
            dev_rows,
            processor,
            torch,
            regex,
        )
        results[label] = {
            "method": method,
            "learning_rate": learning_rate,
            "steps": pilot.TRAIN_STEPS,
            "training_seed": pilot.TRAINING_SEED,
            "trainable_parameters": outcome["trainable_parameters"],
            "target_module_count": outcome["target_module_count"],
            "training_seconds": outcome["train_seconds"],
            "training_loss_first_5_mean": statistics.mean(outcome["train_losses"][:5]),
            "training_loss_last_5_mean": statistics.mean(outcome["train_losses"][-5:]),
            "training_loss_full_mean": statistics.mean(outcome["train_losses"]),
            "gradient_diagnostics": outcome["gradient_diagnostics"],
            "dev_metrics": outcome["dev_metrics"],
        }
        del outcome["model"]
        del outcome["state"]
        del outcome["dev_predictions"]
        del outcome
        gc.collect()

    report = {
        "status": "PASS",
        "experiment_type": "Odia_DEV_only_learning_rate_sensitivity",
        "purpose": (
            "Diagnose whether the first SumRA pilot's high preclip gradient norms "
            "and DEV underperformance respond to a smaller learning rate."
        ),
        "data": {
            "dataset_id": pilot.DATASET_ID,
            "dataset_config": pilot.DATASET_CONFIG,
            "dataset_revision": pilot.DATASET_REVISION,
            "model_id": pilot.MODEL_ID,
            "model_revision": pilot.MODEL_REVISION,
            "train_rows_scanned": train_rows_seen,
            "train_unique_sentence_ids_available": train_unique,
            "train_sample_count": len(train_rows),
            "dev_rows_scanned": dev_rows_seen,
            "dev_unique_sentence_ids_available": dev_unique,
            "dev_sample_count": len(dev_rows),
            "train_dev_sentence_id_overlap": len(train_ids & dev_ids),
            "train_dev_source_audio_hash_overlap": len(train_hashes & dev_hashes),
            "train_dev_normalized_transcript_overlap": len(train_texts & dev_texts),
            "publisher_test_split_read": False,
            "test_recordings_loaded": 0,
        },
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "transformers": __import__("transformers").__version__,
            "datasets": __import__("datasets").__version__,
            "device": "cpu",
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_threads": torch.get_num_threads(),
        },
        "training_contract": {
            "same_fixed_train_rows_and_order_per_arm": True,
            "same_initialization_seed_per_arm": True,
            "same_update_budget_per_arm": pilot.TRAIN_STEPS,
            "optimizer": "AdamW",
            "batch_size": 1,
            "weight_decay": 0.0,
            "max_grad_norm": 1.0,
            "sumra_learning_rates": list(SUMRA_RATES),
            "lora_reference_learning_rate": LORA_REFERENCE_RATE,
            "selection_metric": "DEV WER/CER and stability diagnostics only",
            "held_out_test_access": "prohibited and not performed",
        },
        "frozen_base_dev_metrics": base_dev,
        "arms": results,
        "interpretation_limits": [
            "One seed and 40 updates per arm; this is an optimization sensitivity pilot, not a final comparison.",
            "DEV has 24 recordings; do not claim generalization from this small set.",
            "No publisher TEST rows were loaded or evaluated.",
            "Changing the learning rate is a method-specific hyperparameter; do not compare this pilot as a parameter-free proof that one method is better.",
            "The selected learning rate requires a new untouched speaker-grouped test before any final quality claim.",
        ],
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "test_rows_read": report["data"]["test_recordings_loaded"],
        "frozen_base_dev": base_dev,
        "arms": {
            key: {
                "learning_rate": value["learning_rate"],
                "dev_wer": value["dev_metrics"]["micro_wer"],
                "dev_grapheme_cer": value["dev_metrics"]["micro_grapheme_cer"],
                "gradient_diagnostics": value["gradient_diagnostics"],
            }
            for key, value in results.items()
        },
        "report": str(OUTPUT),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
