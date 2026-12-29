#!/usr/bin/env python3
"""Small real-data Odia SumRA-vs-LoRA adaptation pilot on pinned OmniASR.

Uses FLEURS TRAIN and VALIDATION only for training/diagnostics. The fixed
50-recording publisher TEST sample is loaded only after both adapters are
trained and frozen. Training budgets and optimizer updates are matched.

This is a one-seed read-speech pilot, not a speaker-disjoint/spontaneous-speech
benchmark or a final PRISM experiment.
"""
from __future__ import annotations

import gc
import hashlib
import io
import json
import math
import os
import random
import statistics
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sovereign_speech_lab.omniasr_adapter_injection import inject_omniasr_adapters

MODEL_ID = "hf-audio/omniasr-ctc-300m-v2"
MODEL_REVISION = "fb9c4942543c9f3dbfa09df7d448618dd47cd1b5"
DATASET_ID = "google/fleurs"
DATASET_CONFIG = "or_in"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
DATASET_LICENSE = "CC-BY-4.0"
SAMPLE_RATE = 16_000
TRAIN_SENTENCES = 64
DEV_SENTENCES = 24
TEST_RECORDINGS = 50
TRAIN_STEPS = 40
LEARNING_RATE = 1e-4
MAX_GRAD_NORM = 1.0
TRAINING_SEED = 13
TRAIN_SAMPLE_SEED = 20261229
DEV_SAMPLE_SEED = 20261258
TEST_SAMPLE_SEED = 20264256  # 20261229 + 3 * 1009, matching the pinned four-language Odia sample
BOOTSTRAP_REPS = 2_000
REPORT_DIR = Path("reports/omniasr_odia_adapter_training_pilot")


def normalize_text(value: str) -> str:
    """NFC/casefold and punctuation removal; preserve Indic script and marks."""
    value = unicodedata.normalize("NFC", str(value)).casefold()
    chars = []
    for char in value:
        if unicodedata.category(char).startswith("P"):
            continue
        chars.append(" " if char.isspace() else char)
    return " ".join("".join(chars).split())


def levenshtein(ref: list[str], hyp: list[str]) -> int:
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(
                previous[j - 1] + (r != h),
                current[j - 1] + 1,
                previous[j] + 1,
            ))
        previous = current
    return previous[-1]


def words(value: str) -> list[str]:
    normalized = normalize_text(value)
    return normalized.split() if normalized else []


def graphemes(value: str, regex) -> list[str]:
    return regex.findall(r"\X", normalize_text(value))


def audio_record(row: dict[str, Any], soundfile) -> dict[str, Any]:
    audio = row.get("audio")
    if not isinstance(audio, dict):
        raise ValueError("FLEURS row does not expose the expected audio dictionary")
    raw = audio.get("bytes")
    path = audio.get("path")
    if raw is not None:
        array, rate = soundfile.read(io.BytesIO(raw), dtype="float32")
        source_hash = hashlib.sha256(bytes(raw)).hexdigest()
    elif path and Path(str(path)).is_file():
        path = Path(str(path))
        array, rate = soundfile.read(str(path), dtype="float32")
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        source_hash = digest.hexdigest()
    else:
        raise ValueError("FLEURS stream did not provide readable local audio bytes")
    if getattr(array, "ndim", 1) == 2:
        array = array.mean(axis=1)
    if int(rate) != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio; received {rate} Hz")
    if len(array) == 0:
        raise ValueError("Empty audio")
    text = normalize_text(str(row.get("transcription", "")))
    if not text:
        raise ValueError(f"FLEURS row {row.get('id')} has an empty normalized transcript")
    return {
        "sentence_id": int(row["id"]),
        "audio": array,
        "audio_sha256": source_hash,
        "text": text,
        "duration_seconds": len(array) / SAMPLE_RATE,
    }


def stream_dataset(split: str):
    from datasets import Audio, load_dataset
    ds = load_dataset(
        DATASET_ID,
        DATASET_CONFIG,
        split=split,
        revision=DATASET_REVISION,
        streaming=True,
    )
    return ds.cast_column("audio", Audio(decode=False))


def sample_unique_sentences(split: str, count: int, seed: int, soundfile):
    """Deterministic reservoir over distinct publisher sentence IDs."""
    rng = random.Random(seed)
    reservoir: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    rows_seen = 0
    for row in stream_dataset(split):
        rows_seen += 1
        sentence_id = int(row["id"])
        if sentence_id in seen_ids:
            continue
        seen_ids.add(sentence_id)
        prepared = audio_record(row, soundfile)
        if len(reservoir) < count:
            reservoir.append(prepared)
        else:
            slot = rng.randrange(len(seen_ids))
            if slot < count:
                reservoir[slot] = prepared
    if len(reservoir) < count:
        raise ValueError(
            f"Requested {count} distinct sentence IDs from {split}; found {len(reservoir)} "
            f"after reading {rows_seen} publisher rows"
        )
    reservoir.sort(key=lambda item: item["sentence_id"])
    return reservoir, rows_seen, len(seen_ids)


def sample_test_recordings(count: int, seed: int, soundfile):
    """Match the prior FLEURS baseline's row-level seeded reservoir exactly."""
    rng = random.Random(seed)
    reservoir: list[dict[str, Any]] = []
    rows_seen = 0
    for row in stream_dataset("test"):
        rows_seen += 1
        prepared = audio_record(row, soundfile)
        if rows_seen <= count:
            reservoir.append(prepared)
        else:
            slot = rng.randrange(rows_seen)
            if slot < count:
                reservoir[slot] = prepared
    if len(reservoir) != count:
        raise ValueError(f"Expected {count} publisher TEST recordings; got {len(reservoir)}")
    reservoir.sort(key=lambda item: item["sentence_id"])
    return reservoir, rows_seen


def audit_split_separation(train, dev, test) -> dict[str, Any]:
    train_ids = {x["sentence_id"] for x in train}
    dev_ids = {x["sentence_id"] for x in dev}
    test_ids = {x["sentence_id"] for x in test}
    train_text = {x["text"] for x in train}
    dev_text = {x["text"] for x in dev}
    test_text = {x["text"] for x in test}
    train_audio = {x["audio_sha256"] for x in train}
    dev_audio = {x["audio_sha256"] for x in dev}
    test_audio = {x["audio_sha256"] for x in test}
    intersections = {
        "train_dev_sentence_ids": sorted(train_ids & dev_ids),
        "train_test_sentence_ids": sorted(train_ids & test_ids),
        "dev_test_sentence_ids": sorted(dev_ids & test_ids),
        "train_dev_transcripts": len(train_text & dev_text),
        "train_test_transcripts": len(train_text & test_text),
        "dev_test_transcripts": len(dev_text & test_text),
        "train_dev_audio_hashes": len(train_audio & dev_audio),
        "train_test_audio_hashes": len(train_audio & test_audio),
        "dev_test_audio_hashes": len(dev_audio & test_audio),
    }
    if any(intersections[key] for key in intersections):
        raise RuntimeError(f"FLEURS split overlap detected: {intersections}")
    return {
        "status": "PASS",
        "train_unique_sentence_ids": len(train_ids),
        "dev_unique_sentence_ids": len(dev_ids),
        "test_recordings": len(test),
        "test_unique_sentence_ids": len(test_ids),
        "unique_audio_hashes_across_splits": len(train_audio | dev_audio | test_audio),
        "intersections": intersections,
    }


def load_model(torch):
    from transformers import AutoModelForCTC
    model = AutoModelForCTC.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to("cpu")
    return model


def processor_inputs(processor, row: dict[str, Any], *, include_text: bool):
    if include_text:
        batch = processor(
            audio=[row["audio"]],
            text=[row["text"]],
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )
    else:
        batch = processor(
            [row["audio"]],
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )
    return batch


def train_adapter(method: str, train_rows, dev_rows, processor, torch, regex):
    import numpy as np
    random.seed(TRAINING_SEED)
    np.random.seed(TRAINING_SEED)
    torch.manual_seed(TRAINING_SEED)
    model = load_model(torch)
    model.eval()
    inject_report = inject_omniasr_adapters(
        model,
        method=method,
        schedule="uniform_matched",
        sumra_strategy="greedy",
    )
    trainable = [p for p in model.parameters() if p.requires_grad]
    if sum(int(p.numel()) for p in trainable) != 3_244_032:
        raise RuntimeError(f"{method} adapter count is not the matched 3,244,032")
    optimizer = torch.optim.AdamW(
        trainable,
        lr=LEARNING_RATE,
        weight_decay=0.0,
    )
    order = list(range(len(train_rows)))
    random.Random(TRAINING_SEED).shuffle(order)
    history: list[float] = []
    preclip_gradient_norms: list[float] = []
    start = time.perf_counter()
    model.train()
    for step in range(TRAIN_STEPS):
        row = train_rows[order[step % len(order)]]
        batch = processor_inputs(processor, row, include_text=True)
        batch.to(model.device, dtype=model.dtype)
        optimizer.zero_grad(set_to_none=True)
        output = model(**batch)
        loss = output.loss
        if loss is None or not bool(torch.isfinite(loss).item()):
            raise FloatingPointError(
                f"{method} returned a non-finite CTC loss at update {step + 1}"
            )
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, MAX_GRAD_NORM)
        if not bool(torch.isfinite(grad_norm).item()):
            raise FloatingPointError(
                f"{method} produced a non-finite gradient norm at update {step + 1}"
            )
        preclip_gradient_norms.append(float(grad_norm.detach().cpu().item()))
        optimizer.step()
        history.append(float(loss.detach().cpu().item()))
        if (step + 1) % 10 == 0:
            print(
                f"[{method}] update {step + 1}/{TRAIN_STEPS}; "
                f"loss={history[-1]:.5f}; grad_norm={float(grad_norm):.4f}",
                flush=True,
            )
    train_seconds = time.perf_counter() - start
    model.eval()

    # DEV is diagnostic only in this fixed-budget pilot; no hyperparameter selection.
    dev_result, dev_rows_report = evaluate(model, processor, dev_rows, regex, torch)
    state = {
        name: parameter.detach().cpu().contiguous()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    return {
        "model": model,
        "state": state,
        "trainable_parameters": inject_report["actual_trainable_parameters"],
        "target_module_count": inject_report["target_module_count"],
        "train_losses": history,
        "preclip_gradient_norms": preclip_gradient_norms,
        "gradient_diagnostics": {
            "mean_preclip_gradient_norm": statistics.mean(preclip_gradient_norms),
            "median_preclip_gradient_norm": statistics.median(preclip_gradient_norms),
            "max_preclip_gradient_norm": max(preclip_gradient_norms),
            "clip_fraction": sum(x > MAX_GRAD_NORM for x in preclip_gradient_norms) / max(1, len(preclip_gradient_norms)),
            "clip_threshold": MAX_GRAD_NORM,
            "norm_semantics": "clip_grad_norm_ return value: total norm before clipping",
        },
        "train_seconds": train_seconds,
        "dev_metrics": dev_result,
        "dev_predictions": dev_rows_report,
    }


def evaluate(model, processor, rows, regex, torch):
    model.eval()
    results = []
    total_word_errors = total_ref_words = 0
    total_graph_errors = total_ref_graphs = 0
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            batch = processor_inputs(processor, row, include_text=False)
            batch.to(model.device, dtype=model.dtype)
            logits = model(**batch).logits
            prediction = processor.batch_decode(
                torch.argmax(logits, dim=-1),
                skip_special_tokens=True,
            )[0]
            ref_words = words(row["text"])
            hyp_words = words(prediction)
            ref_graphs = graphemes(row["text"], regex)
            hyp_graphs = graphemes(prediction, regex)
            word_errors = levenshtein(ref_words, hyp_words)
            graph_errors = levenshtein(ref_graphs, hyp_graphs)
            total_word_errors += word_errors
            total_ref_words += len(ref_words)
            total_graph_errors += graph_errors
            total_ref_graphs += len(ref_graphs)
            results.append({
                "sentence_id": row["sentence_id"],
                "reference": row["text"],
                "prediction": prediction,
                "word_errors": word_errors,
                "reference_words": len(ref_words),
                "grapheme_errors": graph_errors,
                "reference_graphemes": len(ref_graphs),
            })
            if index % 10 == 0:
                print(f"Evaluation progress {index}/{len(rows)}", flush=True)
    metrics = {
        "recordings": len(rows),
        "sentence_id_groups": len({x["sentence_id"] for x in rows}),
        "micro_wer": total_word_errors / max(1, total_ref_words),
        "micro_grapheme_cer": total_graph_errors / max(1, total_ref_graphs),
        "word_errors": total_word_errors,
        "reference_words": total_ref_words,
        "grapheme_errors": total_graph_errors,
        "reference_graphemes": total_ref_graphs,
    }
    return metrics, results


def metric_from_indices(results, indices):
    word_errors = sum(results[i]["word_errors"] for i in indices)
    ref_words = sum(results[i]["reference_words"] for i in indices)
    graph_errors = sum(results[i]["grapheme_errors"] for i in indices)
    ref_graphs = sum(results[i]["reference_graphemes"] for i in indices)
    return (
        word_errors / max(1, ref_words),
        graph_errors / max(1, ref_graphs),
    )


def paired_sentence_bootstrap(base_results, adapted_results, reps: int, seed: int):
    if len(base_results) != len(adapted_results):
        raise ValueError("Paired evaluation result lengths differ")
    if [x["sentence_id"] for x in base_results] != [
        x["sentence_id"] for x in adapted_results
    ]:
        raise ValueError("Paired evaluation sentence IDs do not align")
    groups: dict[int, list[int]] = {}
    for index, row in enumerate(base_results):
        groups.setdefault(row["sentence_id"], []).append(index)
    group_ids = sorted(groups)
    rng = random.Random(seed)
    base_wer_samples = []
    adapted_wer_samples = []
    delta_wer_samples = []
    base_cer_samples = []
    adapted_cer_samples = []
    delta_cer_samples = []
    for _ in range(reps):
        selected = [rng.choice(group_ids) for _ in group_ids]
        indices = [i for group_id in selected for i in groups[group_id]]
        base_wer, base_cer = metric_from_indices(base_results, indices)
        adapted_wer, adapted_cer = metric_from_indices(adapted_results, indices)
        base_wer_samples.append(base_wer)
        adapted_wer_samples.append(adapted_wer)
        delta_wer_samples.append(adapted_wer - base_wer)
        base_cer_samples.append(base_cer)
        adapted_cer_samples.append(adapted_cer)
        delta_cer_samples.append(adapted_cer - base_cer)

    def ci(values):
        values.sort()
        return [
            values[int(0.025 * (len(values) - 1))],
            values[int(0.975 * (len(values) - 1))],
        ]

    return {
        "resampling_unit": "publisher sentence_id group (not speaker)",
        "group_count": len(group_ids),
        "bootstrap_replicates": reps,
        "sumra_or_lora_minus_base": {
            "wer_delta": ci(delta_wer_samples),
            "grapheme_cer_delta": ci(delta_cer_samples),
        },
        "base_wer_ci": ci(base_wer_samples),
        "adapted_wer_ci": ci(adapted_wer_samples),
        "base_grapheme_cer_ci": ci(base_cer_samples),
        "adapted_grapheme_cer_ci": ci(adapted_cer_samples),
    }


def main() -> int:
    import numpy as np
    import regex
    import soundfile
    import torch
    from transformers import AutoProcessor

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("This pilot must use CPU only.")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading pinned OmniASR processor...", flush=True)
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
    )
    print("Sampling FLEURS Odia TRAIN and VALIDATION only...", flush=True)
    train_rows, train_rows_seen, train_unique_sentences = sample_unique_sentences(
        "train", TRAIN_SENTENCES, TRAIN_SAMPLE_SEED, soundfile
    )
    dev_rows, dev_rows_seen, dev_unique_sentences = sample_unique_sentences(
        "validation", DEV_SENTENCES, DEV_SAMPLE_SEED, soundfile
    )
    train_dev_audio_hashes = {
        x["audio_sha256"] for x in train_rows + dev_rows
    }
    if len(train_dev_audio_hashes) != len(train_rows) + len(dev_rows):
        raise RuntimeError("Duplicate audio bytes in sampled TRAIN/VALIDATION pool")
    train_dev_ids = {x["sentence_id"] for x in train_rows + dev_rows}
    train_dev_texts = {x["text"] for x in train_rows + dev_rows}
    print(
        f"Prepared {len(train_rows)} unique TRAIN and {len(dev_rows)} unique DEV sentences.",
        flush=True,
    )

    training_results = {}
    frozen_states = {}
    for method in ("sumra", "lora"):
        print(f"Starting fixed-budget Odia {method} training...", flush=True)
        outcome = train_adapter(method, train_rows, dev_rows, processor, torch, regex)
        state_path = REPORT_DIR / f"{method}_adapter_state.pt"
        torch.save(outcome["state"], state_path)
        frozen_states[method] = str(state_path)
        training_results[method] = {
            "training_updates": TRAIN_STEPS,
            "training_sentences": len(train_rows),
            "learning_rate": LEARNING_RATE,
            "optimizer": "AdamW",
            "seed": TRAINING_SEED,
            "trainable_parameters": outcome["trainable_parameters"],
            "target_module_count": outcome["target_module_count"],
            "training_seconds": outcome["train_seconds"],
            "training_loss_first_5_mean": statistics.mean(outcome["train_losses"][:5]),
            "training_loss_last_5_mean": statistics.mean(outcome["train_losses"][-5:]),
            "training_loss_full_mean": statistics.mean(outcome["train_losses"]),
            "gradient_diagnostics": outcome["gradient_diagnostics"],
            "preclip_gradient_norms": outcome["preclip_gradient_norms"],
            "dev_metrics": outcome["dev_metrics"],
            "adapter_state_file": state_path.name,
            "adapter_state_bytes": state_path.stat().st_size,
        }
        # Only retain compact loss/DEV metrics, not waveforms or raw audio bytes.
        del outcome["model"]
        del outcome["state"]
        gc.collect()
        print(f"Finished {method} training. Saved frozen adapter state.", flush=True)

    # No publisher TEST rows are read until both fixed-budget training runs finish.
    print("Both adapters are frozen. Now loading the fixed publisher TEST sample.", flush=True)
    test_rows, test_rows_seen = sample_test_recordings(
        TEST_RECORDINGS, TEST_SAMPLE_SEED, soundfile
    )
    test_ids = {x["sentence_id"] for x in test_rows}
    test_texts = {x["text"] for x in test_rows}
    test_hashes = {x["audio_sha256"] for x in test_rows}
    if train_dev_ids & test_ids:
        raise RuntimeError("TRAIN/DEV and publisher TEST sentence IDs overlap")
    if train_dev_texts & test_texts:
        raise RuntimeError("TRAIN/DEV and publisher TEST normalized transcripts overlap")
    if train_dev_audio_hashes & test_hashes:
        raise RuntimeError("TRAIN/DEV and publisher TEST audio hashes overlap")

    # Load the frozen baseline only after training, then evaluate all three on
    # exactly the same held-out recordings and the same previously used 50-row sample.
    print("Evaluating frozen base on the sealed Odia TEST sample...", flush=True)
    base_model = load_model(torch)
    base_test_metrics, base_test_predictions = evaluate(
        base_model, processor, test_rows, regex, torch
    )
    del base_model
    gc.collect()

    test_results = {"frozen_base": base_test_metrics}
    test_predictions = {"frozen_base": base_test_predictions}
    for method in ("sumra", "lora"):
        print(f"Reloading {method} adapter on the identical frozen checkpoint...", flush=True)
        model = load_model(torch)
        inject_omniasr_adapters(
            model,
            method=method,
            schedule="uniform_matched",
            sumra_strategy="greedy",
        )
        state = torch.load(frozen_states[method], map_location="cpu", weights_only=True)
        params = dict(model.named_parameters())
        if set(state) != {
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        }:
            raise RuntimeError(f"{method} adapter state keys do not match the injected adapter")
        with torch.no_grad():
            for name, tensor in state.items():
                params[name].copy_(tensor.to(dtype=params[name].dtype))
        model.eval()
        metrics, predictions = evaluate(model, processor, test_rows, regex, torch)
        test_results[method] = metrics
        test_predictions[method] = predictions
        del model
        del state
        gc.collect()

    base_result_rows = test_predictions["frozen_base"]
    paired = {}
    for method in ("sumra", "lora"):
        paired[method] = paired_sentence_bootstrap(
            base_result_rows,
            test_predictions[method],
            BOOTSTRAP_REPS,
            seed=20261229 + (0 if method == "sumra" else 1),
        )

    report = {
        "status": "PASS",
        "experiment_type": "one_seed_low_step_real_Odia_read_speech_adaptation_pilot",
        "claims": {
            "real_training_performed": True,
            "real_audio_training_data_used": True,
            "held_out_publisher_test_used_only_after_both_adapters_frozen": True,
            "speaker_disjoint_evaluation": False,
            "spontaneous_speech_evaluation": False,
            "adapter_quality_gain_established": None,
        },
        "inputs": {
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "dataset_id": DATASET_ID,
            "dataset_config": DATASET_CONFIG,
            "dataset_revision": DATASET_REVISION,
            "dataset_license": DATASET_LICENSE,
            "publisher_train_split": "train",
            "publisher_dev_split": "validation",
            "publisher_test_split": "test",
            "test_seed": TEST_SAMPLE_SEED,
            "test_sample_matches_previous_baseline_sample": True,
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "datasets": __import__("datasets").__version__,
            "soundfile": soundfile.__version__,
            "regex": regex.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_threads": torch.get_num_threads(),
        },
        "data_split_audit": {
            "status": "PASS",
            "train_rows_scanned": train_rows_seen,
            "train_unique_sentence_ids_available": train_unique_sentences,
            "train_sample_count": len(train_rows),
            "dev_rows_scanned": dev_rows_seen,
            "dev_unique_sentence_ids_available": dev_unique_sentences,
            "dev_sample_count": len(dev_rows),
            "test_rows_scanned": test_rows_seen,
            "test_sample_count": len(test_rows),
            "test_sentence_id_groups": len(test_ids),
            "train_dev_test_sentence_id_overlap": 0,
            "train_dev_test_normalized_transcript_overlap": 0,
            "train_dev_test_source_audio_hash_overlap": 0,
            "audio_paths_written_to_report": False,
            "audio_uploaded_to_artifact": False,
        },
        "training_contract": {
            "seed": TRAINING_SEED,
            "steps_per_arm": TRAIN_STEPS,
            "same_train_sentence_rows_for_both_arms": True,
            "same_sample_order_for_both_arms": True,
            "batch_size": 1,
            "updates_per_arm": TRAIN_STEPS,
            "learning_rate": LEARNING_RATE,
            "optimizer": "AdamW",
            "weight_decay": 0.0,
            "gradient_clip_norm": MAX_GRAD_NORM,
            "selected_parameter_budget_each": 3_244_032,
            "schedule": "uniform_matched",
            "normalization": "NFC, casefold, remove Unicode punctuation, preserve Indic letters and marks",
            "selection_or_hyperparameter_tuning_on_test": False,
        },
        "training_results": training_results,
        "test_metrics": test_results,
        "paired_sentence_group_bootstrap": paired,
        "test_predictions": test_predictions,
        "limitations": [
            "One seed and only 40 optimizer updates per adapter; this is an initial pilot, not the three-seed controlled study.",
            "FLEURS is read speech; no spontaneous conversational speech claim is supported.",
            "The current FLEURS converted schema has no speaker ID, so the held-out split is not speaker-certified.",
            "Only Odia was adapted in this pilot; no conclusion generalizes to other languages.",
            "This is a separate SumRA-vs-LoRA control experiment, not the original SOVEREIGN PRISM 0.2.6 kernel.",
            "No DAMA-inspired U schedule was trained in this pilot; only uniform matched SumRA and LoRA were trained.",
            "No Edge quantization, pruning, distillation or device latency optimization was performed.",
            "No paid compute, GPU or API was used.",
        ],
        "attribution": "Google FLEURS CC-BY-4.0; OmniASR CTC checkpoint Apache-2.0.",
    }
    report_path = REPORT_DIR / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"],
        "base_test_wer": test_results["frozen_base"]["micro_wer"],
        "sumra_test_wer": test_results["sumra"]["micro_wer"],
        "lora_test_wer": test_results["lora"]["micro_wer"],
        "base_test_grapheme_cer": test_results["frozen_base"]["micro_grapheme_cer"],
        "sumra_test_grapheme_cer": test_results["sumra"]["micro_grapheme_cer"],
        "lora_test_grapheme_cer": test_results["lora"]["micro_grapheme_cer"],
        "sumra_wer_delta_ci": paired["sumra"]["sumra_or_lora_minus_base"]["wer_delta"],
        "lora_wer_delta_ci": paired["lora"]["sumra_or_lora_minus_base"]["wer_delta"],
        "report": str(report_path),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
