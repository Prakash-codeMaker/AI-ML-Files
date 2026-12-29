#!/usr/bin/env python3
"""Run a small frozen OmniASR CTC pilot on official four-language FLEURS TEST.

This is real inference/preflight, not fine-tuning or a PRISM evaluation. It reads
only publisher TEST rows for Assamese, Bengali, Hindi and Odia. No training,
validation, language hints, speaker identity, teachers or paid services are used.
"""
from __future__ import annotations

import io
import json
import math
import hashlib
import re
import os
import random
import statistics
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

MODEL_ID = "hf-audio/omniasr-ctc-300m-v2"
MODEL_REVISION = "fb9c4942543c9f3dbfa09df7d448618dd47cd1b5"
DATASET_ID = "google/fleurs"
DATASET_SPLIT = "test"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
DATASET_LICENSE = "CC-BY-4.0"
LANGUAGES = {
    "as_in": {"name": "Assamese", "model_language_code": "asm"},
    "bn_in": {"name": "Bengali", "model_language_code": "ben"},
    "hi_in": {"name": "Hindi", "model_language_code": "hin"},
    "or_in": {"name": "Odia", "model_language_code": "ory"},
}
SAMPLE_COUNT_PER_LANGUAGE = 50
SAMPLE_SEED = 20261229
SAMPLE_RATE = 16_000
REPORT_PATH = Path("reports/omniasr_fleurs_four_language_cpu_pilot.json")


def normalize_text(value: str) -> str:
    """NFC/casefold, remove punctuation; preserve Indic letters/marks."""
    value = unicodedata.normalize("NFC", str(value)).casefold()
    output = []
    for char in value:
        if unicodedata.category(char).startswith("P"):
            continue
        output.append(" " if char.isspace() else char)
    return " ".join("".join(output).split())


def levenshtein(reference: list[str], hypothesis: list[str]) -> int:
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, ref_token in enumerate(reference, 1):
        current = [i]
        for j, hyp_token in enumerate(hypothesis, 1):
            current.append(min(
                previous[j - 1] + (ref_token != hyp_token),
                current[j - 1] + 1,
                previous[j] + 1,
            ))
        previous = current
    return previous[-1]


def unicode_codepoints(value: str) -> list[str]:
    # Explicitly code-point CER; this is not grapheme-cluster CER.
    return list(unicodedata.normalize("NFC", value))


def word_tokens(value: str) -> list[str]:
    normalized = normalize_text(value)
    return normalized.split() if normalized else []


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def run_sumra_component_selfcheck(torch) -> dict[str, Any]:
    """Exercise standalone SumRA linear component on synthetic weights only."""
    from sovereign_speech_lab.sumra_basis import SumRALinear

    strategy_results = {}
    for index, strategy in enumerate(("block", "interleave", "greedy")):
        torch.manual_seed(20261229 + index)
        base = torch.nn.Linear(8, 8, bias=True, dtype=torch.float32)
        inputs = torch.randn(4, 8, dtype=torch.float32)
        baseline = base(inputs).detach().clone()
        adapter = SumRALinear(base, rank=2, strategy=strategy)

        with torch.inference_mode():
            adapted = adapter(inputs)
        if not torch.equal(adapted, baseline):
            raise AssertionError(f"{strategy}: zero-initialized SumRA changed base output")

        gram = adapter.A @ adapter.A.transpose(0, 1)
        off_diagonal = gram - torch.diag(torch.diagonal(gram))
        max_off_diagonal = float(off_diagonal.abs().max().item())
        if max_off_diagonal > 1e-4:
            raise AssertionError(f"{strategy}: SumRA basis rows are not orthogonal")
        if adapter.A.requires_grad:
            raise AssertionError(f"{strategy}: SumRA A basis unexpectedly trainable")
        if any(p.requires_grad for p in adapter.base_layer.parameters()):
            raise AssertionError(f"{strategy}: base parameters were not frozen")
        if any(name == "A" for name, _ in adapter.named_parameters()):
            raise AssertionError(f"{strategy}: A basis must be a buffer")

        adapter(inputs).sum().backward()
        if adapter.B.grad is None or not bool(torch.any(adapter.B.grad != 0).item()):
            raise AssertionError(f"{strategy}: trainable B did not receive a gradient")
        if any(p.grad is not None for p in adapter.base_layer.parameters()):
            raise AssertionError(f"{strategy}: frozen base received gradients")

        strategy_results[strategy] = {
            "zero_init_preserves_base_output": True,
            "A_is_frozen_buffer": True,
            "base_layer_is_frozen": True,
            "B_receives_gradient": True,
            "max_abs_off_diagonal_A_gram": max_off_diagonal,
            "row_singular_value_loads": adapter.metadata["row_singular_value_loads"],
        }
    return {
        "status": "PASS",
        "scope": "synthetic 8x8 torch.nn.Linear only; no OmniASR module was modified",
        "rank": 2,
        "strategies": strategy_results,
    }


def inspect_linear_targets(model, torch) -> dict[str, Any]:
    """Inventory exact checkpoint linears and calculate matched adapter budgets."""
    ranks = (2, 4, 8, 16, 32, 64, 128)
    inventory = []
    trainable_B_budget = {str(rank): 0 for rank in ranks}
    total_linear_parameters = 0
    layer_indices = set()
    layer_module_counts: dict[str, int] = {}
    encoder_sumra_budget = {str(rank): 0 for rank in ranks}
    encoder_lora_budget = {str(rank): 0 for rank in ranks}
    per_layer: dict[int, list[dict[str, int]]] = {}
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        out_features = int(module.out_features)
        in_features = int(module.in_features)
        parameter_count = int(module.weight.numel())
        if module.bias is not None:
            parameter_count += int(module.bias.numel())
        total_linear_parameters += parameter_count
        svd_components = min(out_features, in_features)
        compatible_ranks = [
            rank for rank in ranks
            if rank <= svd_components and svd_components % rank == 0
        ]
        layer_match = re.search(r"\\.layers\\.(\\d+)\\.", name)
        layer_index = int(layer_match.group(1)) if layer_match else None
        if layer_index is not None:
            layer_indices.add(layer_index)
            layer_module_counts[str(layer_index)] = layer_module_counts.get(str(layer_index), 0) + 1
            per_layer.setdefault(layer_index, []).append({
                "in_features": in_features,
                "out_features": out_features,
            })
            for rank in compatible_ranks:
                encoder_sumra_budget[str(rank)] += out_features * rank
                encoder_lora_budget[str(rank)] += (in_features + out_features) * rank
        for rank in compatible_ranks:
            # SumRA B is the trainable factor of shape (out_features, rank).
            trainable_B_budget[str(rank)] += out_features * rank
        inventory.append({
            "name": name,
            "in_features": in_features,
            "out_features": out_features,
            "weight_shape": list(module.weight.shape),
            "parameter_count_including_bias": parameter_count,
            "svd_components": svd_components,
            "divisible_candidate_ranks": compatible_ranks,
            "sumra_B_trainable_params": {
                str(rank): out_features * rank for rank in compatible_ranks
            },
        })

    config = model.config.to_dict()
    depth_keys = (
        "num_hidden_layers", "num_layers", "encoder_layers",
        "num_encoder_layers", "num_transformer_layers",
    )
    depth_fields = {
        key: config[key] for key in depth_keys if key in config
    }
    ordered_layers = sorted(layer_indices)
    if ordered_layers and ordered_layers != list(range(ordered_layers[0], ordered_layers[-1] + 1)):
        raise RuntimeError("OmniASR layer indices are not contiguous")
    if len(ordered_layers) != 24 or any(layer_module_counts.get(str(i)) != 6 for i in ordered_layers):
        raise RuntimeError(
            "Expected the audited OmniASR CTC backbone to expose 24 layers with six linear "
            "modules each; found a different layout that needs a new adapter budget."
        )

    # Paper-inspired, matched parameter budgets over transformer-block linears only.
    # CTC output head and subsampling projection stay frozen in these first controls.
    middle = set(range(9, 14))
    edge_layers = set(ordered_layers) - middle
    uniform_layers = set(ordered_layers) - {11, 12}

    def sumra_budget(layer_set, rank_by_layer):
        return sum(
            module["out_features"] * rank_by_layer(layer_index)
            for layer_index in layer_set
            for module in per_layer[layer_index]
        )

    def lora_budget(layer_set, rank_by_layer):
        return sum(
            (module["in_features"] + module["out_features"]) * rank_by_layer(layer_index)
            for layer_index in layer_set
            for module in per_layer[layer_index]
        )

    uniform_sumra_rank16 = sumra_budget(uniform_layers, lambda _: 16)
    uniform_lora_rank8 = lora_budget(uniform_layers, lambda _: 8)
    u_sumra = sumra_budget(
        set(ordered_layers), lambda layer: 8 if layer in middle else 16
    )
    u_lora = lora_budget(
        set(ordered_layers), lambda layer: 4 if layer in middle else 8
    )
    if uniform_sumra_rank16 != uniform_lora_rank8 or u_sumra != u_lora:
        raise RuntimeError("Matched SumRA/LoRA parameter-budget calculation diverged")

    all_parameters = sum(int(p.numel()) for p in model.parameters())
    matched_budget = {
        "scope": "24 transformer blocks only; excludes CTC head and subsampling projection",
        "model_parameter_count": all_parameters,
        "uniform_control": {
            "selected_layers": sorted(uniform_layers),
            "sumra_rank": 16,
            "lora_rank": 8,
            "sumra_trainable_B_parameters": uniform_sumra_rank16,
            "lora_trainable_A_plus_B_parameters": uniform_lora_rank8,
            "budget_percent_of_full_model": uniform_sumra_rank16 / all_parameters * 100,
        },
        "dama_inspired_u_schedule": {
            "high_capacity_layers": sorted(edge_layers),
            "high_capacity_sumra_rank": 16,
            "high_capacity_lora_rank": 8,
            "middle_low_capacity_layers": sorted(middle),
            "middle_sumra_rank": 8,
            "middle_lora_rank": 4,
            "sumra_trainable_B_parameters": u_sumra,
            "lora_trainable_A_plus_B_parameters": u_lora,
            "budget_percent_of_full_model": u_sumra / all_parameters * 100,
            "label": "DAMA-inspired OmniASR schedule, not a paper-faithful DAMA reproduction",
        },
        "matched_exactly": True,
    }

    return {
        "model_class": model.__class__.__name__,
        "model_type": getattr(model.config, "model_type", None),
        "depth_fields_from_config": depth_fields,
        "inferred_transformer_layer_count_from_module_names": len(ordered_layers),
        "transformer_layer_indices": ordered_layers,
        "linear_modules_per_transformer_layer": layer_module_counts,
        "linear_module_count": len(inventory),
        "total_linear_parameters": total_linear_parameters,
        "candidate_ranks": list(ranks),
        "sumra_trainable_B_parameters_if_applied_to_every_linear": trainable_B_budget,
        "encoder_layer_sumra_B_parameters_if_uniform_rank": encoder_sumra_budget,
        "encoder_layer_lora_A_plus_B_parameters_if_uniform_rank": encoder_lora_budget,
        "matched_parameter_budget_designs": matched_budget,
        "linear_modules": inventory,
        "note": (
            "Inventory only. No SumRA/LoRA modules were inserted into OmniASR, "
            "no SVD was computed for its weight tensors, and no model parameters changed."
        ),
    }


def audio_to_array(audio: dict[str, Any], soundfile):
    raw = audio.get("bytes")
    path = audio.get("path")
    if raw is not None:
        array, sample_rate = soundfile.read(io.BytesIO(raw), dtype="float32")
    elif path:
        array, sample_rate = soundfile.read(path, dtype="float32")
    else:
        raise ValueError("FLEURS audio row has neither embedded bytes nor readable path")
    if getattr(array, "ndim", 1) == 2:
        array = array.mean(axis=1)
    if int(sample_rate) != SAMPLE_RATE:
        raise ValueError(f"Expected {SAMPLE_RATE} Hz audio; got {sample_rate} Hz")
    if len(array) == 0:
        raise ValueError("Encountered empty FLEURS audio")
    return array


def deterministic_reservoir(dataset, count: int, seed: int) -> tuple[list[dict[str, Any]], int]:
    rng = random.Random(seed)
    reservoir: list[dict[str, Any]] = []
    seen = 0
    for row in dataset:
        if not isinstance(row.get("audio"), dict):
            raise ValueError("FLEURS row lacks expected audio dictionary")
        if not row.get("transcription"):
            raise ValueError(f"FLEURS row {row.get('id')} has empty transcription")
        if seen < count:
            reservoir.append(row)
        else:
            slot = rng.randrange(seen + 1)
            if slot < count:
                reservoir[slot] = row
        seen += 1
    if len(reservoir) < count:
        raise ValueError(f"Expected {count} TEST rows; found {seen}")
    reservoir.sort(key=lambda row: int(row["id"]))
    return reservoir, seen


def source_audio_fingerprints(row: dict[str, Any]) -> tuple[str, str | None]:
    """Hash the exact public audio bytes and a path token, without storing the path."""
    audio = row.get("audio")
    if not isinstance(audio, dict):
        raise ValueError("FLEURS row audio field is not a dictionary")
    raw = audio.get("bytes")
    source_path = row.get("path") or audio.get("path")
    if raw is not None:
        audio_hash = hashlib.sha256(bytes(raw)).hexdigest()
    elif source_path:
        digest = hashlib.sha256()
        with Path(str(source_path)).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        audio_hash = digest.hexdigest()
    else:
        raise ValueError("Cannot fingerprint FLEURS source audio: neither bytes nor path exists")
    path_hash = (
        hashlib.sha256(str(source_path).encode("utf-8")).hexdigest()
        if source_path else None
    )
    return audio_hash, path_hash


def main() -> int:
    import numpy as np
    import regex
    import soundfile
    import torch
    from datasets import Audio, load_dataset
    from transformers import AutoModelForCTC, AutoProcessor

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    torch.set_num_interop_threads(1)
    np.random.seed(SAMPLE_SEED)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sumra_selfcheck = run_sumra_component_selfcheck(torch)

    environment = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "datasets": __import__("datasets").__version__,
        "soundfile": soundfile.__version__,
        "regex": regex.__version__,
        "numpy": np.__version__,
        "device": "cpu",
        "torch_num_threads": torch.get_num_threads(),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if environment["cuda_available"]:
        raise RuntimeError("This pilot is configured to run CPU-only.")

    # Load and deterministically sample each official TEST configuration.
    all_samples: list[tuple[str, str, dict[str, Any]]] = []
    publisher_sample_counts: dict[str, int] = {}
    publisher_test_row_counts: dict[str, int] = {}
    for language_index, (config, language_info) in enumerate(LANGUAGES.items()):
        print(f"Loading FLEURS {language_info['name']} TEST stream...", flush=True)
        dataset = load_dataset(
            DATASET_ID,
            config,
            split=DATASET_SPLIT,
            revision=DATASET_REVISION,
            streaming=True,
        )
        dataset = dataset.cast_column("audio", Audio(decode=False))
        seed = SAMPLE_SEED + language_index * 1009
        samples, publisher_rows_seen = deterministic_reservoir(
            dataset, SAMPLE_COUNT_PER_LANGUAGE, seed
        )
        publisher_sample_counts[config] = len(samples)
        publisher_test_row_counts[config] = publisher_rows_seen
        all_samples.extend((config, language_info["name"], row) for row in samples)
        print(
            f"Selected {len(samples)} deterministic {language_info['name']} TEST recordings.",
            flush=True,
        )

    print("Loading pinned OmniASR CTC model and processor...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCTC.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to("cpu")
    model.eval()
    adapter_inventory = inspect_linear_targets(model, torch)
    loaded_parameter_count = sum(int(parameter.numel()) for parameter in model.parameters())

    warmup_audio = audio_to_array(all_samples[0][2]["audio"], soundfile)
    warmup_inputs = processor(warmup_audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    with torch.inference_mode():
        _ = model(**warmup_inputs).logits

    results: list[dict[str, Any]] = []
    inference_seconds: list[float] = []
    totals: dict[str, dict[str, int]] = {
        config: {
            "word_errors": 0,
            "reference_words": 0,
            "codepoint_errors": 0,
            "reference_codepoints": 0,
            "grapheme_errors": 0,
            "reference_graphemes": 0,
        }
        for config in LANGUAGES
    }
    audio_seconds_by_language = {config: 0.0 for config in LANGUAGES}
    seen_audio_hashes: set[str] = set()
    seen_path_hashes: set[str] = set()

    for index, (config, language_name, row) in enumerate(all_samples, 1):
        source_audio_sha256, source_path_sha256 = source_audio_fingerprints(row)
        if source_audio_sha256 in seen_audio_hashes:
            raise RuntimeError(
                f"Duplicate source audio content in selected FLEURS sample: "
                f"language={config}, sample_id={row.get('id')}"
            )
        seen_audio_hashes.add(source_audio_sha256)
        if source_path_sha256 is not None:
            if source_path_sha256 in seen_path_hashes:
                raise RuntimeError(
                    f"Duplicate source audio path in selected FLEURS sample: "
                    f"language={config}, sample_id={row.get('id')}"
                )
            seen_path_hashes.add(source_path_sha256)
        waveform = audio_to_array(row["audio"], soundfile)
        duration = len(waveform) / SAMPLE_RATE
        inputs = processor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")

        start = time.perf_counter()
        with torch.inference_mode():
            logits = model(**inputs).logits
            predicted_ids = torch.argmax(logits, dim=-1)
            prediction = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        elapsed = time.perf_counter() - start
        inference_seconds.append(elapsed)
        audio_seconds_by_language[config] += duration

        reference = str(row["transcription"])
        ref_words = word_tokens(reference)
        hyp_words = word_tokens(prediction)
        ref_codepoints = unicode_codepoints(normalize_text(reference))
        hyp_codepoints = unicode_codepoints(normalize_text(prediction))
        ref_graphemes = regex.findall(r"\X", normalize_text(reference))
        hyp_graphemes = regex.findall(r"\X", normalize_text(prediction))

        word_errors = levenshtein(ref_words, hyp_words)
        codepoint_errors = levenshtein(ref_codepoints, hyp_codepoints)
        grapheme_errors = levenshtein(ref_graphemes, hyp_graphemes)
        totals[config]["word_errors"] += word_errors
        totals[config]["reference_words"] += len(ref_words)
        totals[config]["codepoint_errors"] += codepoint_errors
        totals[config]["reference_codepoints"] += len(ref_codepoints)
        totals[config]["grapheme_errors"] += grapheme_errors
        totals[config]["reference_graphemes"] += len(ref_graphemes)

        results.append({
            "language_config": config,
            "language_name": language_name,
            "model_language_code": LANGUAGES[config]["model_language_code"],
            "publisher_test_id": int(row["id"]),
            "source_audio_sha256": source_audio_sha256,
            "publisher_path_sha256": source_path_sha256,
            "reference": reference,
            "prediction": prediction,
            "duration_seconds": round(duration, 6),
            "inference_seconds": round(elapsed, 6),
            "wer": word_errors / max(1, len(ref_words)),
            "codepoint_cer": codepoint_errors / max(1, len(ref_codepoints)),
            "grapheme_cer": grapheme_errors / max(1, len(ref_graphemes)),
            "reference_word_count": len(ref_words),
            "reference_codepoint_count": len(ref_codepoints),
            "reference_grapheme_count": len(ref_graphemes),
        })
        print(
            f"[{index}/{len(all_samples)}] {config} id={row['id']} "
            f"duration={duration:.2f}s model_inference={elapsed:.2f}s",
            flush=True,
        )

    per_language = {}
    for config, info in LANGUAGES.items():
        stats = totals[config]
        per_language[config] = {
            "language": info["name"],
            "model_language_code": info["model_language_code"],
            "publisher_test_rows_observed_in_stream": publisher_test_row_counts[config],
            "sample_count": publisher_sample_counts[config],
            "sample_ids": [
                r["publisher_test_id"] for r in results
                if r["language_config"] == config
            ],
            "corpus_micro_wer": stats["word_errors"] / max(1, stats["reference_words"]),
            "corpus_micro_codepoint_cer": (
                stats["codepoint_errors"] / max(1, stats["reference_codepoints"])
            ),
            "corpus_micro_grapheme_cer": (
                stats["grapheme_errors"] / max(1, stats["reference_graphemes"])
            ),
            "word_errors": stats["word_errors"],
            "reference_words": stats["reference_words"],
            "grapheme_errors": stats["grapheme_errors"],
            "reference_graphemes": stats["reference_graphemes"],
            "audio_seconds": audio_seconds_by_language[config],
            "unique_sentence_id_groups": len({
                r["publisher_test_id"] for r in results if r["language_config"] == config
            }),
            "repeated_sentence_id_groups": sum(
                1 for sentence_id in {
                    r["publisher_test_id"] for r in results if r["language_config"] == config
                }
                if sum(
                    1 for r in results
                    if r["language_config"] == config and r["publisher_test_id"] == sentence_id
                ) > 1
            ),
            "unique_source_audio_hashes": len({
                r["source_audio_sha256"] for r in results if r["language_config"] == config
            }),
        }

    total_word_errors = sum(x["word_errors"] for x in totals.values())
    total_reference_words = sum(x["reference_words"] for x in totals.values())
    total_codepoint_errors = sum(x["codepoint_errors"] for x in totals.values())
    total_reference_codepoints = sum(x["reference_codepoints"] for x in totals.values())
    total_grapheme_errors = sum(x["grapheme_errors"] for x in totals.values())
    total_reference_graphemes = sum(x["reference_graphemes"] for x in totals.values())
    macro_wer = statistics.mean(x["corpus_micro_wer"] for x in per_language.values())
    macro_grapheme_cer = statistics.mean(
        x["corpus_micro_grapheme_cer"] for x in per_language.values()
    )
    total_audio_seconds = sum(audio_seconds_by_language.values())

    report = {
        "status": "PASS",
        "experiment_type": "four_language_frozen_base_cpu_pilot_only",
        "dataset": {
            "id": DATASET_ID,
            "configs": list(LANGUAGES),
            "split": DATASET_SPLIT,
            "revision": DATASET_REVISION,
            "license": DATASET_LICENSE,
            "sampling": "independent seeded reservoir sample within each publisher TEST configuration",
            "sample_seed": SAMPLE_SEED,
            "sample_count_per_language": SAMPLE_COUNT_PER_LANGUAGE,
            "total_sample_count": len(results),
            "unique_source_audio_hashes_across_all_languages": len(seen_audio_hashes),
            "unique_publisher_path_hashes_across_all_languages": len(seen_path_hashes),
            "publisher_sample_id_semantics": (
                "The FLEURS id field may repeat across multiple recordings of the same sentence; "
                "audio SHA-256 is the unique recording identity used in this pilot."
            ),
            "per_language": per_language,
        },
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "parameters_loaded_from_checkpoint": loaded_parameter_count,
            "license": "Apache-2.0",
            "architecture": "OmniASRForCTC",
            "language_hint": None,
        },
        "environment": environment,
        "sumra_component_synthetic_selfcheck": sumra_selfcheck,
        "backbone_adapter_inventory": adapter_inventory,
        "metrics": {
            "corpus_micro_wer": total_word_errors / max(1, total_reference_words),
            "macro_language_wer": macro_wer,
            "corpus_micro_codepoint_cer": (
                total_codepoint_errors / max(1, total_reference_codepoints)
            ),
            "corpus_micro_grapheme_cer": (
                total_grapheme_errors / max(1, total_reference_graphemes)
            ),
            "macro_language_grapheme_cer": macro_grapheme_cer,
            "total_word_errors": total_word_errors,
            "total_reference_words": total_reference_words,
            "total_grapheme_errors": total_grapheme_errors,
            "total_reference_graphemes": total_reference_graphemes,
            "median_model_inference_seconds": statistics.median(inference_seconds),
            "p95_model_inference_seconds": percentile(inference_seconds, 0.95),
            "audio_hours_evaluated": total_audio_seconds / 3600,
            "model_inference_rtf": sum(inference_seconds) / max(1e-9, total_audio_seconds),
        },
        "results": results,
        "limitations": [
            "Fifty-utterance-per-language pilot only; still not a publication-quality benchmark.",
            "Frozen base inference only; no training, fine-tuning or adapter was applied to OmniASR.",
            "The SumRA component self-check used synthetic 8x8 Linear layers only; no OmniASR module was modified.",
            "FLEURS is read speech, not conversational or spontaneous speech.",
            "FLEURS converted schema does not expose row-level speaker IDs; no speaker-cluster confidence interval is claimed.",
            "Only official publisher TEST splits were read; no train or validation data was used.",
            "WER uses NFC/casefold/punctuation removal and whitespace words; grapheme CER uses Unicode extended grapheme clusters.",
            "OmniASR CTC emits lowercase without punctuation and accepts no language hint.",
        ],
        "attribution": "Google FLEURS CC-BY-4.0; OmniASR CTC checkpoint Apache-2.0.",
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "total_sample_count": len(results),
        "corpus_micro_wer": report["metrics"]["corpus_micro_wer"],
        "macro_language_wer": report["metrics"]["macro_language_wer"],
        "corpus_micro_grapheme_cer": report["metrics"]["corpus_micro_grapheme_cer"],
        "macro_language_grapheme_cer": report["metrics"]["macro_language_grapheme_cer"],
        "median_model_inference_seconds": report["metrics"]["median_model_inference_seconds"],
        "model_inference_rtf": report["metrics"]["model_inference_rtf"],
        "sumra_selfcheck_status": report["sumra_component_synthetic_selfcheck"]["status"],
        "report": str(REPORT_PATH),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
