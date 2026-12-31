#!/usr/bin/env python3
"""Validate the compact student research config before any training job."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

EXPECTED_LANGUAGES = ["as", "bn", "hi", "or"]
ROOT = Path(__file__).resolve().parents[1]



def validate_data_split_contract(data: dict) -> dict:
    if data.get("allowed_training_split") != "train":
        raise ValueError("all source datasets must use TRAIN for optimization and pseudo-labelling")
    expected = {
        "ai4bharat/IndicVoices": {"training": "train", "development": "valid"},
        "google/fleurs": {"training": "train", "development": "validation"},
    }
    if data.get("dataset_splits") != expected:
        raise ValueError("dataset_splits must preserve the exact IndicVoices/FLEURS split names")
    forbidden = {str(x).strip().lower() for x in data.get("forbidden_training_splits", [])}
    required_forbidden = {"dev", "valid", "validation", "test", "eval"}
    missing = sorted(required_forbidden - forbidden)
    if missing:
        raise ValueError(f"forbidden_training_splits is missing {missing}")
    return {
        "training_split": "train",
        "development_splits": {key: value["development"] for key, value in expected.items()},
        "forbidden_training_splits": sorted(required_forbidden),
    }



def validate_upstream_recipe(config: dict, student: dict, values: dict) -> dict:
    upstream = config.get("upstream") or {}
    overlay_path = upstream.get("training_recipe_overlay")
    if overlay_path != "experiments/configs/sovereign_tinyasr_micro_v0_recipe.json":
        raise ValueError("training_recipe_overlay must point to the tracked Micro-v0 upstream recipe file")
    recipe_path = ROOT / overlay_path
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if recipe.get("recipe") != "zapformer_v10":
        raise ValueError("upstream Micro recipe must select zapformer_v10")
    args = recipe.get("args") or {}
    expected = {
        "num-encoder-layers": ",".join(str(x) for x in values["blocks"]),
        "encoder-dim": ",".join(str(x) for x in values["encoder_dims"]),
        "encoder-unmasked-dim": ",".join(str(x) for x in values["unmasked_dims"]),
        "feedforward-dim": ",".join(str(x) for x in values["feedforward_dims"]),
        "num-heads": ",".join(str(x) for x in values["attention_heads"]),
        "downsampling-factor": ",".join(str(x) for x in values["downsampling_factors"]),
        "tdt-durations": ",".join(str(x) for x in student["tdt"]["durations"]),
        "chunk-size": ",".join(str(x) for x in student["tdt"]["chunk_sizes"]),
        "left-context-frames": ",".join(str(x) for x in student["tdt"]["left_contexts"]),
        "causal": 1,
        "use-zapformer": 1,
        "use-transducer": 1,
        "use-ctc": 0,
        "use-attention-decoder": 0,
        "lang-dec": 1,
    }
    mismatches = {
        key: {"expected": value, "actual": args.get(key)}
        for key, value in expected.items()
        if args.get(key) != value
    }
    if mismatches:
        raise ValueError(f"upstream recipe does not match Micro-v0 architecture contract: {mismatches}")
    if recipe.get("tokenizer_size") != student["tokenization"]["tokens_per_language"]:
        raise ValueError("recipe tokenizer_size does not match the four language tokenizer blocks")
    if recipe.get("env") != {"V5_MAX_CUTS": "320", "V5_MIXED_SPLIT": "1"}:
        raise ValueError("preserve the pinned C6 recipe environment defaults in the Micro overlay")

    entrypoint = upstream.get("training_entrypoint") or {}
    if (
        entrypoint.get("path") != "train/run.py"
        or entrypoint.get("recipe_entrypoint") != "zapformer_v10"
        or entrypoint.get("training_from_scratch") is not True
        or entrypoint.get("init_checkpoint_required") is not False
        or entrypoint.get("start_step") != 0
        or entrypoint.get("requires_cuda") is not True
    ):
        raise ValueError("Micro-v0 must use direct upstream run.py from scratch at start_step=0 on CUDA")

    return {
        "overlay_path": overlay_path,
        "recipe_entrypoint": recipe["recipe"],
        "start_step": entrypoint["start_step"],
        "init_checkpoint_required": entrypoint["init_checkpoint_required"],
        "args_validated": sorted(expected.keys()),
        "tokenizer_size": recipe["tokenizer_size"],
        "environment": recipe["env"],
    }


def validate(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1:
        raise ValueError("unsupported schema_version")
    data_split_contract = validate_data_split_contract(config.get("data") or {})
    student = config.get("student") or {}
    if (config.get("upstream") or {}).get("source_reference") != "train/recipes/zapformer_c6.json":
        raise ValueError("upstream source_reference must resolve to train/recipes/zapformer_c6.json")
    if student.get("architecture") != "zapformer_v10":
        raise ValueError("student must use zapformer_v10")
    if student.get("objective") != "tdt_transducer":
        raise ValueError("student objective must be tdt_transducer")
    if student.get("causal") is not True or student.get("sample_rate_hz") != 16000:
        raise ValueError("student must be causal and use 16 kHz audio")
    if student.get("language_codes") != EXPECTED_LANGUAGES:
        raise ValueError(f"language_codes must be exactly {EXPECTED_LANGUAGES}")
    if student.get("ctc_enabled") is not False or student.get("attention_decoder_enabled") is not False:
        raise ValueError("micro-v0 uses the upstream transducer/TDT route without CTC/attention decoders")

    stages = student.get("encoder_stages") or {}
    keys = (
        "blocks", "encoder_dims", "unmasked_dims", "feedforward_dims",
        "attention_heads", "downsampling_factors",
    )
    values = {}
    for key in keys:
        value = stages.get(key)
        if not isinstance(value, list) or len(value) != 4:
            raise ValueError(f"encoder_stages.{key} must have exactly four stage values")
        if any(not isinstance(x, int) or x <= 0 for x in value):
            raise ValueError(f"encoder_stages.{key} must contain positive integers")
        values[key] = value

    for index, (dimension, heads) in enumerate(zip(
        values["encoder_dims"], values["attention_heads"]
    )):
        if dimension % heads:
            raise ValueError(
                f"encoder_dims[{index}]={dimension} must be divisible by "
                f"attention_heads[{index}]={heads}"
            )
    if values["unmasked_dims"] != values["encoder_dims"]:
        raise ValueError("micro-v0 requires unmasked_dims to match encoder_dims")

    # Pinned Zapformer-v10 applies output_downsampling_factor=2 after the
    # multistack encoder. That final downsample concatenates pairs of feature
    # frames, so the model output width is 2 * first-stage encoder width.
    # The CTC/TDT heads are constructed with max(encoder_dims); require both
    # widths to agree before any training begins.
    zapformer_output_dim = 2 * values["encoder_dims"][0]
    if max(values["encoder_dims"]) != zapformer_output_dim:
        raise ValueError(
            "encoder_dims must include the Zapformer output width "
            f"2 * first_stage_dim = {zapformer_output_dim}; "
            f"got max(encoder_dims)={max(values['encoder_dims'])}"
        )

    if len(student["tokenization"]["languages_in_order"]) != 4:
        raise ValueError("one tokenizer block is required for each target language")
    if student["tokenization"]["tokens_per_language"] != 1024:
        raise ValueError("the initial exporter contract requires 1024-token language blocks")
    if student["tokenization"]["distinct_non_overlapping_id_blocks"] is not True:
        raise ValueError("language token ID blocks must not collide")
    if student["initialization"]["never_load_hindi_zipformer_weights_into_zapformer"] is not True:
        raise ValueError("Hindi Zipformer-to-Zapformer weight copying must remain forbidden")
    upstream_recipe = validate_upstream_recipe(config, student, values)

    distill = config.get("distillation") or {}
    if distill.get("agreement", {}).get("target_transcript_source") != "tinyasr":
        raise ValueError("sequence KD target source must be explicit")
    if not 0.0 <= float(distill.get("agreement", {}).get("minimum_similarity", -1)) <= 1.0:
        raise ValueError("minimum teacher agreement must be within [0, 1]")
    if config.get("compute", {}).get("paid_compute_authorized") is not False:
        raise ValueError("this experiment must not authorize paid compute")
    if config.get("promotion_gates", {}).get("protected_checkpoint_mutation") is not False:
        raise ValueError("protected SOVEREIGN checkpoint mutation is forbidden")

    params = {
        "encoder_blocks": values["blocks"],
        "encoder_dims": values["encoder_dims"],
        "output_dim": zapformer_output_dim,
        "feedforward_dims": values["feedforward_dims"],
        "attention_heads": values["attention_heads"],
        "downsampling_factors": values["downsampling_factors"],
    }
    return {
        "status": "valid_research_config",
        "experiment": config.get("experiment"),
        "architecture": student["architecture"],
        "objective": student["objective"],
        "languages": student["language_codes"],
        "data_split_contract": data_split_contract,
        "upstream_training_recipe": upstream_recipe,
        "candidate_encoder": params,
        "parameter_count": None,
        "estimated_int4_size_mib": None,
        "note": "Parameter count and actual exported size require the upstream model builder and a trained checkpoint; no estimate is fabricated.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/configs/sovereign_tinyasr_zapformer_micro_v0.json"),
    )
    args = parser.parse_args()
    try:
        print(json.dumps(validate(args.config), ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise SystemExit(f"tinyasr-student-config: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
