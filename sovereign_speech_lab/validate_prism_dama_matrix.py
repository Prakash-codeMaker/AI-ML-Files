#!/usr/bin/env python3
"""Validate the structure/readiness gates of the PRISM-vs-DAMA experiment matrix.

This validates the experimental contract only. It does not imply that gated data
or model weights are accessible or that any adaptation arm is implemented.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path

SHA40 = re.compile(r"^[0-9a-f]{40}$")
REQUIRED_ARMS = {
    "frozen_base", "full_finetune", "lora_uniform",
    "sumra_paper_method", "dama_inspired_omniasr", "dama_paper_method", "prism_original",
}


def validate_matrix(matrix: dict) -> dict:
    errors = []
    blockers = []

    if matrix.get("schema_version") != "1.0":
        errors.append("schema_version must be '1.0'")

    arms = matrix.get("arms")
    if not isinstance(arms, list):
        errors.append("arms must be a list")
        arms = []
    arm_ids = [a.get("id") for a in arms if isinstance(a, dict)]
    if len(arm_ids) != len(set(arm_ids)):
        errors.append("arm IDs must be unique")
    missing_arms = REQUIRED_ARMS - set(arm_ids)
    if missing_arms:
        errors.append(f"missing required arms: {sorted(missing_arms)}")

    seeds = matrix.get("common_training_contract", {}).get("seeds")
    if not isinstance(seeds, list) or len(seeds) < 3 or len(seeds) != len(set(seeds)):
        errors.append("common_training_contract.seeds must contain at least 3 unique seeds")

    budget = matrix.get("adapter_budget", {})
    fraction = budget.get("target_fraction_of_backbone_parameters")
    tolerance = budget.get("relative_tolerance")
    if not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
        errors.append("adapter budget target fraction must be in (0,1)")
    if not isinstance(tolerance, (int, float)) or not 0 <= tolerance <= 0.25:
        errors.append("adapter budget relative tolerance must be in [0,0.25]")
    if set(budget.get("applies_to", [])) != {
        "lora_uniform", "sumra_paper_method", "dama_inspired_omniasr", "prism_original"
    }:
        errors.append("the matched adapter budget must cover LoRA, DAMA and PRISM")

    prism_protocol = matrix.get("prism_reference_protocol", {})
    required_ablations = {"E03", "E04", "E05", "E06", "E07"}
    configured_ablations = {
        item.get("id") for item in prism_protocol.get("required_ablations", [])
        if isinstance(item, dict)
    }
    if not required_ablations.issubset(configured_ablations):
        errors.append("PRISM reference protocol is missing one or more required ablations E03-E07")

    # Verify the common OmniASR backbone and matched parameter-budget plan.
    backbone = matrix.get("backbone", {})
    adapter_plan = matrix.get("omniasr_adapter_plan", {})
    if not adapter_plan:
        errors.append("omniasr_adapter_plan is missing")
    else:
        if adapter_plan.get("model_id") != backbone.get("model_id"):
            errors.append("OmniASR adapter plan model_id must match the common backbone")
        if adapter_plan.get("model_revision") != backbone.get("revision"):
            errors.append("OmniASR adapter plan revision must match the common backbone")
        if adapter_plan.get("observed_transformer_blocks") != 24:
            errors.append("OmniASR adapter plan must record the audited 24 transformer blocks")
        if adapter_plan.get("observed_linear_modules") != 146:
            errors.append("OmniASR adapter plan must record the audited 146 linear modules")
        model_parameters = adapter_plan.get("loaded_parameter_count")
        if not isinstance(model_parameters, int) or model_parameters <= 0:
            errors.append("OmniASR adapter plan must include a positive loaded parameter count")
        for schedule_name in ("uniform_matched_control", "dama_inspired_u_schedule"):
            schedule = adapter_plan.get(schedule_name)
            if not isinstance(schedule, dict):
                errors.append(f"OmniASR adapter plan is missing {schedule_name}")
                continue
            sumra_count = schedule.get("sumra_trainable_parameters")
            lora_count = schedule.get("lora_trainable_parameters")
            if not isinstance(sumra_count, int) or not isinstance(lora_count, int):
                errors.append(f"{schedule_name} must include integer SumRA and LoRA counts")
            elif sumra_count != lora_count:
                errors.append(f"{schedule_name} SumRA and LoRA parameter counts must match")
            if isinstance(model_parameters, int) and model_parameters > 0:
                reported = schedule.get("percentage_of_full_model")
                actual = sumra_count / model_parameters * 100 if isinstance(sumra_count, int) else None
                if not isinstance(reported, (int, float)) or actual is None or abs(reported - actual) > 1e-8:
                    errors.append(f"{schedule_name} reported model percentage does not match its parameter count")

    if errors:
        return {
            "protocol_validation": "FAIL",
            "execution_ready": False,
            "errors": errors,
            "blockers": blockers,
        }

    dataset = matrix.get("dataset", {})
    if dataset.get("access_status") != "accepted_by_account_holder":
        blockers.append("IndicVoices access conditions have not been accepted/verified by the account holder")
    if not dataset.get("hub_revision") or not SHA40.fullmatch(str(dataset.get("hub_revision", ""))):
        blockers.append("IndicVoices dataset revision is not pinned to an immutable 40-character commit")
    if dataset.get("config_names_status") != "verified":
        blockers.append("IndicVoices config names have not been read from accepted revision metadata")
    if not dataset.get("reference_field"):
        blockers.append("dataset reference field has not been selected from the accepted dataset schema")
    if not dataset.get("speaker_identity_status") == "verified":
        blockers.append("speaker_id scope/semantics have not been verified from the accepted dataset export")
    if not dataset.get("per_row_license_policy"):
        blockers.append("per-row licence provenance policy is missing")
    if matrix.get("split", {}).get("speaker_scope") not in {"global", "language"}:
        blockers.append("speaker scope is not explicitly selected after verifying ID semantics")

    if not backbone.get("model_id"):
        blockers.append("one common backbone has not been selected for all compared arms")
    if not backbone.get("revision") or not SHA40.fullmatch(str(backbone.get("revision", ""))):
        blockers.append("common backbone revision is not pinned to an immutable 40-character commit")

    common = matrix.get("common_training_contract", {})
    if not common.get("reference_field"):
        blockers.append("common reference field is not frozen")
    if not common.get("normalization_policy"):
        blockers.append("normalization policy is missing")
    if not common.get("pilot_update_cap") or not common.get("effective_batch_size_clips"):
        blockers.append("common optimization exposure is incomplete")

    statuses = {a["id"]: a.get("status", "") for a in arms if isinstance(a, dict)}
    if statuses.get("sumra_paper_method") != "ready":
        blockers.append("SumRA component is not integrated/verified on the chosen backbone")
    if statuses.get("dama_inspired_omniasr") != "ready":
        blockers.append("DAMA-inspired OmniASR adapter injection/training is not yet verified")
    uniform_injection = adapter_plan.get("uniform_full_model_injection", {})
    u_injection = adapter_plan.get("dama_inspired_u_full_model_injection", {})
    for label, injection, expected_modules, expected_parameters in (
        ("uniform", uniform_injection, 132, 3_244_032),
        ("DAMA-inspired U", u_injection, 144, 3_170_304),
    ):
        if injection.get("status") != "PASS":
            blockers.append(f"{label} full-model adapter injection has not passed")
            continue
        if injection.get("target_modules_per_method") != expected_modules:
            errors.append(f"{label} full-model injection target-module count is inconsistent")
        if injection.get("sumra_trainable_parameters") != expected_parameters:
            errors.append(f"{label} SumRA trainable count is inconsistent")
        if injection.get("lora_trainable_parameters") != expected_parameters:
            errors.append(f"{label} LoRA trainable count is inconsistent")
        if injection.get("max_abs_full_model_logit_difference_sumra") != 0:
            errors.append(f"{label} SumRA zero-init full-model logit difference must be zero")
        if injection.get("max_abs_full_model_logit_difference_lora") != 0:
            errors.append(f"{label} LoRA zero-init full-model logit difference must be zero")
        if injection.get("training_performed") is not False:
            errors.append(f"{label} injection audit must not be represented as training")
    if "injection_verified" not in str(adapter_plan.get("status", "")):
        blockers.append("full-model OmniASR adapter injection validation remains incomplete")
    if statuses.get("prism_original") != "ready":
        blockers.append("original PRISM implementation is unavailable or not verified")
    if statuses.get("dama_paper_method") != "ready":
        blockers.append("DAMA implementation/reproduction is not yet verified")
    if any(status != "ready" for status in statuses.values()):
        not_ready = sorted(k for k, v in statuses.items() if v != "ready")
        blockers.append("some experiment arms are not implemented/ready: " + ", ".join(not_ready))

    # The same backbone, data, reference and optimization budget must be shared.
    if len(set(seeds)) < 3:
        blockers.append("three-seed evaluation is not configured")

    return {
        "protocol_validation": "PASS",
        "execution_ready": len(blockers) == 0,
        "arm_count": len(arms),
        "arm_ids": arm_ids,
        "adapter_parameter_budget_fraction": fraction,
        "adapter_parameter_budget_relative_tolerance": tolerance,
        "seed_set": seeds,
        "blockers": blockers,
        "errors": [],
        "note": (
            "A PASS validates matrix structure only. It does not attest dataset rights, "
            "download model weights, validate implementation fidelity or establish ASR quality."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--report", default="reports/indicvoices_matrix_readiness.json")
    args = parser.parse_args()
    matrix = json.loads(Path(args.config).read_text(encoding="utf-8"))
    report = validate_matrix(matrix)
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["protocol_validation"] == "PASS" else 2)


if __name__ == "__main__":
    main()
