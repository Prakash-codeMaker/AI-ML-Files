"""Controlled OmniASR LoRA/SumRA adapter injection with matched budgets.

The routines operate only on the 24 audio-tower transformer blocks. The CTC
head and subsampling projection remain frozen. The DAMA-inspired rank curve is
explicitly not labelled a faithful DAMA reproduction.
"""
from __future__ import annotations

from typing import Any

TARGET_SUFFIXES = (
    "attention.q_proj",
    "attention.k_proj",
    "attention.v_proj",
    "attention.out_proj",
    "feed_forward.intermediate_dense",
    "feed_forward.output_dense",
)
MIDDLE_U_LAYERS = frozenset(range(9, 14))
UNIFORM_EXCLUDED_LAYERS = frozenset({11, 12})


def layer_rank(method: str, schedule: str, layer_index: int) -> int | None:
    """Return the adapter rank or None when a uniform-control layer is frozen."""
    if method not in {"sumra", "lora"}:
        raise ValueError("method must be 'sumra' or 'lora'")
    if not 0 <= layer_index < 24:
        raise ValueError("OmniASR layer index must be in [0, 23]")

    if schedule == "uniform_matched":
        if layer_index in UNIFORM_EXCLUDED_LAYERS:
            return None
        return 16 if method == "sumra" else 8
    if schedule == "dama_inspired_u":
        is_middle = layer_index in MIDDLE_U_LAYERS
        if method == "sumra":
            return 8 if is_middle else 16
        return 4 if is_middle else 8
    raise ValueError("schedule must be 'uniform_matched' or 'dama_inspired_u'")


def expected_trainable_parameters(method: str, schedule: str) -> int:
    """Compute matched trainable parameter counts from the audited layer shapes."""
    if method not in {"sumra", "lora"}:
        raise ValueError("method must be 'sumra' or 'lora'")
    total = 0
    for layer_index in range(24):
        rank = layer_rank(method, schedule, layer_index)
        if rank is None:
            continue
        for suffix in TARGET_SUFFIXES:
            if suffix.endswith("intermediate_dense"):
                in_features, out_features = 1024, 4096
            elif suffix.endswith("output_dense"):
                in_features, out_features = 4096, 1024
            else:
                in_features, out_features = 1024, 1024
            if method == "sumra":
                total += out_features * rank
            else:
                total += (in_features + out_features) * rank
    return total


def inject_omniasr_adapters(
    model: Any,
    *,
    method: str,
    schedule: str,
    sumra_strategy: str = "greedy",
) -> dict[str, Any]:
    """Replace the selected linear modules in a loaded OmniASRForCTC model.

    All original model parameters are frozen first. LoRA inserts trainable A/B.
    SumRA inserts a frozen exact-SVD A buffer and trainable B. The CTC head,
    subsampling projection and all non-target modules remain frozen.
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised on minimal environments
        raise ImportError("PyTorch is required for adapter injection") from exc

    if method not in {"sumra", "lora"}:
        raise ValueError("method must be 'sumra' or 'lora'")
    if not hasattr(model, "get_submodule"):
        raise TypeError("model must support get_submodule")
    if getattr(model.config, "model_type", None) != "omniasr_ctc":
        raise ValueError("expected the audited OmniASR CTC model type")

    from sovereign_speech_lab.lora_basis import LoRALinear
    from sovereign_speech_lab.sumra_basis import SumRALinear

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    wrapped_modules = []
    rank_by_layer: dict[str, int] = {}
    expected_from_loaded_shapes = 0
    module_shape_inventory = []
    for layer_index in range(24):
        rank = layer_rank(method, schedule, layer_index)
        if rank is None:
            continue
        rank_by_layer[str(layer_index)] = rank

        for suffix in TARGET_SUFFIXES:
            module_path = f"model.audio_tower.layers.{layer_index}.{suffix}"
            parent_path, child_name = module_path.rsplit(".", 1)
            parent = model.get_submodule(parent_path)
            base_layer = getattr(parent, child_name)
            if not isinstance(base_layer, torch.nn.Linear):
                raise TypeError(
                    f"Expected nn.Linear at {module_path}; received {type(base_layer).__name__}"
                )
            if rank > min(base_layer.in_features, base_layer.out_features):
                raise ValueError(f"rank {rank} exceeds dimensions at {module_path}")
            if method == "sumra":
                expected_from_loaded_shapes += int(base_layer.out_features * rank)
            else:
                expected_from_loaded_shapes += int(
                    (base_layer.in_features + base_layer.out_features) * rank
                )
            module_shape_inventory.append({
                "name": module_path,
                "in_features": int(base_layer.in_features),
                "out_features": int(base_layer.out_features),
                "rank": rank,
            })
            if method == "sumra":
                wrapped = SumRALinear(
                    base_layer,
                    rank=rank,
                    strategy=sumra_strategy,
                )
            else:
                wrapped = LoRALinear(base_layer, rank=rank)
            setattr(parent, child_name, wrapped)
            wrapped_modules.append(module_path)

    actual_trainable = sum(
        int(parameter.numel())
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    expected = expected_trainable_parameters(method, schedule)
    if expected_from_loaded_shapes != expected:
        raise RuntimeError(
            f"loaded module shapes do not match the audited adapter budget: "
            f"expected {expected}, calculated {expected_from_loaded_shapes}"
        )
    if actual_trainable != expected_from_loaded_shapes:
        raise RuntimeError(
            f"adapter parameter budget mismatch: expected {expected_from_loaded_shapes}, "
            f"got {actual_trainable}"
        )
    trainable_names = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    unexpected_trainables = [
        name for name in trainable_names
        if method == "sumra" and not name.endswith(".B")
    ]
    if method == "lora":
        unexpected_trainables = [
            name for name in trainable_names
            if not (name.endswith(".A") or name.endswith(".B"))
        ]
    if unexpected_trainables:
        raise RuntimeError(
            f"Unexpected trainable base/adapter parameters: {unexpected_trainables[:10]}"
        )

    if any(p.requires_grad for p in model.ctc_head.parameters()):
        raise RuntimeError("CTC head unexpectedly became trainable")
    if any(p.requires_grad for p in model.model.audio_tower.subsampling.projection.parameters()):
        raise RuntimeError("subsampling projection unexpectedly became trainable")

    return {
        "status": "PASS",
        "method": method,
        "schedule": schedule,
        "sumra_strategy": sumra_strategy if method == "sumra" else None,
        "target_module_count": len(wrapped_modules),
        "target_module_paths": wrapped_modules,
        "module_shapes": module_shape_inventory,
        "rank_by_layer": rank_by_layer,
        "actual_trainable_parameters": actual_trainable,
        "expected_trainable_parameters_from_plan": expected,
        "expected_trainable_parameters_from_loaded_shapes": expected_from_loaded_shapes,
        "unexpected_trainable_parameters": unexpected_trainables,
        "ctc_head_frozen": True,
        "subsampling_projection_frozen": True,
        "all_non_adapter_parameters_frozen": True,
        "claim_boundary": (
            "Injection and parameter-count verification only. No optimizer step, "
            "fine-tuning or ASR improvement is implied."
        ),
    }
