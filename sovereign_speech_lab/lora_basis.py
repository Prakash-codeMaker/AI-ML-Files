"""Standard LoRA linear wrapper for matched OmniASR adaptation controls.

This is an explicit baseline/control implementation. It is not the historical
SOVEREIGN PRISM kernel and contains no routing, residual sampling or CTC KD.
"""
from __future__ import annotations

import math
from typing import Any

try:
    import torch
    import torch.nn.functional as F

    class LoRALinear(torch.nn.Module):
        """Wrap a frozen nn.Linear with trainable low-rank A and B factors."""

        def __init__(
            self,
            base_layer: torch.nn.Linear,
            rank: int,
            alpha: float | None = None,
        ) -> None:
            super().__init__()
            if not isinstance(base_layer, torch.nn.Linear):
                raise TypeError("base_layer must be torch.nn.Linear")
            if not isinstance(rank, int) or rank <= 0:
                raise ValueError("rank must be a positive integer")
            if rank > min(base_layer.in_features, base_layer.out_features):
                raise ValueError("rank exceeds the smaller linear dimension")
            if alpha is not None and (not math.isfinite(float(alpha)) or float(alpha) <= 0):
                raise ValueError("alpha must be finite and positive")

            self.base_layer = base_layer
            for parameter in self.base_layer.parameters():
                parameter.requires_grad_(False)

            self.rank = rank
            self.alpha = float(rank if alpha is None else alpha)
            self.scaling = self.alpha / rank
            self.A = torch.nn.Parameter(torch.empty(
                rank,
                base_layer.in_features,
                dtype=base_layer.weight.dtype,
                device=base_layer.weight.device,
            ))
            self.B = torch.nn.Parameter(torch.zeros(
                base_layer.out_features,
                rank,
                dtype=base_layer.weight.dtype,
                device=base_layer.weight.device,
            ))
            torch.nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            base_output = self.base_layer(inputs)
            low_rank = F.linear(inputs, self.A)
            delta = F.linear(low_rank, self.B) * self.scaling
            return base_output + delta

        def extra_repr(self) -> str:
            return (
                f"in_features={self.base_layer.in_features}, "
                f"out_features={self.base_layer.out_features}, rank={self.rank}, "
                f"alpha={self.alpha}"
            )

except ImportError:  # pragma: no cover - exercised on minimal environments
    class LoRALinear:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("PyTorch is required for LoRALinear")
