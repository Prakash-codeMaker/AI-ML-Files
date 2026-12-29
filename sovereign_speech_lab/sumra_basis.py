"""Paper-aligned SumRA basis construction and frozen-A/trainable-B adapter.

This module implements the public SumRA linear-layer component. It is not the
missing historical SOVEREIGN PRISM 0.2.6 kernel and does not implement PRISM's
separate routing, residual sampling, KD or teacher-consensus policies.
"""
from __future__ import annotations

import heapq
import math
from typing import Any, Sequence


STRATEGIES = ("block", "interleave", "greedy")


def assign_singular_vectors(
    singular_values: Sequence[float],
    rank: int,
    strategy: str = "greedy",
) -> tuple[list[list[int]], list[float]]:
    """Partition all descending singular-value indices into SumRA rows.

    Paper conventions:
      * block: contiguous blocks;
      * interleave: reshape the ordered vectors as (K/r, r, input_dim),
        then sum over the first axis, so row i receives i, i+r, i+2r, ...;
      * greedy: process singular values in descending order and place each
        next vector into the currently least-loaded row.

    The paper assumes K is divisible by r for its reshape/block definitions.
    We enforce that condition instead of silently inventing padding/truncation.
    """
    values = [float(value) for value in singular_values]
    count = len(values)
    if count == 0:
        raise ValueError("singular_values must not be empty")
    if not isinstance(rank, int) or rank <= 0:
        raise ValueError("rank must be a positive integer")
    if rank > count:
        raise ValueError(f"rank={rank} exceeds available singular vectors K={count}")
    if count % rank != 0:
        raise ValueError(
            f"SumRA paper reshape requires K % rank == 0; got K={count}, rank={rank}"
        )
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("singular values must be finite and non-negative")
    if any(values[i] < values[i + 1] for i in range(count - 1)):
        raise ValueError("singular_values must be sorted in non-increasing order")

    groups: list[list[int]] = [[] for _ in range(rank)]
    if strategy == "block":
        block_size = count // rank
        for row in range(rank):
            start = row * block_size
            groups[row] = list(range(start, start + block_size))
    elif strategy == "interleave":
        # Equivalent to reshape(rows=K/r, rank=r, input_dim) then sum dim=0.
        for row in range(rank):
            groups[row] = list(range(row, count, rank))
    else:
        loads = [0.0] * rank
        heap = [(0.0, row) for row in range(rank)]
        heapq.heapify(heap)
        for index, value in enumerate(values):
            load, row = heapq.heappop(heap)
            groups[row].append(index)
            load += value
            loads[row] = load
            heapq.heappush(heap, (load, row))

    loads = [sum(values[index] for index in group) for group in groups]
    flattened = [index for group in groups for index in group]
    if sorted(flattened) != list(range(count)):
        raise RuntimeError("internal SumRA assignment error: vectors not partitioned exactly once")
    return groups, loads


def build_sumra_basis(
    weight: Any,
    rank: int,
    strategy: str = "greedy",
) -> tuple[Any, dict[str, Any]]:
    """Compute A = row-wise sums of sqrt(sigma_j) * v_j from an exact SVD.

    Returns a frozen basis tensor with shape (rank, in_features), and metadata.
    The function imports PyTorch lazily so assignment tests can run without it.
    """
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised on minimal environments
        raise ImportError("PyTorch is required to compute the SumRA SVD basis") from exc

    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("weight must be a 2-D PyTorch tensor")
    if not weight.is_floating_point():
        raise ValueError("weight must use a floating-point dtype")
    out_features, in_features = map(int, weight.shape)
    k = min(out_features, in_features)
    if rank <= 0 or rank > k:
        raise ValueError(f"rank must be in [1, {k}]")
    if k % rank != 0:
        raise ValueError(
            f"SumRA paper reshape requires min(out,in) % rank == 0; "
            f"got min(out,in)={k}, rank={rank}"
        )

    compute_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    svd_input = weight.detach().to(dtype=compute_dtype)
    # torch.linalg.svd returns singular values in descending order and Vh
    # whose rows are the right-singular vectors v_j^T.
    _, singular_values, vh = torch.linalg.svd(svd_input, full_matrices=False)
    groups, loads = assign_singular_vectors(
        singular_values.detach().cpu().tolist(), rank, strategy
    )

    basis = torch.zeros(
        (rank, in_features),
        dtype=compute_dtype,
        device=weight.device,
    )
    for row, indices in enumerate(groups):
        index_tensor = torch.tensor(indices, dtype=torch.long, device=weight.device)
        scaled_vectors = (
            singular_values.index_select(0, index_tensor).sqrt().unsqueeze(1)
            * vh.index_select(0, index_tensor)
        )
        basis[row] = scaled_vectors.sum(dim=0)

    basis = basis.to(dtype=weight.dtype)
    metadata = {
        "method": "SumRA",
        "implementation_scope": "paper-aligned linear-layer basis only",
        "strategy": strategy,
        "rank": rank,
        "out_features": out_features,
        "in_features": in_features,
        "svd_components": k,
        "all_components_assigned": True,
        "row_component_indices": groups,
        "row_singular_value_loads": loads,
        "basis_dtype": str(basis.dtype),
        "svd_compute_dtype": str(compute_dtype),
        "adapter_policy": "freeze_A_initialize_B_zero_train_B",
    }
    return basis, metadata


try:
    import torch
    import torch.nn.functional as F

    class SumRALinear(torch.nn.Module):
        """Wrap a frozen nn.Linear with the paper's frozen-A, trainable-B update."""

        def __init__(
            self,
            base_layer: torch.nn.Linear,
            rank: int,
            strategy: str = "greedy",
            alpha: float | None = None,
        ) -> None:
            super().__init__()
            if not isinstance(base_layer, torch.nn.Linear):
                raise TypeError("base_layer must be torch.nn.Linear")
            if alpha is not None and (not math.isfinite(float(alpha)) or float(alpha) <= 0):
                raise ValueError("alpha must be finite and positive")
            basis, metadata = build_sumra_basis(base_layer.weight, rank, strategy)
            self.base_layer = base_layer
            for parameter in self.base_layer.parameters():
                parameter.requires_grad_(False)
            self.register_buffer("A", basis, persistent=True)
            self.B = torch.nn.Parameter(
                torch.zeros(
                    base_layer.out_features,
                    rank,
                    dtype=base_layer.weight.dtype,
                    device=base_layer.weight.device,
                )
            )
            self.rank = rank
            self.alpha = float(rank if alpha is None else alpha)
            self.scaling = self.alpha / rank
            self.metadata = metadata

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            base_output = self.base_layer(inputs)
            low_rank = F.linear(inputs, self.A)
            delta = F.linear(low_rank, self.B) * self.scaling
            return base_output + delta

        def extra_repr(self) -> str:
            return (
                f"in_features={self.base_layer.in_features}, "
                f"out_features={self.base_layer.out_features}, rank={self.rank}, "
                f"strategy={self.metadata['strategy']!r}, alpha={self.alpha}"
            )

except ImportError:  # pragma: no cover - CI's pure-Python tests do not require torch
    class SumRALinear:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("PyTorch is required for SumRALinear")
