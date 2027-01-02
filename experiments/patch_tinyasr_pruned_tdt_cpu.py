#!/usr/bin/env python3
"""Install a diagnostic pure-PyTorch CPU fallback for TinyASR's pruned TDT DP.

The fallback preserves the pinned pruned-TDT state transitions and duration
probabilities. CUDA execution continues to use the original Numba kernels.
This is a feasibility/debugging path, not a performance implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import textwrap

import torch


def _sovereign_cpu_pruned_tdt_dp(blk, tok, dlp, r0, t_lens, u_lens, durs_t):
    """Differentiable CPU implementation of the pinned pruned-TDT forward DP.

    Inputs are the same pruned blank/token/duration log-probabilities and
    pruning-range starts passed to the upstream _PrunedTDTDP autograd function.
    A PyTorch logaddexp graph supplies gradients instead of the CUDA backward
    kernel. The recurrence is intentionally sequential and diagnostic-only.
    """
    if blk.is_cuda or tok.is_cuda or dlp.is_cuda:
        raise ValueError("CPU TDT fallback received a CUDA tensor")

    B, T, S = blk.shape
    blk64 = blk.to(torch.float64)
    tok64 = tok.to(torch.float64)
    dlp64 = dlp.to(torch.float64)
    durations = [int(x) for x in durs_t.detach().cpu().tolist()]
    neg = blk64.new_tensor(-1.0e30)
    zero = blk64.new_tensor(0.0)
    losses = []

    for b in range(B):
        Tb = int(t_lens[b].item())
        Ub = int(u_lens[b].item())
        alpha = []

        for t in range(Tb):
            rt = int(r0[b, t].item())
            raw = []

            for s in range(S):
                u = rt + s
                val = zero if (t == 0 and u == 0) else neg

                # Positive-duration blank/token transitions from t-d.
                for di, duration in enumerate(durations):
                    if duration == 0 or t < duration:
                        continue

                    previous_t = t - duration
                    previous_r = int(r0[b, previous_t].item())

                    # Blank transition: time advances, token position stays.
                    sp_blank = u - previous_r
                    if 0 <= sp_blank < S and u <= Ub:
                        candidate = (
                            alpha[previous_t][sp_blank]
                            + blk64[b, previous_t, sp_blank]
                            + dlp64[b, previous_t, sp_blank, di]
                        )
                        val = torch.logaddexp(val, candidate)

                    # Token transition: time and token position both advance.
                    sp_token = (u - 1) - previous_r
                    if 0 <= sp_token < S and 1 <= u <= Ub:
                        candidate = (
                            alpha[previous_t][sp_token]
                            + tok64[b, previous_t, sp_token]
                            + dlp64[b, previous_t, sp_token, di]
                        )
                        val = torch.logaddexp(val, candidate)

                raw.append(val)

            # Zero-duration token transitions within the current time frame.
            current = []
            for s in range(S):
                val = raw[s]
                u = rt + s
                if s > 0 and u <= Ub:
                    candidate = (
                        current[s - 1]
                        + tok64[b, t, s - 1]
                        + dlp64[b, t, s - 1, 0]
                    )
                    val = torch.logaddexp(val, candidate)
                current.append(val)

            alpha.append(current)

        # Final transition is a positive-duration blank that reaches T.
        terminal = []
        for di, duration in enumerate(durations):
            if duration == 0 or Tb < duration:
                continue
            previous_t = Tb - duration
            previous_r = int(r0[b, previous_t].item())
            sp = Ub - previous_r
            if 0 <= sp < S:
                terminal.append(
                    alpha[previous_t][sp]
                    + blk64[b, previous_t, sp]
                    + dlp64[b, previous_t, sp, di]
                )

        if terminal:
            losses.append(-torch.logsumexp(torch.stack(terminal), dim=0))
        else:
            # Match the upstream guard: impossible pruned paths are later
            # replaced with a zero loss by pruned_tdt_joint_loss.
            losses.append(blk64.new_tensor(1.0e20))

    return torch.stack(losses).to(dtype=blk.dtype)


def self_test() -> dict:
    """Check a two-frame TDT lattice against explicit path enumeration."""
    blk = torch.tensor(
        [[[-0.2, -0.3], [-0.4, -0.5]]], dtype=torch.float32, requires_grad=True
    )
    tok = torch.tensor(
        [[[-0.6, -0.7], [-0.8, -0.9]]], dtype=torch.float32, requires_grad=True
    )
    dlp = torch.full((1, 2, 2, 2), -0.25, dtype=torch.float32, requires_grad=True)
    r0 = torch.zeros((1, 2), dtype=torch.int32)
    t_lens = torch.tensor([2], dtype=torch.int32)
    u_lens = torch.tensor([1], dtype=torch.int32)
    durs = torch.tensor([0, 1], dtype=torch.int32)

    actual = _sovereign_cpu_pruned_tdt_dp(blk, tok, dlp, r0, t_lens, u_lens, durs)[0]

    # Three valid paths: zero-duration token then final blank; positive-duration
    # token then final blank; blank, zero-duration token, then final blank.
    final_blank = blk[0, 1, 1] + dlp[0, 1, 1, 1]
    path_zero_token = (
        tok[0, 0, 0]
        + dlp[0, 0, 0, 0]
        + blk[0, 0, 1]
        + dlp[0, 0, 1, 1]
        + final_blank
    )
    path_positive_token = tok[0, 0, 0] + dlp[0, 0, 0, 1] + final_blank
    path_blank_then_token = (
        blk[0, 0, 0]
        + dlp[0, 0, 0, 1]
        + tok[0, 1, 0]
        + dlp[0, 1, 0, 0]
        + final_blank
    )
    expected = -torch.logsumexp(
        torch.stack([path_zero_token, path_positive_token, path_blank_then_token]), dim=0
    )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    actual.backward()
    gradient_norms = {}
    for name, tensor in (("blk", blk), ("tok", tok), ("dlp", dlp)):
        if tensor.grad is None or not torch.isfinite(tensor.grad).all():
            raise AssertionError(f"{name} did not receive finite gradients")
        grad_norm = float(tensor.grad.abs().sum().item())
        if not grad_norm > 0.0:
            raise AssertionError(f"{name} received zero gradient; CPU TDT fallback is not trainable")
        gradient_norms[name] = grad_norm

    return {
        "status": "passed",
        "synthetic_lattice": "two acoustic frames, one target token, durations 0 and 1",
        "enumerated_paths": 3,
        "forward_matches_explicit_enumeration": True,
        "finite_gradients": True,
        "nonzero_gradient_norms": gradient_norms,
    }


def patch_source(path: Path) -> dict:
    source = path.read_text(encoding="utf-8")
    marker = "# SOVEREIGN_CPU_TDT_FALLBACK_BEGIN"
    if marker in source:
        raise ValueError("Pinned source already contains the SOVEREIGN CPU TDT fallback")
    if "class _PrunedTDTDP(torch.autograd.Function):" not in source:
        raise ValueError("Unexpected pinned pruned_tdt.py: custom DP class not found")
    if "cuda.select_device(dev.index)" not in source:
        raise ValueError("Unexpected pinned pruned_tdt.py: CUDA device call not found")

    target = "def pruned_tdt_joint_loss("
    if source.count(target) != 1:
        raise ValueError("Expected exactly one pruned_tdt_joint_loss definition")

    helper = textwrap.dedent(inspect.getsource(_sovereign_cpu_pruned_tdt_dp))
    insertion = f"{marker}\n{helper}\n\n"
    source = source.replace(target, insertion + target, 1)

    old_call = "    costs = _PrunedTDTDP.apply(blk, tok, dlp, r0, enc_lens.int(), y_lens.int(), durs_t)"
    new_call = (
        "    if blk.is_cuda:\n"
        "        # Preserve the pinned upstream Numba CUDA implementation.\n"
        "        costs = _PrunedTDTDP.apply(blk, tok, dlp, r0, enc_lens.int(), y_lens.int(), durs_t)\n"
        "    else:\n"
        "        # CPU-only feasibility fallback with the same TDT transitions.\n"
        "        costs = _sovereign_cpu_pruned_tdt_dp(blk, tok, dlp, r0, enc_lens.int(), y_lens.int(), durs_t)"
    )
    if source.count(old_call) != 1:
        raise ValueError("Expected exactly one pinned _PrunedTDTDP.apply call")
    source = source.replace(old_call, new_call, 1)
    path.write_text(source, encoding="utf-8")

    return {
        "status": "patched",
        "source_path": str(path),
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
        "cuda_path": "unchanged upstream _PrunedTDTDP CUDA kernels",
        "cpu_path": "pure-PyTorch differentiable TDT dynamic programming",
        "objective": "TDT; CTC remains disabled",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    if args.source:
        print(json.dumps(patch_source(args.source), indent=2))
    if not args.self_test and not args.source:
        parser.error("provide --self-test and/or --source")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
