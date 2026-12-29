#!/usr/bin/env python3
"""Reusable weighted CTC and factorized blank/nonblank posterior KD losses.

Factorized posterior KD is enabled only when vocabulary hashes and frame
alignments are verified identical. This is a generic experiment primitive,
not a claim to reproduce the missing SOVEREIGN PRISM 0.2.6 kernel.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def validate_ctc_compatibility(
    student_vocab_sha256: str,
    teacher_vocab_sha256: str,
    student_frames: int,
    teacher_frames: int,
) -> None:
    for label, digest in (("student", student_vocab_sha256), ("teacher", teacher_vocab_sha256)):
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower()):
            raise ValueError(f"{label} tokenizer hash must be a 64-character SHA-256 hex digest")
    if student_vocab_sha256.lower() != teacher_vocab_sha256.lower():
        raise ValueError("CTC posterior KD requires identical token inventory and ordering (vocabulary SHA-256 mismatch)")
    if student_frames != teacher_frames:
        raise ValueError("CTC posterior KD requires identical frame alignment; implicit time interpolation is disabled")


def weighted_ctc_loss(
    student_logits: torch.Tensor,
    labels: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank_id: int,
    sample_weights: torch.Tensor | None = None,
    zero_infinity: bool = False,
) -> torch.Tensor:
    """Per-example CTC loss weighted by confidence, with safe target checks."""
    if student_logits.ndim != 3:
        raise ValueError("student_logits must have shape [batch, frames, vocabulary]")
    batch, frames, vocab = student_logits.shape
    if labels.ndim != 2 or labels.shape[0] != batch:
        raise ValueError("labels must have shape [batch, padded_target_length]")
    if input_lengths.shape != (batch,) or target_lengths.shape != (batch,):
        raise ValueError("input_lengths and target_lengths must each have shape [batch]")
    if not 0 <= int(blank_id) < vocab:
        raise ValueError("blank_id is outside the model vocabulary")
    if torch.any(input_lengths <= 0) or torch.any(input_lengths > frames):
        raise ValueError("input_lengths must be in [1, student_logits.frames]")
    if torch.any(target_lengths < 0) or torch.any(target_lengths > labels.shape[1]):
        raise ValueError("target_lengths do not match padded labels")

    targets: list[torch.Tensor] = []
    for index in range(batch):
        count = int(target_lengths[index].item())
        sequence = labels[index, :count].to(dtype=torch.long)
        if sequence.numel() and (torch.any(sequence < 0) or torch.any(sequence >= vocab)):
            raise ValueError(f"Target token ID outside vocabulary in batch row {index}")
        if sequence.numel() and torch.any(sequence == blank_id):
            raise ValueError(f"CTC blank token must not occur in target labels (batch row {index})")
        targets.append(sequence)
    flat_targets = torch.cat(targets) if targets else labels.new_empty((0,), dtype=torch.long)

    log_probs = F.log_softmax(student_logits.float(), dim=-1).transpose(0, 1).contiguous()
    per_example = F.ctc_loss(log_probs, flat_targets,
        input_lengths.to(device=student_logits.device, dtype=torch.long),
        target_lengths.to(device=student_logits.device, dtype=torch.long),
        blank=int(blank_id), reduction="none", zero_infinity=zero_infinity)
    if sample_weights is None:
        return per_example.mean()
    weights = sample_weights.to(device=per_example.device, dtype=per_example.dtype).reshape(-1)
    if weights.shape != (batch,) or torch.any(~torch.isfinite(weights)) or torch.any(weights < 0):
        raise ValueError("sample_weights must be finite, non-negative and have one value per example")
    denominator = weights.sum().clamp_min(torch.finfo(per_example.dtype).eps)
    return torch.sum(per_example * weights) / denominator


def factorized_blank_nonblank_kd_loss(
    student_logits: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    blank_id: int,
    student_vocab_sha256: str,
    teacher_vocab_sha256: str,
    frame_mask: torch.Tensor | None = None,
    temperature: float = 2.0,
    blank_weight: float = 1.0,
    nonblank_weight: float = 1.0,
) -> torch.Tensor:
    """Factorized CTC posterior KL with separate blank and nonblank terms.

    Inputs must be aligned [batch, frames, vocabulary] tensors with the same
    vocabulary order and frame count. teacher_log_probs must be normalized
    log probabilities (logsumexp ~= 0 per frame), not arbitrary logits.
    """
    if student_logits.ndim != 3 or teacher_log_probs.ndim != 3:
        raise ValueError("student and teacher tensors must be [batch, frames, vocabulary]")
    if student_logits.shape != teacher_log_probs.shape:
        raise ValueError("student and teacher posterior shapes must match exactly; no implicit alignment")
    batch, frames, vocab = student_logits.shape
    validate_ctc_compatibility(student_vocab_sha256, teacher_vocab_sha256,
                               student_logits.shape[1], teacher_log_probs.shape[1])
    if vocab < 2 or not 0 <= int(blank_id) < vocab:
        raise ValueError("invalid vocabulary size or blank_id")
    if temperature <= 0 or blank_weight < 0 or nonblank_weight < 0:
        raise ValueError("temperature must be positive and component weights non-negative")
    teacher_log_probs = teacher_log_probs.detach().float()
    if not torch.isfinite(teacher_log_probs).all():
        raise ValueError("teacher_log_probs contains non-finite values")
    normalizer = torch.logsumexp(teacher_log_probs, dim=-1)
    if torch.max(torch.abs(normalizer)).item() > 1e-3:
        raise ValueError("teacher_log_probs must be normalized log probabilities (logsumexp=0)")

    student_log = F.log_softmax(student_logits.float() / temperature, dim=-1)
    teacher_log = teacher_log_probs / temperature
    teacher_log = teacher_log - torch.logsumexp(teacher_log, dim=-1, keepdim=True)
    student_prob = student_log.exp()
    teacher_prob = teacher_log.exp()

    p_blank = teacher_prob[..., blank_id].clamp(1e-7, 1.0 - 1e-7)
    q_blank = student_prob[..., blank_id].clamp(1e-7, 1.0 - 1e-7)
    blank_kl = p_blank * (p_blank.log() - q_blank.log()) + (1.0 - p_blank) * (
        (1.0 - p_blank).log() - (1.0 - q_blank).log())

    keep = [i for i in range(vocab) if i != blank_id]
    p_nonblank = teacher_prob[..., keep]
    q_nonblank = student_prob[..., keep]
    p_cond = p_nonblank / p_nonblank.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    q_cond = q_nonblank / q_nonblank.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    nonblank_kl = torch.sum(p_cond * (p_cond.clamp_min(1e-8).log() - q_cond.clamp_min(1e-8).log()), dim=-1)
    frame_loss = blank_weight * blank_kl + nonblank_weight * (1.0 - p_blank) * nonblank_kl

    if frame_mask is not None:
        if frame_mask.shape != (batch, frames):
            raise ValueError("frame_mask must have shape [batch, frames]")
        mask = frame_mask.to(device=frame_loss.device, dtype=frame_loss.dtype)
        if torch.any((mask < 0) | (mask > 1)):
            raise ValueError("frame_mask values must be in [0, 1]")
        denominator = mask.sum().clamp_min(1.0)
        loss = (frame_loss * mask).sum() / denominator
    else:
        loss = frame_loss.mean()
    return loss * (temperature ** 2)


def combine_ctc_objectives(
    supervised_loss: torch.Tensor,
    kd_loss: torch.Tensor | None = None,
    kd_weight: float = 0.0,
) -> torch.Tensor:
    if not 0.0 <= kd_weight <= 1.0:
        raise ValueError("kd_weight must be between 0 and 1")
    if kd_loss is None or kd_weight == 0.0:
        return supervised_loss
    return (1.0 - kd_weight) * supervised_loss + kd_weight * kd_loss
