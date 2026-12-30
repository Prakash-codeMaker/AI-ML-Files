#!/usr/bin/env python3
"""Audit whether the 640-update CTC checkpoint fits gold TRAIN but collapses on DEV.

Only the already-used FLEURS TRAIN sample and the existing VALIDATION sample are
read. Publisher TEST is forbidden. Output is aggregate-only; no audio, transcripts
or per-record hypotheses are written.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.nn.utils.rnn import pad_sequence

from train_fleurs_micro_ctc_pilot import (
    DATASET_REVISION,
    LANGUAGES,
    LANGUAGE_ORDER,
    MicroCTC,
    audio_to_array,
    decode_greedy_with_diagnostics,
    deterministic_samples,
    make_features,
    normalize_text,
    prepare_records,
    score_text,
)


def evaluate_split(
    model: MicroCTC,
    tokens: list[str],
    records_by_language: dict[str, list[dict[str, Any]]],
    batch_size: int,
) -> dict[str, Any]:
    by_language: dict[str, list[dict[str, float | int]]] = {
        lang: [] for lang in LANGUAGE_ORDER
    }
    all_top1: dict[int, int] = {}
    posterior_blank: list[float] = []
    max_probabilities: list[float] = []
    entropies: list[float] = []

    items = []
    filters = __import__("train_fleurs_micro_ctc_pilot").mel_filterbank()
    for lang in LANGUAGE_ORDER:
        for row in records_by_language[lang]:
            items.append({
                "language": lang,
                "reference": row["reference"],
                "features": make_features(row["waveform"], filters),
            })

    model.eval()
    with torch.inference_mode():
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            x = pad_sequence([row["features"] for row in batch], batch_first=True)
            lengths = torch.tensor([row["features"].shape[0] for row in batch])
            logits = model(x, lengths)
            probs = logits.softmax(-1)
            ids = probs.argmax(-1)
            for row, prob, sequence, length in zip(batch, probs, ids, lengths):
                valid = int(length)
                frame_prob = prob[:valid]
                frame_ids = sequence[:valid].tolist()
                hypothesis, diag = decode_greedy_with_diagnostics(frame_ids, tokens)
                score = score_text(row["reference"], hypothesis)
                ref_len = max(1, len(__import__("regex").findall(
                    r"\\X", normalize_text(row["reference"])
                )))
                diag_row = {
                    **score,
                    "blank_frame_fraction": float(diag["blank_frame_fraction"]),
                    "nonblank_frame_count": int(diag["nonblank_frame_count"]),
                    "unique_nonblank_label_count": int(diag["unique_nonblank_label_count"]),
                    "predicted_to_reference_grapheme_ratio": (
                        float(diag["predicted_graphemes"]) / ref_len
                    ),
                }
                by_language[row["language"]].append(diag_row)
                posterior_blank.extend(frame_prob[:, 0].tolist())
                max_probabilities.extend(frame_prob.max(-1).values.tolist())
                entropy = -(frame_prob.clamp_min(1e-12) *
                            frame_prob.clamp_min(1e-12).log()).sum(-1)
                entropies.extend(entropy.tolist())
                unique, counts = torch.unique(sequence[:valid], return_counts=True)
                for token_id, count in zip(unique.tolist(), counts.tolist()):
                    all_top1[int(token_id)] = all_top1.get(int(token_id), 0) + int(count)

    per_language: dict[str, Any] = {}
    for lang, rows in by_language.items():
        wer_errors = sum(int(row["wer_errors"]) for row in rows)
        wer_units = sum(int(row["wer_units"]) for row in rows)
        cer_errors = sum(int(row["cer_errors"]) for row in rows)
        cer_units = sum(int(row["cer_units"]) for row in rows)
        per_language[lang] = {
            "clips": len(rows),
            "WER": wer_errors / wer_units if wer_units else None,
            "CER_grapheme": cer_errors / cer_units if cer_units else None,
            "mean_blank_frame_fraction": statistics.mean(
                float(row["blank_frame_fraction"]) for row in rows
            ),
            "mean_nonblank_frame_count": statistics.mean(
                int(row["nonblank_frame_count"]) for row in rows
            ),
            "mean_unique_nonblank_label_count": statistics.mean(
                int(row["unique_nonblank_label_count"]) for row in rows
            ),
            "mean_predicted_to_reference_grapheme_ratio": statistics.mean(
                float(row["predicted_to_reference_grapheme_ratio"]) for row in rows
            ),
        }
    valid_wer = [row["WER"] for row in per_language.values() if row["WER"] is not None]
    valid_cer = [row["CER_grapheme"] for row in per_language.values()
                 if row["CER_grapheme"] is not None]
    total_frames = sum(all_top1.values())
    top1 = sorted(all_top1.items(), key=lambda pair: pair[1], reverse=True)[:12]
    return {
        "per_language": per_language,
        "macro_WER": statistics.mean(valid_wer) if valid_wer else None,
        "macro_CER_grapheme": statistics.mean(valid_cer) if valid_cer else None,
        "clips": sum(len(rows) for rows in by_language.values()),
        "overall_blank_frame_fraction": (
            all_top1.get(0, 0) / total_frames if total_frames else None
        ),
        "mean_blank_posterior": statistics.mean(posterior_blank) if posterior_blank else None,
        "mean_max_frame_probability": statistics.mean(max_probabilities)
            if max_probabilities else None,
        "mean_frame_entropy_nats": statistics.mean(entropies) if entropies else None,
        "top1_token_ids_and_frame_counts": [
            {"token_id": token_id, "frame_count": count} for token_id, count in top1
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--gold-per-language", type=int, default=48)
    parser.add_argument("--validation-per-language", type=int, default=24)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    tokens = payload["tokens"]
    model = MicroCTC(vocabulary_size=len(tokens))
    model.load_state_dict(payload["state_dict"], strict=True)

    train_by_language: dict[str, list[dict[str, Any]]] = {}
    validation_by_language: dict[str, list[dict[str, Any]]] = {}
    for index, (config, info) in enumerate(LANGUAGES.items()):
        lang = info["name"]
        # Recreate exactly the first 48 TRAIN gold clips used in the run.
        train_rows = deterministic_samples(
            config, "train", args.gold_per_language * 2,
            args.seed + index * 1009,
        )
        train_by_language[lang] = prepare_records(train_rows[:args.gold_per_language])
        validation_by_language[lang] = prepare_records(deterministic_samples(
            config, "validation", args.validation_per_language,
            args.seed + 50_000 + index * 1009,
        ))

    result = {
        "status": "audited",
        "checkpoint_format": payload.get("format"),
        "architecture": payload.get("architecture"),
        "dataset": {
            "id": "google/fleurs",
            "revision": DATASET_REVISION,
            "train_split": "train",
            "dev_split": "validation",
            "publisher_test_accessed": False,
            "audio_or_text_uploaded": False,
            "per_record_predictions_uploaded": False,
        },
        "checkpoint": {
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "blank_classifier_bias": float(model.classifier.bias[0].item()),
            "highest_classifier_bias_token_ids": [
                int(i) for i in torch.topk(model.classifier.bias, k=8).indices.tolist()
            ],
        },
        "gold_train_diagnostics": evaluate_split(
            model, tokens, train_by_language, batch_size=8
        ),
        "validation_diagnostics": evaluate_split(
            model, tokens, validation_by_language, batch_size=8
        ),
        "interpretation_note": (
            "Comparing gold TRAIN against VALIDATION helps separate optimization/"
            "decoder failure from generalization failure. This is diagnostic only, "
            "not a model-selection or promotion result."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
