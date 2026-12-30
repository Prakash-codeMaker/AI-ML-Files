#!/usr/bin/env python3
"""Train a small CPU CTC student from FLEURS gold + TinyASR/Pravega consensus.

This is a separate feasibility baseline, not the upstream Zapformer/TDT Micro-v0.
Only FLEURS TRAIN is used for optimization and VALIDATION for development.
FLEURS TEST is never loaded.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import regex
import soundfile as sf
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
for path in (ROOT, EXPERIMENTS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_fleurs_validation_four_language import (  # noqa: E402
    DATASET_ID, DATASET_REVISION, LANGUAGES, SAMPLE_RATE,
    audio_to_array, source_audio_sha256,
)
from sovereign_fast.transcribe import load_pravega, transcribe_one  # noqa: E402
from sovereign_fast.tinyasr_capi import TinyASRPack  # noqa: E402

LANGUAGE_ORDER = ("assamese", "bengali", "hindi", "odia")
LANGUAGE_CODES = {"assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or"}
LANGUAGE_PACKS = {
    "assamese": "gu-bn-pa-si-or-as.tzf",
    "bengali": "gu-bn-pa-si-or-as.tzf",
    "odia": "gu-bn-pa-si-or-as.tzf",
    "hindi": "hi-mr-ur.tzf",
}
N_MELS, N_FFT, HOP_LENGTH, HIDDEN = 80, 400, 160, 128
BLANK, UNK, SPACE = 0, 1, " "


def normalize_text(text: str) -> str:
    value = unicodedata.normalize("NFC", str(text or "")).casefold()
    chars = []
    for char in value:
        category = unicodedata.category(char)
        chars.append(char if category[0] in {"L", "N", "M"} or char.isspace() else " ")
    return " ".join("".join(chars).split())


def edit_distance(left: list[str], right: list[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def score_text(reference: str, hypothesis: str) -> dict[str, int]:
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    ref_words, hyp_words = ref.split(), hyp.split()
    ref_graphs, hyp_graphs = regex.findall(r"\X", ref), regex.findall(r"\X", hyp)
    return {
        "wer_errors": edit_distance(ref_words, hyp_words),
        "wer_units": len(ref_words),
        "cer_errors": edit_distance(ref_graphs, hyp_graphs),
        "cer_units": len(ref_graphs),
    }


def character_similarity(left: str, right: str) -> float:
    a, b = normalize_text(left), normalize_text(right)
    if not a or not b:
        return 0.0
    return max(0.0, 1.0 - edit_distance(list(a), list(b)) / max(len(a), len(b)))


def deterministic_samples(config: str, split: str, count: int, seed: int) -> list[dict[str, Any]]:
    """Stream a bounded, deterministic sample from one pinned, allowed split."""
    from datasets import Audio, load_dataset

    if split not in {"train", "validation"}:
        raise ValueError("only FLEURS train/validation are allowed; TEST is forbidden")
    if count < 1:
        raise ValueError("sample count must be positive")
    stream = load_dataset(
        DATASET_ID, config, split=split, revision=DATASET_REVISION, streaming=True
    ).cast_column("audio", Audio(decode=False))
    stream = stream.shuffle(seed=seed, buffer_size=max(256, count * 4))
    rows, seen = [], set()
    for row in stream:
        if not row.get("transcription") or not isinstance(row.get("audio"), dict):
            continue
        audio_hash = source_audio_sha256(row["audio"])
        if audio_hash in seen:
            continue
        seen.add(audio_hash)
        rows.append({
            "language": LANGUAGES[config]["name"],
            "row_id": str(row.get("id", len(rows))),
            "audio": row["audio"],
            "audio_sha256": audio_hash,
            "reference": str(row["transcription"]),
        })
        if len(rows) == count:
            break
    if len(rows) != count:
        raise RuntimeError(f"FLEURS {config}/{split}: requested {count}, found {len(rows)}")
    return rows


def prepare_records(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for row in rows:
        audio = audio_to_array(row["audio"], sf)
        result.append({**row, "waveform": audio,
                       "duration_seconds": float(len(audio)) / SAMPLE_RATE})
    return result


def run_teachers(
    rows_by_language: dict[str, list[dict[str, Any]]],
    *, library_path: Path, models_dir: Path, threads: int,
) -> dict[str, list[dict[str, Any]]]:
    """Run TinyASR and Pravega over identical samples; callers control split."""
    from time import perf_counter

    output = {}
    for pack_name in ("gu-bn-pa-si-or-as.tzf", "hi-mr-ur.tzf"):
        pack_languages = [
            lang for lang in LANGUAGE_ORDER
            if LANGUAGE_PACKS[lang] == pack_name and rows_by_language.get(lang)
        ]
        if not pack_languages:
            continue
        with TinyASRPack(
            library_path, models_dir / pack_name, models_dir / "silero_vad.onnx",
            threads=threads,
        ) as tiny:
            available = {code.lower() for code in tiny.languages}
            for language in pack_languages:
                code = LANGUAGE_CODES[language]
                if code not in available:
                    raise RuntimeError(f"TinyASR pack lacks language {code}")
                pravega, _ = load_pravega(language, "beam", threads=threads, offline=False)
                route = {"backend": "pravega", "decoder": "beam", "language": language}
                values = []
                try:
                    for row in rows_by_language[language]:
                        audio = row.get("waveform")
                        if audio is None:
                            audio = audio_to_array(row["audio"], sf)
                        duration = len(audio) / SAMPLE_RATE
                        tiny_started = perf_counter()
                        tiny_text = tiny.transcribe(audio, code, beam=4)
                        tiny_latency = perf_counter() - tiny_started
                        pravega_text, pravega_latency, _ = transcribe_one(
                            pravega, route, audio, duration
                        )
                        values.append({
                            **row,
                            "tiny_text": str(tiny_text).strip(),
                            "pravega_text": str(pravega_text).strip(),
                            "tiny_latency_seconds": tiny_latency,
                            "pravega_latency_seconds": float(pravega_latency),
                            "agreement": character_similarity(tiny_text, pravega_text),
                        })
                finally:
                    del pravega
                output[language] = values
    return output


def mel_filterbank() -> torch.Tensor:
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)
    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    low, high = hz_to_mel(0.0), hz_to_mel(SAMPLE_RATE / 2.0)
    points = mel_to_hz(np.linspace(low, high, N_MELS + 2))
    bins = np.floor((N_FFT + 1) * points / SAMPLE_RATE).astype(int)
    matrix = np.zeros((N_MELS, N_FFT // 2 + 1), dtype=np.float32)
    for i in range(N_MELS):
        left, center, right = bins[i:i + 3]
        center, right = max(center, left + 1), max(right, center + 2)
        for k in range(max(0, left), min(center, matrix.shape[1])):
            matrix[i, k] = (k - left) / max(1, center - left)
        for k in range(max(0, center), min(right, matrix.shape[1])):
            matrix[i, k] = (right - k) / max(1, right - center)
    return torch.from_numpy(matrix)


def make_features(audio: np.ndarray, filters: torch.Tensor) -> torch.Tensor:
    signal = torch.as_tensor(np.asarray(audio, dtype=np.float32))
    if signal.ndim != 1 or signal.numel() < N_FFT:
        raise ValueError("expected mono 16 kHz audio of at least 25 ms")
    spectrum = torch.stft(
        signal, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT,
        window=torch.hann_window(N_FFT), center=True, return_complex=True,
    ).abs().pow(2)
    mel = torch.matmul(filters, spectrum).clamp_min_(1e-8)
    features = torch.log(mel).transpose(0, 1)
    return ((features - features.mean(0, keepdim=True)) /
            features.std(0, keepdim=True).clamp_min_(1e-4)).contiguous()


def build_vocabulary(texts: list[str]) -> tuple[list[str], dict[str, int]]:
    characters = sorted({char for text in texts for char in normalize_text(text)})
    tokens = ["<blank>", "<unk>", SPACE]
    tokens.extend(char for char in characters if char != SPACE)
    return tokens, {token: index for index, token in enumerate(tokens)}


def encode_text(text: str, vocab: dict[str, int]) -> list[int]:
    normalized = normalize_text(text)
    if not normalized:
        raise ValueError("cannot encode an empty transcript")
    return [vocab.get(char, UNK) for char in normalized]


def decode_greedy_with_diagnostics(
    frame_ids: list[int], tokens: list[str],
) -> tuple[str, dict[str, float | int]]:
    """CTC greedy collapse plus aggregate-safe diagnostics (never stores tokens)."""
    result, previous = [], None
    blank_frames = 0
    nonblank_labels = set()
    for raw_value in frame_ids:
        value = int(raw_value)
        if value == BLANK:
            blank_frames += 1
        else:
            nonblank_labels.add(value)
        if value != BLANK and value != previous and 0 <= value < len(tokens):
            result.append(tokens[value])
        previous = value
    total_frames = len(frame_ids)
    hypothesis = normalize_text("".join(result))
    return hypothesis, {
        "frames": total_frames,
        "blank_frame_fraction": blank_frames / total_frames if total_frames else 1.0,
        "nonblank_frame_count": total_frames - blank_frames,
        "unique_nonblank_label_count": len(nonblank_labels),
        "predicted_graphemes": len(regex.findall(r"\\X", hypothesis)),
    }


def decode_greedy(frame_ids: list[int], tokens: list[str]) -> str:
    """Backward-compatible public decoder."""
    return decode_greedy_with_diagnostics(frame_ids, tokens)[0]


class MicroCTC(nn.Module):
    """Independent compact CPU baseline: log-mel + BiGRU + character CTC."""
    def __init__(self, vocabulary_size: int, hidden: int = HIDDEN):
        super().__init__()
        self.input_projection = nn.Linear(N_MELS, hidden)
        self.input_norm = nn.LayerNorm(hidden)
        self.encoder = nn.GRU(
            hidden, hidden, num_layers=2, batch_first=True,
            bidirectional=True, dropout=0.10,
        )
        self.dropout = nn.Dropout(0.10)
        self.classifier = nn.Linear(hidden * 2, vocabulary_size)

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.gelu(self.input_norm(self.input_projection(features)))
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        unpacked, _ = pad_packed_sequence(
            encoded, batch_first=True, total_length=x.shape[1]
        )
        return self.classifier(self.dropout(unpacked))


def make_feature_items(
    records: list[dict[str, Any]], filters: torch.Tensor, vocab: dict[str, int],
) -> list[dict[str, Any]]:
    return [{
        "features": make_features(row["waveform"], filters),
        "target": torch.tensor(encode_text(row["transcript"], vocab), dtype=torch.long),
        "language": row["language"], "source": row["source"],
    } for row in records]


def collate_batch(batch: list[dict[str, Any]]):
    feats = [x["features"] for x in batch]
    lengths = torch.tensor([x.shape[0] for x in feats], dtype=torch.long)
    padded = pad_sequence(feats, batch_first=True, padding_value=0.0)
    targets = [x["target"] for x in batch]
    target_lengths = torch.tensor([x.numel() for x in targets], dtype=torch.long)
    return padded, lengths, torch.cat(targets), target_lengths


def train_student(
    train_records: list[dict[str, Any]], validation_records: list[dict[str, Any]],
    *, updates: int, batch_size: int, threads: int, seed: int,
):
    if updates < 1 or not 2 <= batch_size <= 32:
        raise ValueError("updates must be positive and batch_size must be between 2 and 32")
    torch.set_num_threads(threads)
    rng = random.Random(seed)
    gold_counts = {lang: 0 for lang in LANGUAGE_ORDER}
    pseudo_counts = {lang: 0 for lang in LANGUAGE_ORDER}
    for row in train_records:
        (gold_counts if row["source"] == "gold" else pseudo_counts)[row["language"]] += 1
    for lang in LANGUAGE_ORDER:
        if gold_counts[lang] == 0 or pseudo_counts[lang] == 0:
            raise RuntimeError(f"need gold and accepted pseudo labels for {lang}")

    tokens, vocab = build_vocabulary([x["transcript"] for x in train_records])
    filters = mel_filterbank()
    train_items = make_feature_items(train_records, filters, vocab)
    grouped = {
        lang: {
            source: [x for x in train_items if x["language"] == lang and x["source"] == source]
            for source in ("gold", "pseudo")
        } for lang in LANGUAGE_ORDER
    }
    model = MicroCTC(len(tokens))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[240, 480], gamma=0.3
    )
    criterion = nn.CTCLoss(blank=BLANK, zero_infinity=True)
    model.train()
    losses = []
    for step in range(updates):
        batch = []
        for index in range(batch_size):
            lang = LANGUAGE_ORDER[(step * batch_size + index) % len(LANGUAGE_ORDER)]
            source = "gold" if rng.random() < 0.70 else "pseudo"
            batch.append(rng.choice(grouped[lang][source]))
        x, lengths, targets, target_lengths = collate_batch(batch)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x, lengths)
        loss = criterion(logits.log_softmax(-1).transpose(0, 1),
                         targets, lengths, target_lengths)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite CTC loss at update {step + 1}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
        losses.append(float(loss.detach()))

    model.eval()
    validation_items = []
    for row in validation_records:
        validation_items.append({
            **row, "features": make_features(row["waveform"], filters)
        })
    predictions = {lang: [] for lang in LANGUAGE_ORDER}
    with torch.inference_mode():
        for start in range(0, len(validation_items), batch_size):
            batch = validation_items[start:start + batch_size]
            x = pad_sequence([z["features"] for z in batch], batch_first=True)
            lengths = torch.tensor([z["features"].shape[0] for z in batch])
            ids = model(x, lengths).argmax(-1)
            for row, sequence, length in zip(batch, ids, lengths):
                frame_ids = sequence[:int(length)].tolist()
                hypothesis, diagnostics = decode_greedy_with_diagnostics(frame_ids, tokens)
                reference_length = len(regex.findall(r"\\X", normalize_text(row["reference"])))
                predictions[row["language"]].append({
                    "reference": row["reference"],
                    "hypothesis": hypothesis,
                    "blank_frame_fraction": diagnostics["blank_frame_fraction"],
                    "nonblank_frame_count": diagnostics["nonblank_frame_count"],
                    "unique_nonblank_label_count": diagnostics["unique_nonblank_label_count"],
                    "predicted_to_reference_grapheme_ratio": (
                        diagnostics["predicted_graphemes"] / max(1, reference_length)
                    ),
                })
    stats = {
        "updates": updates, "batch_size": batch_size,
        "gold_to_pseudo_sampling_weight": [70, 30],
        "gold_train_clips": sum(gold_counts.values()),
        "accepted_pseudo_train_clips": sum(pseudo_counts.values()),
        "gold_clips_per_language": gold_counts,
        "pseudo_clips_per_language": pseudo_counts,
        "loss_first_10_mean": statistics.mean(losses[:min(10, len(losses))]),
        "loss_last_10_mean": statistics.mean(losses[-min(10, len(losses)):]),
        "loss_min": min(losses),
        "parameter_count": sum(p.numel() for p in model.parameters()),
    }
    return model, tokens, stats, predictions


def aggregate_predictions(rows_by_language: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    per_language, all_scores = {}, []
    for lang, rows in rows_by_language.items():
        scores = [score_text(x["reference"], x["hypothesis"]) for x in rows]
        we, wu = sum(x["wer_errors"] for x in scores), sum(x["wer_units"] for x in scores)
        ce, cu = sum(x["cer_errors"] for x in scores), sum(x["cer_units"] for x in scores)
        per_language[lang] = {
            "clips": len(rows), "WER": we / wu if wu else None,
            "CER_grapheme": ce / cu if cu else None,
            "wer_errors": we, "wer_units": wu,
            "cer_errors": ce, "cer_units": cu,
        }
        diagnostic_keys = (
            "blank_frame_fraction", "nonblank_frame_count",
            "unique_nonblank_label_count", "predicted_to_reference_grapheme_ratio",
        )
        for key in diagnostic_keys:
            values = [float(row[key]) for row in rows if key in row]
            if values:
                per_language[lang][f"mean_{key}"] = statistics.mean(values)
        all_scores.append(per_language[lang])
    valid = [x for x in all_scores if x["WER"] is not None and x["CER_grapheme"] is not None]
    return {
        "per_language": per_language,
        "macro_WER": statistics.mean(x["WER"] for x in valid) if valid else None,
        "macro_CER_grapheme": statistics.mean(x["CER_grapheme"] for x in valid) if valid else None,
        "coverage_complete": set(rows_by_language) == set(LANGUAGE_ORDER),
        "clips": sum(x["clips"] for x in per_language.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--gold-per-language", type=int, default=48)
    parser.add_argument("--pseudo-per-language", type=int, default=48)
    parser.add_argument("--validation-per-language", type=int, default=24)
    parser.add_argument("--agreement", type=float, default=0.88)
    parser.add_argument("--updates", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args()
    if min(args.gold_per_language, args.pseudo_per_language,
           args.validation_per_language) < 8:
        raise SystemExit("each per-language sample count must be at least 8")
    if not 0.0 <= args.agreement <= 1.0:
        raise SystemExit("--agreement must be within [0, 1]")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit("output directory must be empty")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    gold_by_lang, pseudo_pool_by_lang, validation_by_lang = {}, {}, {}
    hidden_pseudo_refs = {}
    for index, (config, info) in enumerate(LANGUAGES.items()):
        lang = info["name"]
        rows = deterministic_samples(
            config, "train", args.gold_per_language + args.pseudo_per_language,
            args.seed + index * 1009,
        )
        gold_by_lang[lang] = prepare_records(rows[:args.gold_per_language])
        pseudo_pool_by_lang[lang] = prepare_records(rows[args.gold_per_language:])
        hidden_pseudo_refs.update({
            row["audio_sha256"]: row["reference"] for row in pseudo_pool_by_lang[lang]
        })
        validation_by_lang[lang] = prepare_records(deterministic_samples(
            config, "validation", args.validation_per_language,
            args.seed + 50_000 + index * 1009,
        ))

    # References are excluded from the pseudo-labeler input by construction.
    teacher_input = {
        lang: [{k: v for k, v in row.items() if k != "reference"}
               for row in rows]
        for lang, rows in pseudo_pool_by_lang.items()
    }
    teacher_outputs = run_teachers(
        teacher_input, library_path=args.library, models_dir=args.models_dir,
        threads=args.threads,
    )
    accepted_pseudo, pseudo_quality = [], {}
    for lang in LANGUAGE_ORDER:
        accepted, rejected, audit = 0, 0, []
        for row in teacher_outputs.get(lang, []):
            if row["agreement"] < args.agreement or not normalize_text(row["tiny_text"]):
                rejected += 1
                continue
            hidden_reference = hidden_pseudo_refs[row["audio_sha256"]]
            audit.append(score_text(hidden_reference, row["tiny_text"]))
            accepted_pseudo.append({
                "language": lang, "waveform": row["waveform"],
                "transcript": row["tiny_text"], "source": "pseudo",
            })
            accepted += 1
        if accepted == 0:
            raise RuntimeError(f"no accepted consensus pseudo labels for {lang}")
        we = sum(x["wer_errors"] for x in audit)
        wu = sum(x["wer_units"] for x in audit)
        pseudo_quality[lang] = {
            "input": len(teacher_outputs.get(lang, [])),
            "accepted": accepted, "rejected": rejected,
            "accepted_teacher_WER_vs_hidden_TRAIN_reference": we / wu if wu else None,
        }

    train_records = []
    for lang, rows in gold_by_lang.items():
        train_records.extend({
            "language": lang, "waveform": row["waveform"],
            "transcript": row["reference"], "source": "gold",
        } for row in rows)
    train_records.extend(accepted_pseudo)
    validation_records = [
        {**row, "language": lang}
        for lang, rows in validation_by_lang.items() for row in rows
    ]

    model, tokens, training_stats, student_predictions = train_student(
        train_records, validation_records, updates=args.updates,
        batch_size=args.batch_size, threads=args.threads, seed=args.seed,
    )
    validation_teacher_inputs = {
        lang: [{k: v for k, v in row.items() if k != "reference"}
               for row in rows]
        for lang, rows in validation_by_lang.items()
    }
    validation_teachers = run_teachers(
        validation_teacher_inputs, library_path=args.library,
        models_dir=args.models_dir, threads=args.threads,
    )
    tiny_predictions, pravega_predictions = {lang: [] for lang in LANGUAGE_ORDER}, {
        lang: [] for lang in LANGUAGE_ORDER
    }
    for lang, rows in validation_teachers.items():
        refs = {x["audio_sha256"]: x["reference"] for x in validation_by_lang[lang]}
        for row in rows:
            reference = refs[row["audio_sha256"]]
            tiny_predictions[lang].append({"reference": reference, "hypothesis": row["tiny_text"]})
            pravega_predictions[lang].append({"reference": reference, "hypothesis": row["pravega_text"]})

    checkpoint_path = args.out_dir / "sovereign_micro_ctc_cpu_pilot.pt"
    torch.save({
        "format": "sovereign-micro-ctc-cpu-pilot-v1",
        "architecture": "80-bin log-mel + 2-layer bidirectional GRU + character CTC",
        "sample_rate_hz": SAMPLE_RATE, "language_order": list(LANGUAGE_ORDER),
        "tokens": tokens, "state_dict": model.state_dict(),
    }, checkpoint_path)
    checkpoint_bytes = checkpoint_path.stat().st_size
    summary = {
        "status": "trained_and_evaluated",
        "experiment": "SOVEREIGN Micro CTC CPU pilot; separate from Zapformer/TDT Micro-v0",
        "dataset": {
            "id": DATASET_ID, "revision": DATASET_REVISION, "license": "CC-BY-4.0",
            "training_split": "train", "development_split": "validation",
            "test_split_accessed": False, "test_transcripts_read": False,
            "train_speakers_vs_dev": (
                "FLEURS dataset description states TRAIN speakers differ from DEV/TEST; "
                "this schema has no stable speaker IDs, so no speaker-cluster CI is claimed."
            ),
            "gold_train_clips": sum(len(x) for x in gold_by_lang.values()),
            "pseudo_pool_clips": sum(len(x) for x in pseudo_pool_by_lang.values()),
            "validation_clips": sum(len(x) for x in validation_by_lang.values()),
        },
        "pseudo_labelling": {
            "teachers": ["TinyASR INT4", "Pravega beam+LM"],
            "minimum_character_similarity": args.agreement,
            "per_language": pseudo_quality,
            "note": (
                "Pseudo-pool references were withheld from teachers and optimization. "
                "They were consulted only after consensus acceptance to audit label quality."
            ),
        },
        "training": training_stats,
        "validation": {
            "student_micro_ctc": aggregate_predictions(student_predictions),
            "tinyasr_int4": aggregate_predictions(tiny_predictions),
            "pravega_beam": aggregate_predictions(pravega_predictions),
            "metrics": "WER and Unicode extended-grapheme CER after shared normalization",
            "note": "Small DEV feasibility sample, not a final benchmark or promotion gate.",
        },
        "artifact": {
            "checkpoint": checkpoint_path.name, "checkpoint_bytes": checkpoint_bytes,
            "checkpoint_mib": round(checkpoint_bytes / (1024 ** 2), 4),
            "parameter_count": training_stats["parameter_count"],
            "int4_export_performed": False,
        },
        "compute": {
            "device": "CPU", "threads": args.threads, "paid_compute": False,
            "elapsed_seconds": round(time.perf_counter() - started, 2),
        },
        "isolation": {
            "train_only_pseudo_labelling": True, "validation_used_only_for_development": True,
            "test_accessed": False, "audio_uploaded": False, "transcripts_uploaded": False,
            "per_record_predictions_uploaded": False, "protected_checkpoint_mutated": False,
            "default_routing_changed": False,
        },
        "limitations": [
            "This is a small CTC feasibility baseline, not the intended Zapformer-v10/TDT student.",
            "No INT4 or TinyASR-compatible TZF export was performed.",
            "The sample is small and scripted, not natural conversational speech.",
            "Teacher agreement is not a correctness guarantee.",
            "A successful training run does not establish that the student beats TinyASR.",
        ],
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": summary["status"], "training": summary["training"],
        "validation": summary["validation"], "pseudo_labelling": pseudo_quality,
        "checkpoint_bytes": checkpoint_bytes, "test_accessed": False,
        "elapsed_seconds": summary["compute"]["elapsed_seconds"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
