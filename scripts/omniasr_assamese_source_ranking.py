#!/usr/bin/env python3
"""Rank Assamese source languages from OmniASR representations and TRAIN-only coverage.

This is a source-selection audit, not adapter training. It samples unique FLEURS
TRAIN sentence IDs only, extracts hidden states from the pinned CTC checkpoint,
and reports representation similarity plus grapheme/script overlap. It never
loads validation or TEST splits and does not infer speaker identities.
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

MODEL_ID = "hf-audio/omniasr-ctc-300m-v2"
MODEL_REVISION = "fb9c4942543c9f3dbfa09df7d448618dd47cd1b5"
DATASET_ID = "google/fleurs"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
DATASET_SPLIT = "train"
SAMPLE_COUNT_PER_LANGUAGE = 50
SAMPLE_SEED = 20261229
SAMPLE_RATE = 16_000
LANGUAGES = {
    "as_in": "Assamese",
    "bn_in": "Bengali",
    "hi_in": "Hindi",
    "ta_in": "Tamil",
}
DEPTH_BANDS = {
    "layers_0_5": (1, 7),
    "layers_6_11": (7, 13),
    "layers_12_17": (13, 19),
    "layers_18_23": (19, 25),
}
OUTPUT = Path("reports/omniasr_assamese_source_ranking.json")


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFC", str(value or "")).casefold()
    chars = []
    for char in value:
        if unicodedata.category(char).startswith("P"):
            continue
        chars.append(" " if char.isspace() else char)
    return " ".join("".join(chars).split())


def graphemes(value: str, regex) -> list[str]:
    return regex.findall(r"\X", normalize_text(value))


def unit_vector(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in values))
    if norm <= 1e-12:
        raise ValueError("zero-norm representation vector")
    return [x / norm for x in values]


def mean_vector(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        raise ValueError("cannot calculate a centroid without vectors")
    width = len(vectors[0])
    if any(len(v) != width for v in vectors):
        raise ValueError("representation vectors have inconsistent dimensions")
    return [sum(v[i] for v in vectors) / len(vectors) for i in range(width)]


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("cosine vectors have different dimensions")
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na <= 1e-12 or nb <= 1e-12:
        raise ValueError("cannot calculate cosine for a zero-norm vector")
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def representation_similarity(
    per_language_vectors: dict[str, list[list[float]]],
) -> dict[str, Any]:
    centroids = {
        lang: unit_vector(mean_vector([unit_vector(v) for v in vectors]))
        for lang, vectors in per_language_vectors.items()
    }
    languages = sorted(centroids)
    global_mean = mean_vector([centroids[lang] for lang in languages])
    centered = {
        lang: unit_vector([
            value - mean
            for value, mean in zip(centroids[lang], global_mean)
        ])
        for lang in languages
    }
    raw_matrix = {
        lang: {other: cosine(centroids[lang], centroids[other]) for other in languages}
        for lang in languages
    }
    centered_matrix = {
        lang: {other: cosine(centered[lang], centered[other]) for other in languages}
        for lang in languages
    }
    return {
        "raw_cosine_matrix": raw_matrix,
        "mean_centered_cosine_matrix": centered_matrix,
        "sample_count_by_language": {
            lang: len(vectors) for lang, vectors in per_language_vectors.items()
        },
    }


def script_class(grapheme: str) -> str:
    names = [unicodedata.name(ch, "UNKNOWN") for ch in grapheme if not ch.isspace()]
    if not names:
        return "SPACE"
    name = " ".join(names)
    if "BENGALI" in name:
        return "BENGALI"
    if "DEVANAGARI" in name:
        return "DEVANAGARI"
    if "TAMIL" in name:
        return "TAMIL"
    if any(word in name for word in ("LATIN",)):
        return "LATIN"
    if any(word in name for word in ("ARABIC",)):
        return "ARABIC"
    if any(word in name for word in ("ORIYA", "ODIA")):
        return "ODIA"
    return name.split()[0]


def language_coverage(
    target_texts: list[str],
    source_texts: dict[str, list[str]],
    tokenizer,
    regex,
) -> dict[str, Any]:
    target_counts: Counter[str] = Counter()
    for text in target_texts:
        target_counts.update(graphemes(text, regex))
    if not target_counts:
        raise ValueError("target TRAIN transcripts produced no graphemes")

    target_symbols = set(target_counts)
    target_scripts: Counter[str] = Counter()
    for symbol, count in target_counts.items():
        target_scripts[script_class(symbol)] += count

    unk_id = getattr(tokenizer, "unk_token_id", None)
    tokenizable = set()
    for symbol in target_symbols:
        token_ids = tokenizer.encode(symbol, add_special_tokens=False)
        if token_ids and (unk_id is None or unk_id not in token_ids):
            tokenizable.add(symbol)

    per_source = {}
    for source, texts in source_texts.items():
        source_symbols: set[str] = set()
        for text in texts:
            source_symbols.update(graphemes(text, regex))
        overlap = target_symbols & source_symbols
        weighted_count = sum(target_counts[g] for g in overlap)
        scripts_covered = Counter()
        scripts_total = Counter(target_scripts)
        for symbol in overlap:
            scripts_covered[script_class(symbol)] += target_counts[symbol]
        per_source[source] = {
            "unique_target_grapheme_coverage": len(overlap) / len(target_symbols),
            "target_frequency_weighted_grapheme_coverage": (
                weighted_count / sum(target_counts.values())
            ),
            "source_unique_graphemes": len(source_symbols),
            "overlap_unique_graphemes": len(overlap),
            "coverage_by_target_script_frequency": {
                script: (
                    scripts_covered[script] / scripts_total[script]
                    if scripts_total[script] else 0.0
                )
                for script in sorted(scripts_total)
            },
        }
    return {
        "target_unique_graphemes": len(target_symbols),
        "target_grapheme_tokens_representable_by_ctc_tokenizer": (
            len(tokenizable) / len(target_symbols)
        ),
        "target_grapheme_script_frequency": dict(target_scripts),
        "source_overlap": per_source,
        "warning": (
            "Grapheme overlap is not phonetic similarity. Shared script and "
            "punctuation can inflate overlap; treat this as a secondary feature."
        ),
    }


def sample_unique_sentence_groups(dataset, count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    reservoir: list[dict[str, Any]] = []
    seen: set[int] = set()
    for row in dataset:
        sentence_id = int(row["id"])
        if sentence_id in seen:
            continue
        seen.add(sentence_id)
        record = {
            "sentence_id": sentence_id,
            "audio": row["audio"],
            "transcription": str(row["transcription"]),
        }
        if len(reservoir) < count:
            reservoir.append(record)
        else:
            slot = rng.randrange(len(seen))
            if slot < count:
                reservoir[slot] = record
    if len(reservoir) < count:
        raise ValueError(f"Requested {count} unique TRAIN sentence groups; found {len(reservoir)}")
    reservoir.sort(key=lambda row: row["sentence_id"])
    return reservoir


def load_waveform(audio: dict[str, Any], soundfile):
    raw = audio.get("bytes")
    path = audio.get("path")
    if raw is not None:
        waveform, rate = soundfile.read(io.BytesIO(raw), dtype="float32")
    elif path:
        waveform, rate = soundfile.read(path, dtype="float32")
    else:
        raise ValueError("FLEURS audio has no bytes or path")
    if getattr(waveform, "ndim", 1) == 2:
        waveform = waveform.mean(axis=1)
    if int(rate) != SAMPLE_RATE or len(waveform) == 0:
        raise ValueError(f"Expected non-empty {SAMPLE_RATE} Hz audio; got {rate} Hz")
    return waveform


def hidden_vectors(model, processor, rows, soundfile, torch, language: str):
    output = {band: [] for band in DEPTH_BANDS}
    texts = []
    ids = []
    model.eval()
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            waveform = load_waveform(row["audio"], soundfile)
            inputs = processor(
                waveform,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
            )
            inputs.to(model.device, dtype=model.dtype)
            result = model(**inputs, output_hidden_states=True)
            hidden = result.hidden_states
            if hidden is None or len(hidden) != 25:
                raise RuntimeError(
                    f"Expected embedding + 24 encoder states; received "
                    f"{None if hidden is None else len(hidden)}"
                )
            for band, (start, stop) in DEPTH_BANDS.items():
                # Each recording is reduced to one mean-pooled vector per depth band.
                band_layer_means = [
                    layer[0].float().mean(dim=0)
                    for layer in hidden[start:stop]
                ]
                vector = torch.stack(band_layer_means, dim=0).mean(dim=0)
                output[band].append(vector.cpu().tolist())
            texts.append(row["transcription"])
            ids.append(row["sentence_id"])
            if index % 10 == 0:
                print(
                    f"{language}: extracted {index}/{len(rows)} TRAIN sentence groups",
                    flush=True,
                )
    return output, texts, ids


def main() -> int:
    import numpy as np
    import regex
    import soundfile
    import torch
    from datasets import Audio, load_dataset
    from transformers import AutoModelForCTC, AutoProcessor

    torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "4"))))
    torch.set_num_interop_threads(1)
    if torch.cuda.is_available():
        raise RuntimeError("Source ranking must run CPU-only.")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCTC.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.to("cpu")
    model.eval()
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
        raise RuntimeError("Pinned OmniASR processor does not expose a compatible CTC tokenizer")

    per_language_band_vectors: dict[str, dict[str, list[list[float]]]] = {}
    language_texts: dict[str, list[str]] = {}
    sample_ids = {}
    train_rows_available = {}

    for index, (config, label) in enumerate(LANGUAGES.items()):
        print(f"Loading FLEURS TRAIN only: {label} ({config})", flush=True)
        dataset = load_dataset(
            DATASET_ID,
            config,
            split=DATASET_SPLIT,
            revision=DATASET_REVISION,
            streaming=True,
        ).cast_column("audio", Audio(decode=False))
        rows = sample_unique_sentence_groups(
            dataset,
            SAMPLE_COUNT_PER_LANGUAGE,
            SAMPLE_SEED + index * 1009,
        )
        bands, texts, ids = hidden_vectors(
            model, processor, rows, soundfile, torch, config
        )
        per_language_band_vectors[config] = bands
        language_texts[config] = texts
        sample_ids[config] = ids
        train_rows_available[config] = len(rows)

    # Rank languages for Assamese separately at each encoder depth band.
    similarities = {
        band: representation_similarity({
            lang: per_language_band_vectors[lang][band]
            for lang in LANGUAGES
        })
        for band in DEPTH_BANDS
    }
    as_target = "as_in"
    source_scores = {}
    for band, result in similarities.items():
        centered = result["mean_centered_cosine_matrix"][as_target]
        raw = result["raw_cosine_matrix"][as_target]
        source_scores[band] = {
            source: {
                "raw_cosine": raw[source],
                "mean_centered_cosine": centered[source],
            }
            for source in LANGUAGES if source != as_target
        }

    coverage = language_coverage(
        language_texts[as_target],
        {lang: texts for lang, texts in language_texts.items() if lang != as_target},
        tokenizer,
        regex,
    )
    report = {
        "status": "PASS",
        "experiment_type": "OmniASR_CTC_Assamese_source_selection_audit",
        "model": {
            "id": MODEL_ID,
            "revision": MODEL_REVISION,
            "parameter_count": sum(int(p.numel()) for p in model.parameters()),
            "hidden_size": int(model.config.audio_config.hidden_size),
            "encoder_layers": int(model.config.audio_config.num_hidden_layers),
            "hidden_state_count_including_embedding": 25,
        },
        "dataset": {
            "id": DATASET_ID,
            "revision": DATASET_REVISION,
            "split": "train",
            "configs": list(LANGUAGES),
            "samples_per_language": SAMPLE_COUNT_PER_LANGUAGE,
            "sample_seed": SAMPLE_SEED,
            "publisher_test_rows_read": 0,
            "publisher_validation_rows_read": 0,
            "sample_sentence_ids": sample_ids,
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "datasets": __import__("datasets").__version__,
            "numpy": np.__version__,
            "soundfile": soundfile.__version__,
            "regex": regex.__version__,
            "device": "cpu",
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_threads": torch.get_num_threads(),
        },
        "depth_bands": {
            name: {"first_encoder_layer_1based": start, "last_encoder_layer_1based": stop - 1}
            for name, (start, stop) in DEPTH_BANDS.items()
        },
        "representation_similarity": similarities,
        "assamese_source_scores_by_depth": source_scores,
        "ctc_grapheme_coverage": coverage,
        "genealogical_similarity": {
            "status": "not_computed",
            "reason": "No pinned Glottolog/URIEL vector dataset is included in this audit; no values are guessed.",
        },
        "interpretation_limits": [
            "FLEURS is read speech and its converted schema provides no row-level speaker IDs.",
            "Representation cosine is a model-specific acoustic similarity measure, not proof of genealogical or phonetic relatedness.",
            "Grapheme overlap is secondary and must not dominate source selection.",
            "All source ranking uses publisher TRAIN only; validation and TEST were not accessed.",
            "This report selects candidates for a controlled experiment; it does not demonstrate that transfer improves ASR.",
        ],
    }
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "samples_per_language": SAMPLE_COUNT_PER_LANGUAGE,
        "assamese_source_scores_by_depth": source_scores,
        "ctc_grapheme_coverage": coverage["source_overlap"],
        "report": str(OUTPUT),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
