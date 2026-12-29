#!/usr/bin/env python3
"""Sentence-grouped FLEURS validation comparison for four Indic ASR languages.

This is a separate, read-speech DEV track. The converted FLEURS schema used here
does not expose speaker IDs, so uncertainty is sentence-group clustered, never
described as speaker-disjoint. Publisher TEST is never loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import statistics
import sys
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sovereign_fast.transcribe import (
    PRAVEGA_REV, SRAVAANI_REV, SRAVAANI_LANGUAGES,
    load_pravega, load_sravaani, read_audio, transcribe_one,
)

DATASET_ID = "google/fleurs"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
DATASET_SPLIT = "validation"
DATASET_LICENSE = "CC-BY-4.0"
MODEL_OMNI_ID = "hf-audio/omniasr-ctc-300m-v2"
MODEL_OMNI_REVISION = "fb9c4942543c9f3dbfa09df7d448618dd47cd1b5"
MODEL_WHISPER_ID = "openai/whisper-large-v3-turbo"
MODEL_WHISPER_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
# Public, non-gated INT8 export of AI4Bharat IndicConformer-600M.
# Immutable Hugging Face commit.
MODEL_INDICCONFORMER_ID = "yashwork-byte/indic-conformer-600m-int8-onnx"
MODEL_INDICCONFORMER_REVISION = "9c590ef62f537c30de47df62e525539938549f13"
INDICCONFORMER_LANGUAGE_CODES = {
    "assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or",
}
INDICCONFORMER_REQUIRED_LANGUAGE_CODES = tuple(INDICCONFORMER_LANGUAGE_CODES.values())
# Public Q8_0 GGUF conversion of SraVaani 1.5, pinned to an immutable commit.
MODEL_SRAVAANI15_GGUF_ID = "RamanaS25/sravaani-1.5-gguf"
MODEL_SRAVAANI15_GGUF_REVISION = "5cae75a8747d22c965dea4904f47139318612228"
MODEL_SRAVAANI15_GGUF_FILE = "sravaani-1.5-Q8_0.gguf"
SRAVAANI15_GGUF_SCHEDULED_LANGUAGE_CODES = (
    "as", "bn", "brx", "doi", "gu", "hi", "kn", "ks", "kok", "mai", "ml",
    "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur",
)
SRAVAANI15_GGUF_TARGET_LANGUAGE_CODES = {
    "assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or",
}
MODEL_GEMINI_ID = "gemini-transcribe-1"
GEMINI_LANGUAGE_CODES = {
    "assamese": "as-IN",
    "bengali": "bn-IN",
    "hindi": "hi-IN",
    "odia": "or-IN",
}
GEMINI_LANGUAGE_READINESS = {
    "assamese": "experimental",
    "bengali": "experimental",
    "hindi": "supported",
    "odia": "experimental",
}
MODEL_VAKYA_ID = "ashishkblink/vakya-asr"
MODEL_VAKYA_REVISION = "3841cd6e8b38a7f1866a4be6bb5e5baa6ccbf2e0"
VAKYA_LANGUAGE_CODES = {
    "assamese": "as",
    "bengali": "bn",
    "hindi": "hi",
    "odia": "or",
}
VAKYA_LICENSE_NOTICE = (
    "Apache-2.0 components plus Gemma 3 270M derivative subject to Google Gemma Terms; "
    "benchmark only until the account holder reviews the full terms and restrictions."
)
WHISPER_LANGUAGE_PROMPTS = {
    "assamese": "assamese",
    "bengali": "bengali",
    "hindi": "hindi",
}
WHISPER_UNSUPPORTED_LANGUAGES = ("odia",)
LANGUAGES = {
    "as_in": {"name": "assamese", "display_name": "Assamese", "model_code": "asm"},
    "bn_in": {"name": "bengali", "display_name": "Bengali", "model_code": "ben"},
    "hi_in": {"name": "hindi", "display_name": "Hindi", "model_code": "hin"},
    "or_in": {"name": "odia", "display_name": "Odia", "model_code": "ory"},
}
MODEL_NAMES = (
    "pravega_beam", "sravaani_int8", "omniasr_ctc_300m_v2",
    "whisper_large_v3_turbo", "vakya_hima_asr", "gemini_transcribe_1",
    "indicconformer_int8_ctc", "indicconformer_int8_rnnt",
    "sravaani15_gguf_q8",
)
DEFAULT_MODEL_NAMES = (
    "pravega_beam", "sravaani_int8", "omniasr_ctc_300m_v2",
    "whisper_large_v3_turbo",
)
SAMPLE_RATE = 16_000


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFC", str(value or "")).casefold()
    chars = []
    for char in value:
        category = unicodedata.category(char)
        chars.append(char if category[0] in {"L", "N", "M"} or char.isspace() else " ")
    return " ".join("".join(chars).split())


def edit_distance(left: list[str], right: list[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, token_left in enumerate(left, 1):
        current = [i]
        for j, token_right in enumerate(right, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (token_left != token_right),
            ))
        previous = current
    return previous[-1]


def score_pair(reference: str, hypothesis: str) -> dict[str, int]:
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    ref_words, hyp_words = ref.split(), hyp.split()
    return {
        "wer_errors": edit_distance(ref_words, hyp_words),
        "wer_units": len(ref_words),
        "cer_errors": edit_distance(list(ref), list(hyp)),
        "cer_units": len(ref),
    }


def deterministic_reservoir(dataset, count: int, seed: int) -> tuple[list[dict[str, Any]], int]:
    if count < 1:
        raise ValueError("sample count must be positive")
    rng = random.Random(seed)
    reservoir: list[dict[str, Any]] = []
    seen = 0
    for row in dataset:
        if not isinstance(row, dict) or not row.get("transcription"):
            raise ValueError("FLEURS row must be an object with transcription")
        if not isinstance(row.get("audio"), dict):
            raise ValueError("FLEURS row lacks audio metadata")
        if row.get("id") is None:
            raise ValueError("FLEURS row lacks publisher sentence/group ID")
        if seen < count:
            reservoir.append(row)
        else:
            slot = rng.randrange(seen + 1)
            if slot < count:
                reservoir[slot] = row
        seen += 1
    if len(reservoir) < count:
        raise ValueError(f"requested {count} validation clips but found only {seen}")
    reservoir.sort(key=lambda row: (str(row["id"]), str(row.get("path") or "")))
    return reservoir, seen


def source_audio_sha256(audio: dict[str, Any]) -> str:
    raw = audio.get("bytes")
    path = audio.get("path")
    if raw is not None:
        return hashlib.sha256(bytes(raw)).hexdigest()
    if path:
        digest = hashlib.sha256()
        with Path(str(path)).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    raise ValueError("FLEURS audio has neither bytes nor a local path")


def audio_to_array(audio: dict[str, Any], soundfile):
    raw = audio.get("bytes")
    path = audio.get("path")
    source = io.BytesIO(raw) if raw is not None else path
    if source is None:
        raise ValueError("FLEURS audio has neither bytes nor a path")
    array, sample_rate = soundfile.read(source, dtype="float32", always_2d=True)
    if int(sample_rate) != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz FLEURS audio, got {sample_rate}")
    if array.size == 0:
        raise ValueError("empty FLEURS audio")
    return array.mean(axis=1).astype("float32", copy=False)


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    return ordered[low] * (high - position) + ordered[high] * (position - low)


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_language = defaultdict(list)
    for row in rows:
        by_language[row["language"]].append(row)
    per_language = {}
    for language, items in by_language.items():
        we = sum(x["wer_errors"] for x in items)
        wu = sum(x["wer_units"] for x in items)
        ce = sum(x["cer_errors"] for x in items)
        cu = sum(x["cer_units"] for x in items)
        per_language[language] = {
            "clips": len(items),
            "sentence_groups": len({str(x["sentence_group_id"]) for x in items}),
            "WER": we / wu if wu else None,
            "CER": ce / cu if cu else None,
            "wer_errors": we,
            "wer_units": wu,
            "cer_errors": ce,
            "cer_units": cu,
            "latency_seconds_mean": statistics.mean(x["latency_seconds"] for x in items),
            "RTF_mean": statistics.mean(
                x["latency_seconds"] / x["audio_seconds"]
                for x in items if x["audio_seconds"] > 0
            ),
        }
    langs = sorted(per_language)
    full = set(langs) == {entry["name"] for entry in LANGUAGES.values()}
    valid = [per_language[x] for x in langs if per_language[x]["WER"] is not None]
    latency = [x["latency_seconds"] for x in rows]
    rtf = [x["latency_seconds"] / x["audio_seconds"] for x in rows if x["audio_seconds"] > 0]
    return {
        "per_language": per_language,
        "micro_WER": sum(x["wer_errors"] for x in valid) / sum(x["wer_units"] for x in valid),
        "micro_CER": sum(x["cer_errors"] for x in valid) / sum(x["cer_units"] for x in valid),
        "macro_WER": statistics.mean(x["WER"] for x in valid) if full else None,
        "macro_CER": statistics.mean(x["CER"] for x in valid) if full else None,
        "macro_WER_on_covered_languages": statistics.mean(x["WER"] for x in valid),
        "macro_CER_on_covered_languages": statistics.mean(x["CER"] for x in valid),
        "coverage_complete": full,
        "coverage_languages": langs,
        "latency_seconds": {
            "mean": statistics.mean(latency) if latency else None,
            "p50": _percentile(latency, 0.5),
            "p90": _percentile(latency, 0.9),
        },
        "real_time_factor": {
            "mean": statistics.mean(rtf) if rtf else None,
            "p50": _percentile(rtf, 0.5),
            "p90": _percentile(rtf, 0.9),
        },
    }


def _sentence_groups(rows: list[dict[str, Any]]):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["language"]][str(row["sentence_group_id"])].append(row)
    return grouped


def paired_sentence_bootstrap(
    scored_by_model: dict[str, list[dict[str, Any]]],
    baseline: str = "pravega_beam",
    replicates: int = 2000,
    seed: int = 20261229,
) -> dict[str, Any]:
    grouped = {name: _sentence_groups(rows) for name, rows in scored_by_model.items()}
    if baseline not in grouped:
        return {"note": f"include {baseline} to calculate paired intervals"}
    results = {}
    baseline_rows = scored_by_model[baseline]
    for candidate, candidate_rows in scored_by_model.items():
        if candidate == baseline:
            continue
        baseline_hashes = {x["audio_sha256"] for x in baseline_rows}
        candidate_hashes = {x["audio_sha256"] for x in candidate_rows}
        common = baseline_hashes & candidate_hashes
        common_languages = sorted({
            row["language"] for row in baseline_rows
            if row["audio_sha256"] in common
        })
        if not common:
            continue
        base_common = [x for x in baseline_rows if x["audio_sha256"] in common]
        cand_common = [x for x in candidate_rows if x["audio_sha256"] in common]
        base_groups = _sentence_groups(base_common)
        cand_groups = _sentence_groups(cand_common)
        if any(set(base_groups[lang]) != set(cand_groups[lang]) for lang in common_languages):
            raise ValueError(f"baseline/candidate sentence groups differ for {candidate}")
        rng = random.Random(seed)
        deltas = []
        per_language_draws = {lang: [] for lang in common_languages}
        for _ in range(replicates):
            base_rates, cand_rates = [], []
            for lang in common_languages:
                group_ids = sorted(base_groups[lang])
                selected = [rng.choice(group_ids) for _ in group_ids]
                def rate(groups):
                    errors = units = 0
                    for group_id in selected:
                        for row in groups[lang][group_id]:
                            errors += row["wer_errors"]
                            units += row["wer_units"]
                    return errors / units
                base_rate = rate(base_groups)
                cand_rate = rate(cand_groups)
                base_rates.append(base_rate)
                cand_rates.append(cand_rate)
                per_language_draws[lang].append((base_rate - cand_rate) * 100.0)
            deltas.append((statistics.mean(base_rates) - statistics.mean(cand_rates)) * 100.0)
        results[candidate] = {
            "shared_languages": common_languages,
            "paired_clips": len(common),
            "baseline": baseline,
            "candidate": candidate,
            "macro_improvement_percentage_points": (
                aggregate(base_common)["macro_WER"] - aggregate(cand_common)["macro_WER"]
            ) * 100.0 if len(common_languages) == 4 else None,
            "shared_language_macro_improvement_percentage_points": (
                aggregate(base_common)["macro_WER_on_covered_languages"]
                - aggregate(cand_common)["macro_WER_on_covered_languages"]
            ) * 100.0,
            "paired_sentence_group_bootstrap_improvement_pp_95_ci": [
                _percentile(deltas, 0.025), _percentile(deltas, 0.975),
            ],
            "per_language_improvement_pp_95_ci": {
                lang: [_percentile(vals, 0.025), _percentile(vals, 0.975)]
                for lang, vals in per_language_draws.items()
            },
            "method": "paired sentence-group bootstrap within language; FLEURS group IDs are not speakers",
        }
    return {"replicates": replicates, "seed": seed, "comparisons": results}


def load_fleurs_samples(sample_count: int, seed: int):
    from datasets import Audio, load_dataset
    samples_by_language = {}
    publisher_rows_seen = {}
    for index, (config, info) in enumerate(LANGUAGES.items()):
        dataset = load_dataset(
            DATASET_ID, config, split=DATASET_SPLIT,
            revision=DATASET_REVISION, streaming=True,
        )
        dataset = dataset.cast_column("audio", Audio(decode=False))
        samples, seen = deterministic_reservoir(dataset, sample_count, seed + index * 1009)
        samples_by_language[info["name"]] = samples
        publisher_rows_seen[info["name"]] = seen
    return samples_by_language, publisher_rows_seen


def _load_omniasr(offline: bool):
    import torch
    from transformers import AutoModelForCTC, AutoProcessor
    processor = AutoProcessor.from_pretrained(
        MODEL_OMNI_ID, revision=MODEL_OMNI_REVISION, local_files_only=offline,
    )
    model = AutoModelForCTC.from_pretrained(
        MODEL_OMNI_ID, revision=MODEL_OMNI_REVISION,
        dtype=torch.float32, low_cpu_mem_usage=True, local_files_only=offline,
    ).to("cpu")
    model.eval()
    return (model, processor)


def _transcribe_omniasr(model_pack, audio):
    import torch
    model, processor = model_pack
    started = time.perf_counter()
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
        tokens = torch.argmax(logits, dim=-1)
        text = processor.batch_decode(tokens, skip_special_tokens=True)[0]
    return str(text), time.perf_counter() - started


def _load_whisper(offline: bool):
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    processor = AutoProcessor.from_pretrained(
        MODEL_WHISPER_ID, revision=MODEL_WHISPER_REVISION,
        local_files_only=offline,
    )
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        MODEL_WHISPER_ID, revision=MODEL_WHISPER_REVISION,
        torch_dtype=torch.float32, low_cpu_mem_usage=True,
        local_files_only=offline,
    ).to("cpu")
    model.eval()
    return model, processor


def _transcribe_whisper(model_pack, audio, language: str):
    import torch
    model, processor = model_pack
    prompt_language = WHISPER_LANGUAGE_PROMPTS[language]
    forced_decoder_ids = processor.get_decoder_prompt_ids(
        language=prompt_language, task="transcribe",
    )
    inputs = processor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    started = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(
            inputs.input_features,
            forced_decoder_ids=forced_decoder_ids,
            max_new_tokens=256,
            num_beams=1,
        )
        text = processor.batch_decode(generated, skip_special_tokens=True)[0]
    return str(text), time.perf_counter() - started


def _load_gemini():
    """Create an explicitly opted-in Gemini API client; this is not an open model."""
    if not os.environ.get("GEMINI_API_KEY"):
        raise RuntimeError("Set GEMINI_API_KEY after enabling the paid external API benchmark.")
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional dependency with: pip install -r experiments/requirements-gemini-api.txt"
        ) from exc
    # Gemini Transcribe 1 is exposed through the v1beta Interactions API.
    return genai.Client(http_options={"api_version": "v1beta"})


def _transcribe_gemini(client, audio, language: str):
    """Upload one selected public FLEURS clip and request verbatim Interactions transcription."""
    if language not in GEMINI_LANGUAGE_CODES:
        raise ValueError(f"Gemini Transcribe 1 does not list support for {language}")
    import soundfile
    import tempfile

    started = time.perf_counter()
    uploaded = None
    try:
        # The Files API accepts a local path; the file is explicitly removed after use.
        with tempfile.NamedTemporaryFile(suffix=".wav") as wav_file:
            soundfile.write(
                wav_file.name, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16",
            )
            uploaded = client.files.upload(file=wav_file.name)
        interaction = client.interactions.create(
            model=MODEL_GEMINI_ID,
            store=False,
            background=False,
            input=[{
                "type": "audio",
                "uri": uploaded.uri,
                "mime_type": getattr(uploaded, "mime_type", None) or "audio/wav",
            }],
            generation_config={
                "transcription_config": {
                    "language_codes": [GEMINI_LANGUAGE_CODES[language]],
                    "mode": {"type": "verbatim"},
                },
            },
        )
        hypothesis = str(getattr(interaction, "output_text", "") or "").strip()
        if not hypothesis:
            recovered = []
            for step in getattr(interaction, "steps", []) or []:
                for block in getattr(step, "content", []) or []:
                    text = getattr(block, "text", None)
                    if text:
                        recovered.append(str(text))
            hypothesis = " ".join(recovered).strip()
        if not hypothesis:
            raise RuntimeError("Gemini Transcribe 1 returned an empty transcript")
        return hypothesis, time.perf_counter() - started
    finally:
        # Minimize provider-side retention of each audio clip where deletion is supported.
        uploaded_name = getattr(uploaded, "name", None) if uploaded is not None else None
        if uploaded_name:
            try:
                client.files.delete(name=uploaded_name)
            except Exception:
                # The uploaded File resource has provider-managed expiry as a fallback.
                pass


def _load_vakya(offline: bool):
    """Load the pinned Hima/Vakya ASR checkpoint; caller must review Gemma terms."""
    import torch
    from transformers import AutoModel
    model = AutoModel.from_pretrained(
        MODEL_VAKYA_ID,
        revision=MODEL_VAKYA_REVISION,
        trust_remote_code=True,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=offline,
    ).to("cpu")
    model.eval()
    return model


def _transcribe_vakya(model, audio, language: str):
    """Use the native-script ASR head; do not invoke the optional decision head."""
    import numpy as np
    if language not in VAKYA_LANGUAGE_CODES:
        raise ValueError(f"Vakya does not declare support for {language}")
    audio_array = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
    started = time.perf_counter()
    hypothesis = model.transcribe(
        audio_array,
        language=VAKYA_LANGUAGE_CODES[language],
        style="native",
        batch_size=1,
        sampling_rate=SAMPLE_RATE,
    )
    return str(hypothesis), time.perf_counter() - started


def _load_indicconformer_int8(offline: bool, threads: int = 1):
    """Load the pinned public INT8 IndicConformer export with fixed CPU-only ONNX threads."""
    if not 1 <= int(threads) <= 64:
        raise ValueError("IndicConformer ONNX threads must be between 1 and 64")
    import torch
    if torch.cuda.is_available():
        raise RuntimeError("IndicConformer CPU pilot must run with CUDA unavailable")
    from huggingface_hub import snapshot_download
    from sovereign_fast.indicconformer_model_onnx import IndicASRConfig, IndicASRModel

    model_dir = Path(snapshot_download(
        repo_id=MODEL_INDICCONFORMER_ID,
        revision=MODEL_INDICCONFORMER_REVISION,
        repo_type="model",
        local_files_only=offline,
        allow_patterns=["assets/**"],
    ))
    assets = model_dir / "assets"
    required_assets = [
        "preprocessor.ts", "vocab.json", "language_masks.json", "encoder.onnx",
        "ctc_decoder.onnx", "rnnt_decoder.onnx", "joint_enc.onnx",
        "joint_pred.onnx", "joint_pre_net.onnx",
        *[f"joint_post_net_{code}.onnx" for code in INDICCONFORMER_REQUIRED_LANGUAGE_CODES],
    ]
    missing = [name for name in required_assets if not (assets / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Pinned IndicConformer checkpoint is incomplete; missing assets: {missing}"
        )
    model = IndicASRModel(IndicASRConfig(
        ts_folder=str(model_dir),
        onnx_intra_op_threads=int(threads),
    ))
    model.eval()
    if str(model.d) != "cpu":
        raise RuntimeError(f"Expected CPU-only IndicConformer model, got {model.d}")
    return model


def _transcribe_indicconformer_int8(model, audio, language: str, decoding: str):
    """Run the pinned CTC or RNNT head and return native-script transcription."""
    import numpy as np
    import torch
    if language not in INDICCONFORMER_LANGUAGE_CODES:
        raise ValueError(f"IndicConformer does not declare support for {language}")
    if decoding not in {"ctc", "rnnt"}:
        raise ValueError(f"Unsupported IndicConformer decoding mode: {decoding}")
    audio_array = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
    if audio_array.ndim != 1:
        raise ValueError("IndicConformer expects mono one-dimensional audio")
    if audio_array.size < 1600:
        audio_array = np.pad(audio_array, (0, 1600 - audio_array.size))
    if not np.isfinite(audio_array).all():
        raise ValueError("IndicConformer audio contains non-finite samples")
    wav = torch.from_numpy(audio_array).float().unsqueeze(0)
    started = time.perf_counter()
    with torch.inference_mode():
        hypothesis = model(wav, INDICCONFORMER_LANGUAGE_CODES[language], decoding=decoding)
    return str(hypothesis), time.perf_counter() - started


def _load_sravaani15_gguf(offline: bool, threads: int):
    """Load the pinned Q8_0 SraVaani GGUF using an explicitly selected CPU backend."""
    from huggingface_hub import hf_hub_download
    import transcribe_cpp

    model_path = Path(hf_hub_download(
        repo_id=MODEL_SRAVAANI15_GGUF_ID,
        filename=MODEL_SRAVAANI15_GGUF_FILE,
        revision=MODEL_SRAVAANI15_GGUF_REVISION,
        repo_type="model",
        local_files_only=offline,
    ))
    cpu_devices = [
        device for device in transcribe_cpp.backends()
        if getattr(device, "device_type", None) == "cpu"
    ]
    if not cpu_devices:
        raise RuntimeError("transcribe.cpp did not expose an available CPU backend")
    model = transcribe_cpp.Model(str(model_path), device=cpu_devices[0])
    try:
        session = model.session(n_threads=threads)
    except Exception:
        model.close()
        raise

    digest = hashlib.sha256()
    with model_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "model": model,
        "session": session,
        "model_path": str(model_path),
        "model_sha256": digest.hexdigest(),
        "backend": str(cpu_devices[0].kind),
        "library_version": str(transcribe_cpp.native_version()),
        "library_commit": str(transcribe_cpp.native_commit()),
    }


def _transcribe_sravaani15_gguf(model_pack, audio):
    """Transcribe mono 16 kHz PCM with SraVaani GGUF automatic language detection."""
    import numpy as np

    audio_array = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
    if audio_array.ndim != 1:
        raise ValueError("SraVaani GGUF expects mono one-dimensional audio")
    if audio_array.size == 0 or not np.isfinite(audio_array).all():
        raise ValueError("SraVaani GGUF audio must be non-empty and finite")
    started = time.perf_counter()
    result = model_pack["session"].run(audio_array)
    return str(result.text).strip(), time.perf_counter() - started


def run_benchmark(samples_by_language, publisher_rows_seen, output_dir, models, *, sample_count, seed,
                  threads=4, offline=False, bootstrap_replicates=2000,
                  allow_gemma_derived_vakya=False, allow_gemini_api=False):
    if not models or len(set(models)) != len(models) or set(models) - set(MODEL_NAMES):
        raise ValueError("models must be a unique non-empty subset of MODEL_NAMES")
    if "gemini_transcribe_1" in models and not allow_gemini_api:
        raise ValueError(
            "Gemini Transcribe 1 is an external hosted API, not an open/downloadable model. "
            "Review API billing and data-handling terms, then pass --allow-gemini-api explicitly."
        )
    if "gemini_transcribe_1" in models and not os.environ.get("GEMINI_API_KEY"):
        raise ValueError("GEMINI_API_KEY is required for Gemini Transcribe 1 benchmarking")
    if "vakya_hima_asr" in models and not allow_gemma_derived_vakya:
        raise ValueError(
            "Vakya/Hima includes a Gemma 3 270M model derivative. Review Google Gemma Terms "
            "and the checkpoint NOTICE first; then pass --allow-gemma-derived-vakya explicitly."
        )
    if not 1 <= threads <= 64:
        raise ValueError("threads must be between 1 and 64")
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    import soundfile
    import torch
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    samples = {}
    for language in LANGUAGES.values():
        display_name = language["name"]
        if display_name not in samples_by_language or len(samples_by_language[display_name]) != sample_count:
            raise ValueError(f"Expected exactly {sample_count} validation samples for {display_name}")
        selected = []
        seen_hashes = set()
        for row in samples_by_language[display_name]:
            digest = source_audio_sha256(row["audio"])
            if digest in seen_hashes:
                raise ValueError(f"Duplicate source audio in {display_name} validation sample")
            seen_hashes.add(digest)
            audio = audio_to_array(row["audio"], soundfile)
            selected.append({
                "language": language["name"],
                "sentence_group_id": str(row["id"]),
                "audio_sha256": digest,
                "reference": str(row["transcription"]),
                "audio": audio,
                "audio_seconds": len(audio) / SAMPLE_RATE,
            })
        samples[language["name"]] = selected

    scored = {model: [] for model in models}
    model_load_seconds = defaultdict(dict)
    model_runtime_details = {}
    prediction_path = output_dir / "prediction_metrics.jsonl"
    handle = prediction_path.open("w", encoding="utf-8")
    try:
        for name in models:
            if name in {"omniasr_ctc_300m_v2", "whisper_large_v3_turbo", "vakya_hima_asr", "gemini_transcribe_1",
                        "indicconformer_int8_ctc", "indicconformer_int8_rnnt", "sravaani15_gguf_q8"}:
                started = time.perf_counter()
                if name == "omniasr_ctc_300m_v2":
                    model_pack = _load_omniasr(offline)
                elif name == "whisper_large_v3_turbo":
                    model_pack = _load_whisper(offline)
                elif name == "vakya_hima_asr":
                    model_pack = _load_vakya(offline)
                elif name in {"indicconformer_int8_ctc", "indicconformer_int8_rnnt"}:
                    model_pack = _load_indicconformer_int8(offline, threads)
                elif name == "sravaani15_gguf_q8":
                    model_pack = _load_sravaani15_gguf(offline, threads)
                else:
                    model_pack = _load_gemini()
                model_load_seconds[name]["all_languages"] = time.perf_counter() - started
                if name == "sravaani15_gguf_q8":
                    model_runtime_details[name] = {
                        "model_path": model_pack["model_path"],
                        "model_file_sha256": model_pack["model_sha256"],
                        "backend": model_pack["backend"],
                        "transcribe_cpp_version": model_pack["library_version"],
                        "transcribe_cpp_commit": model_pack["library_commit"],
                        "threads": threads,
                    }
                for language, items in samples.items():
                    if name == "whisper_large_v3_turbo" and language not in WHISPER_LANGUAGE_PROMPTS:
                        continue
                    for item in items:
                        if name == "omniasr_ctc_300m_v2":
                            hypothesis, elapsed = _transcribe_omniasr(model_pack, item["audio"])
                        elif name == "whisper_large_v3_turbo":
                            hypothesis, elapsed = _transcribe_whisper(
                                model_pack, item["audio"], language,
                            )
                        elif name == "vakya_hima_asr":
                            hypothesis, elapsed = _transcribe_vakya(
                                model_pack, item["audio"], language,
                            )
                        elif name in {"indicconformer_int8_ctc", "indicconformer_int8_rnnt"}:
                            decoding = "ctc" if name.endswith("_ctc") else "rnnt"
                            hypothesis, elapsed = _transcribe_indicconformer_int8(
                                model_pack, item["audio"], language, decoding,
                            )
                        elif name == "sravaani15_gguf_q8":
                            hypothesis, elapsed = _transcribe_sravaani15_gguf(
                                model_pack, item["audio"],
                            )
                        else:
                            hypothesis, elapsed = _transcribe_gemini(
                                model_pack, item["audio"], language,
                            )
                        counts = score_pair(item["reference"], hypothesis)
                        row = {
                            **counts, "language": language,
                            "sentence_group_id": item["sentence_group_id"],
                            "audio_sha256": item["audio_sha256"],
                            "latency_seconds": elapsed,
                            "audio_seconds": item["audio_seconds"],
                        }
                        scored[name].append(row)
                        handle.write(json.dumps({
                            "model": name, "language": language,
                            "sentence_group_id": item["sentence_group_id"],
                            "audio_sha256": item["audio_sha256"],
                            "reference": item["reference"], "hypothesis": hypothesis, **counts,
                            "latency_seconds": elapsed, "audio_seconds": item["audio_seconds"],
                        }) + "\n")
                if name == "sravaani15_gguf_q8":
                    model_pack["session"].close()
                    model_pack["model"].close()
                del model_pack
                continue

            for language, items in samples.items():
                if name == "sravaani_int8" and language not in SRAVAANI_LANGUAGES:
                    continue
                started = time.perf_counter()
                if name == "pravega_beam":
                    model, _path = load_pravega(language, "beam", threads, offline)
                    route = {"backend": "pravega", "decoder": "beam", "language": language}
                else:
                    model, _path = load_sravaani(threads, offline)
                    route = {"backend": "sravaani_int8", "decoder": "greedy", "language": language}
                model_load_seconds[name][language] = time.perf_counter() - started
                try:
                    for item in items:
                        hypothesis, elapsed, _ = transcribe_one(model, route, item["audio"], item["audio_seconds"])
                        counts = score_pair(item["reference"], hypothesis)
                        row = {
                            **counts, "language": language,
                            "sentence_group_id": item["sentence_group_id"],
                            "audio_sha256": item["audio_sha256"],
                            "latency_seconds": elapsed,
                            "audio_seconds": item["audio_seconds"],
                        }
                        scored[name].append(row)
                        handle.write(json.dumps({
                            "model": name, "language": language,
                            "sentence_group_id": item["sentence_group_id"],
                            "audio_sha256": item["audio_sha256"],
                            "reference": item["reference"], "hypothesis": hypothesis, **counts,
                            "latency_seconds": elapsed, "audio_seconds": item["audio_seconds"],
                        }) + "\n")
                finally:
                    del model
    finally:
        handle.close()

    metrics = {name: aggregate(rows) for name, rows in scored.items()}
    bootstrap = paired_sentence_bootstrap(
        scored, "pravega_beam", bootstrap_replicates, seed + 991
    ) if "pravega_beam" in scored else {"note": "include Pravega beam baseline for paired intervals"}

    summary = {
        "status": "completed",
        "protocol": "SOVEREIGN four-language FLEURS validation development comparison",
        "dataset": {
            "id": DATASET_ID, "revision": DATASET_REVISION,
            "split": DATASET_SPLIT, "license": DATASET_LICENSE,
            "sample_count_per_language": sample_count,
            "seed": seed,
            "publisher_rows_seen": publisher_rows_seen,
            "language_configs": list(LANGUAGES),
            "speaker_ids_available": False,
        },
        "model_revisions": {
            "pravega_beam": PRAVEGA_REV,
            "sravaani_int8": SRAVAANI_REV,
            "omniasr_ctc_300m_v2": MODEL_OMNI_REVISION,
            "whisper_large_v3_turbo": MODEL_WHISPER_REVISION,
            "vakya_hima_asr": MODEL_VAKYA_REVISION,
            "gemini_transcribe_1": MODEL_GEMINI_ID + " (provider-managed API alias; no downloadable revision)",
            "indicconformer_int8_ctc": MODEL_INDICCONFORMER_REVISION,
            "indicconformer_int8_rnnt": MODEL_INDICCONFORMER_REVISION,
            "sravaani15_gguf_q8": MODEL_SRAVAANI15_GGUF_REVISION,
        },
        "models": models, "metrics": metrics,
        "model_runtime_details": model_runtime_details,
        "model_source_details": {
            "sravaani15_gguf_q8": {
                "repo_id": MODEL_SRAVAANI15_GGUF_ID,
                "revision": MODEL_SRAVAANI15_GGUF_REVISION,
                "filename": MODEL_SRAVAANI15_GGUF_FILE,
                "quantization": "GGUF Q8_0",
                "source_model": "ARTPARK-IISc/SraVaani-1.5",
                "license_metadata": "MIT metadata on the public conversion and official source; preserve ARTPARK-IISc attribution",
                "language_detection": "automatic; no per-clip language argument",
                "tested_target_languages": sorted(SRAVAANI15_GGUF_TARGET_LANGUAGE_CODES),
                "model_file_sha256": model_runtime_details.get("sravaani15_gguf_q8", {}).get("model_file_sha256"),
            } if "sravaani15_gguf_q8" in models else None,
            "sravaani_int8": {
                "repo_id": "blackorbs/sravaani-1.5-sherpa-onnx",
                "revision": SRAVAANI_REV,
                "base_model": "ARTPARK-IISc/SraVaani-1.5",
                "provenance": (
                    "Public community sherpa-onnx conversion; source card declares unchanged "
                    "SraVaani 1.5 weights converted and INT8-quantized, with published SHA-256 "
                    "checksums verified by the loader."
                ),
                "quantization": "INT8 ONNX encoder, decoder and joiner",
                "license_metadata": "MIT on source conversion and official upstream model card; preserve ARTPARK-IISc attribution",
                "execution_provider": "CPU",
            } if "sravaani_int8" in models else None,
            "indicconformer_int8": {
                "repo_id": MODEL_INDICCONFORMER_ID,
                "revision": MODEL_INDICCONFORMER_REVISION,
                "base_model": "ai4bharat/indic-conformer-600m-multilingual",
                "quantization": "ONNX Runtime dynamic INT8 encoder; decoder heads remain FP32 per publisher report",
                "license_metadata": "MIT on export and upstream model metadata; retain AI4Bharat attribution",
                "execution_provider": "CPUExecutionProvider only",
            } if any(name.startswith("indicconformer_int8_") for name in models) else None,
        },
        "terms_review": {
            "vakya_gemma_derived_model_selected": "vakya_hima_asr" in models,
            "operator_attested_gemma_terms_review": bool(
                "vakya_hima_asr" in models and allow_gemma_derived_vakya
            ),
            "notice": VAKYA_LICENSE_NOTICE if "vakya_hima_asr" in models else None,
        },
        "external_api_disclosure": {
            "gemini_transcribe_1": {
                "selected": "gemini_transcribe_1" in models,
                "model_id": MODEL_GEMINI_ID,
                "paid_external_api": True,
                "requires_user_api_key": True,
                "open_weights": False,
                "mode": "VERBATIM",
                "audio_sent_to_google": "only when explicitly selected and --allow-gemini-api is passed",
            } if "gemini_transcribe_1" in models else None,
        },
        "model_language_coverage": {
            "sravaani15_gguf_q8": {
                "scheduled_language_codes_declared_by_conversion": list(
                    SRAVAANI15_GGUF_SCHEDULED_LANGUAGE_CODES
                ),
                "tested_target_languages": sorted(SRAVAANI15_GGUF_TARGET_LANGUAGE_CODES),
                "tested_target_language_codes": SRAVAANI15_GGUF_TARGET_LANGUAGE_CODES,
                "coverage_complete": True,
                "language_detection": "automatic",
                "limitations_from_conversion_card": [
                    "punctuation and capitalization are not emitted",
                    "Urdu and Kashmiri may be rendered in Devanagari in this port",
                    "longer audio may use local attention and differ from the original implementation",
                ],
            } if "sravaani15_gguf_q8" in models else None,
            "sravaani_int8": {
                "supported_languages": sorted(SRAVAANI_LANGUAGES),
                "tested_target_languages": sorted(
                    SRAVAANI_LANGUAGES & {"assamese", "bengali", "hindi", "odia"}
                ),
                "untested_target_languages": sorted(
                    {"assamese", "bengali", "hindi", "odia"} - SRAVAANI_LANGUAGES
                ),
                "decoder": "NeMo TDT transducer; greedy search",
                "quantization": "INT8 ONNX",
            } if "sravaani_int8" in models else None,
            "gemini_transcribe_1": {
                "supported_languages": sorted(GEMINI_LANGUAGE_CODES),
                "language_codes": GEMINI_LANGUAGE_CODES,
                "publisher_readiness": GEMINI_LANGUAGE_READINESS,
            } if "gemini_transcribe_1" in models else None,
            "whisper_large_v3_turbo": {
                "supported_languages": sorted(WHISPER_LANGUAGE_PROMPTS),
                "unsupported_languages": list(WHISPER_UNSUPPORTED_LANGUAGES),
            } if "whisper_large_v3_turbo" in models else None,
            "vakya_hima_asr": {
                "supported_languages": sorted(VAKYA_LANGUAGE_CODES),
                "output_style": "native",
                "decision_head_used": False,
            } if "vakya_hima_asr" in models else None,
            "indicconformer_int8_ctc": {
                "supported_languages": sorted(INDICCONFORMER_LANGUAGE_CODES),
                "language_codes": INDICCONFORMER_LANGUAGE_CODES,
                "decoder": "CTC", "output_style": "native",
            } if "indicconformer_int8_ctc" in models else None,
            "indicconformer_int8_rnnt": {
                "supported_languages": sorted(INDICCONFORMER_LANGUAGE_CODES),
                "language_codes": INDICCONFORMER_LANGUAGE_CODES,
                "decoder": "RNNT", "output_style": "native",
            } if "indicconformer_int8_rnnt" in models else None,
        },
        "model_load_seconds": dict(model_load_seconds),
        "paired_sentence_group_bootstrap": bootstrap,
        "test_accessed": False,
        "speaker_disjoint": False,
        "uncertainty_unit": "FLEURS sentence-group IDs; these are not speakers",
        "limitations": [
            "FLEURS validation is read speech, not spontaneous/conversational speech.",
            "The current converted FLEURS rows do not expose reliable speaker IDs; intervals are sentence-group, not speaker-cluster.",
            "This is a development comparison and cannot substitute for the speaker-safe Common Voice/Natural Indic benchmark.",
            "OIWER is not computed because this run uses one reference per clip.",
            "Smoke sample size is deterministic and must be held fixed before comparing model variants.",
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--models", nargs="+", choices=MODEL_NAMES, default=list(DEFAULT_MODEL_NAMES),
        help="Vakya/Hima is excluded by default because its Gemma-derived decoder requires a separate terms review.",
    )
    parser.add_argument(
        "--allow-gemma-derived-vakya", action="store_true",
        help="Operator attests that the current Gemma Terms and model NOTICE have been reviewed; required to load Vakya/Hima.",
    )
    parser.add_argument(
        "--allow-gemini-api", action="store_true",
        help="Explicitly authorizes external Google API requests for public FLEURS clips; may incur charges and requires GEMINI_API_KEY.",
    )
    parser.add_argument("--sample-count-per-language", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    samples, publisher_rows_seen = load_fleurs_samples(args.sample_count_per_language, args.seed)
    result = run_benchmark(
        samples, publisher_rows_seen, args.out_dir, args.models,
        sample_count=args.sample_count_per_language, seed=args.seed,
        threads=args.threads, offline=args.offline,
        bootstrap_replicates=args.bootstrap_replicates,
        allow_gemma_derived_vakya=args.allow_gemma_derived_vakya,
        allow_gemini_api=args.allow_gemini_api,
    )
    result["dataset"]["publisher_rows_seen"] = publisher_rows_seen
    (args.out_dir / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "models": result["models"],
        "micro_WER": {name: value["micro_WER"] for name, value in result["metrics"].items()},
        "macro_WER": {name: value["macro_WER"] for name, value in result["metrics"].items()},
        "test_accessed": result["test_accessed"],
        "speaker_disjoint": result["speaker_disjoint"],
        "output": str(args.out_dir / "summary.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
