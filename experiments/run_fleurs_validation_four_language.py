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
import tempfile
import time
import unicodedata
import numpy as np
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
MODEL_GEMINI_ID = "gemini-transcribe-1"
MODEL_GEMINI_35_ID = "gemini-3.5-transcribe"
MODEL_SAARAS_ID = "saaras:v4"
MODEL_SRAVAANI15_ID = "ARTPARK-IISc/SraVaani-1.5"
MODEL_SRAVAANI15_REVISION = "5b421b22c0476987a216619b3705981d294826ad"
SRAVAANI15_LANGUAGE_CODES = {
    "assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or",
}
MODEL_INDICCONFORMER_ID = "yashwork-byte/indic-conformer-600m-int8-onnx"
MODEL_INDICCONFORMER_REVISION = "9c590ef62f537c30de47df62e525539938549f13"
MODEL_INDICCONFORMER_120M_ID = "sulabhkatiyar/indicconformer-120m-onnx"
MODEL_INDICCONFORMER_120M_REVISION = "16f1697d0631c9bb88e371fca24577efe0aa8617"
INDICCONFORMER_120M_LANGUAGE_CODES = {
    "assamese": "as", "bengali": "bn", "gujarati": "gu", "hindi": "hi",
    "kannada": "kn", "malayalam": "ml", "marathi": "mr", "odia": "or",
    "punjabi": "pa", "tamil": "ta", "telugu": "te", "urdu": "ur",
}
INDICCONFORMER_LANGUAGE_CODES = {
    "assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or",
}
INDICCONFORMER_REQUIRED_LANGUAGE_CODES = tuple(INDICCONFORMER_LANGUAGE_CODES.values())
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
SAARAS_LANGUAGE_CODES = {
    "assamese": "as-IN",
    "bengali": "bn-IN",
    "hindi": "hi-IN",
    "odia": "od-IN",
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
    "gemini_35_transcribe", "indicconformer_int8_ctc", "indicconformer_int8_rnnt",
    "indicconformer_120m_ctc", "saaras_v4", "sravaani_15_official",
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


def _load_fleurs_stream_with_retry(load_dataset, config: str, attempts: int = 5):
    """Retry transient Hub 429s using Retry-After before failing the benchmark."""
    import re
    from huggingface_hub.errors import HfHubHTTPError

    last_error = None
    for attempt in range(attempts):
        try:
            return load_dataset(
                DATASET_ID, config, split=DATASET_SPLIT,
                revision=DATASET_REVISION, streaming=True,
            )
        except HfHubHTTPError as exc:
            response = getattr(exc, "response", None)
            status = getattr(response, "status_code", None)
            if status != 429 or attempt + 1 >= attempts:
                raise
            headers = getattr(response, "headers", {}) or {}
            retry_after = headers.get("Retry-After")
            if retry_after is None:
                match = re.search(r"Retry after (\\d+) seconds", str(exc), re.IGNORECASE)
                retry_after = match.group(1) if match else None
            delay = max(5, min(120, int(float(retry_after)) + 2)) if retry_after else min(20 * (2 ** attempt), 120)
            print(
                f"FLEURS Hub API rate limit for config={config}; "
                f"retry {attempt + 1}/{attempts - 1} in {delay}s",
                flush=True,
            )
            time.sleep(delay)
            last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError("FLEURS streaming dataset could not be loaded")


def load_fleurs_samples(sample_count: int, seed: int):
    from datasets import Audio, load_dataset
    samples_by_language = {}
    publisher_rows_seen = {}
    for index, (config, info) in enumerate(LANGUAGES.items()):
        dataset = _load_fleurs_stream_with_retry(load_dataset, config)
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


def _load_sravaani15_official(offline: bool):
    """Load the official MIT SraVaani 1.5 checkpoint, pinned to an immutable revision."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "Set HF_TOKEN to an account that has accepted access to the gated official "
            "SraVaani 1.5 model repository."
        )
    try:
        from transformers import AutoModel
    except ImportError as exc:
        raise RuntimeError(
            "Install the benchmark dependencies including transformers to load official SraVaani 1.5."
        ) from exc
    model = AutoModel.from_pretrained(
        MODEL_SRAVAANI15_ID,
        revision=MODEL_SRAVAANI15_REVISION,
        trust_remote_code=True,
        token=token,
        local_files_only=offline,
    )
    return model.to("cpu").eval()


def _transcribe_sravaani15_official(model, audio, language: str):
    """Run official SraVaani 1.5 with target-script restriction on one FLEURS clip."""
    if language not in SRAVAANI15_LANGUAGE_CODES:
        raise ValueError(f"Official SraVaani 1.5 does not list support for {language}")
    audio_array = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
    if audio_array.ndim != 1 or audio_array.size == 0:
        raise ValueError("Official SraVaani expects non-empty mono one-dimensional audio")
    if not np.isfinite(audio_array).all():
        raise ValueError("SraVaani audio contains non-finite samples")
    import soundfile
    with tempfile.TemporaryDirectory(prefix="sovereign-sravaani15-") as temp_dir:
        audio_path = Path(temp_dir) / "clip.wav"
        soundfile.write(
            str(audio_path), audio_array, SAMPLE_RATE, format="WAV", subtype="PCM_16",
        )
        started = time.perf_counter()
        hypotheses = model.transcribe(
            [str(audio_path)],
            languages=[SRAVAANI15_LANGUAGE_CODES[language]],
            return_hypotheses=True,
        )
        elapsed = time.perf_counter() - started
    if not hypotheses:
        raise RuntimeError("Official SraVaani 1.5 returned no hypotheses")
    first = hypotheses[0]
    hypothesis = getattr(first, "text", first)
    hypothesis = str(hypothesis or "").strip()
    if not hypothesis:
        raise RuntimeError("Official SraVaani 1.5 returned an empty transcript")
    return hypothesis, elapsed


def _load_saaras():
    """Create the explicitly opted-in Saaras v4 hosted API client."""
    api_key = os.environ.get("SARVAM_API_KEY")
    if not api_key:
        raise RuntimeError("Set SARVAM_API_KEY to use the Saaras V4 hosted API.")
    try:
        from sarvamai import SarvamAI
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional dependency with: pip install -r experiments/requirements-saaras-api.txt"
        ) from exc
    return SarvamAI(api_subscription_key=api_key)


def _transcribe_saaras(client, audio, language: str):
    """Run native-script Saaras v4 transcription on one <=30-second FLEURS clip."""
    if language not in SAARAS_LANGUAGE_CODES:
        raise ValueError(f"Saaras v4 does not list support for {language}")
    audio_array = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
    if audio_array.ndim != 1 or audio_array.size == 0:
        raise ValueError("Saaras expects non-empty mono one-dimensional audio")
    if not np.isfinite(audio_array).all():
        raise ValueError("Saaras audio contains non-finite samples")
    duration = audio_array.size / SAMPLE_RATE
    if duration > 30.0:
        raise ValueError(
            f"Saaras v4 REST accepts at most 30 seconds per clip; received {duration:.3f}s"
        )
    import soundfile
    with tempfile.NamedTemporaryFile(suffix=".wav") as wav_file:
        soundfile.write(
            wav_file, audio_array, SAMPLE_RATE, format="WAV", subtype="PCM_16",
        )
        wav_file.flush()
        wav_file.seek(0)
        started = time.perf_counter()
        response = client.speech_to_text.transcribe(
            file=wav_file,
            model=MODEL_SAARAS_ID,
            mode="transcribe",
            language_code=SAARAS_LANGUAGE_CODES[language],
        )
        elapsed = time.perf_counter() - started
    hypothesis = (
        response.get("transcript", "") if isinstance(response, dict)
        else getattr(response, "transcript", "")
    )
    hypothesis = str(hypothesis or "").strip()
    if not hypothesis:
        raise RuntimeError(f"{MODEL_SAARAS_ID} returned an empty transcript")
    return hypothesis, elapsed


def _load_gemini(*, location_default='us', allowed_locations=('us', 'eu')):
    """Create an explicitly opted-in Google Cloud GenAI client; this is not an open model.

    For testing, a Google Cloud API key is the simplest path. For production-style
    local execution, Application Default Credentials (ADC) with a project works.
    """
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    if not api_key and not project:
        raise RuntimeError(
            "Set GOOGLE_API_KEY (or GEMINI_API_KEY), or set GOOGLE_CLOUD_PROJECT "
            "and configure Google Cloud Application Default Credentials."
        )
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "Install the optional dependency with: pip install -r experiments/requirements-gemini-api.txt"
        ) from exc

    # Google documents enterprise=True with either a project-bound API key or ADC.
    # Express-mode API keys can use generateContent without a project.
    client_args = {"enterprise": True}
    if api_key:
        client_args["api_key"] = api_key
    if project:
        client_args["project"] = project
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", location_default).strip().lower()
        if location not in set(allowed_locations):
            choices = ", ".join(repr(x) for x in allowed_locations)
            raise ValueError(
                f"Selected Gemini model is available only in Google Cloud regions {choices}; "
                "set GOOGLE_CLOUD_LOCATION accordingly."
            )
        client_args["location"] = location
    return genai.Client(**client_args)


def _gemini_transcription_config(types, language: str):
    if language not in GEMINI_LANGUAGE_CODES:
        raise ValueError(f"Gemini Transcribe does not list support for {language}")
    return types.GenerateContentConfig(
        audio_transcription_config=types.AudioTranscriptionConfig(
            mode="VERBATIM",
            language_codes=[GEMINI_LANGUAGE_CODES[language]],
        ),
    )


def _extract_gemini_transcript(response) -> str:
    text = str(getattr(response, "text", "") or "").strip()
    if text:
        return text
    recovered = []
    for part in getattr(response, "parts", []) or []:
        part_text = getattr(part, "text", None)
        if part_text:
            recovered.append(str(part_text))
            continue
        audio_transcription = getattr(part, "audio_transcription", None)
        part_text = getattr(audio_transcription, "text", None) if audio_transcription else None
        if part_text:
            recovered.append(str(part_text))
    return " ".join(recovered).strip()


def _transcribe_gemini(client_pack, audio, language: str, model_id: str = MODEL_GEMINI_ID):
    """Run synchronous VERBATIM transcription on one selected public FLEURS clip."""
    import soundfile
    client, types = client_pack
    wav_buffer = io.BytesIO()
    soundfile.write(wav_buffer, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    config = _gemini_transcription_config(types, language)
    started = time.perf_counter()
    response = client.models.generate_content(
        model=model_id,
        contents=[types.Part.from_bytes(data=wav_buffer.getvalue(), mime_type="audio/wav")],
        config=config,
    )
    hypothesis = _extract_gemini_transcript(response)
    if not hypothesis:
        raise RuntimeError(f"{model_id} returned an empty transcript")
    return hypothesis, time.perf_counter() - started


def _transcribe_gemini_35(client_pack, audio, language: str):
    """Run the previous-generation Gemini 3.5 Transcribe batch model with a language hint."""
    return _transcribe_gemini(
        client_pack, audio, language, model_id=MODEL_GEMINI_35_ID,
    )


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




def _load_indicconformer_120m_ctc(threads: int, offline: bool):
    """Construct the lazy per-language 120M runtime; weights load only on language use."""
    from sovereign_fast.indicconformer_120m_onnx import IndicConformer120MCPU
    return IndicConformer120MCPU(threads=threads, offline=offline)


def _transcribe_indicconformer_120m_ctc(model, audio, language: str):
    """Use one NeMo-compatible per-language CTC ONNX model on CPU."""
    started = time.perf_counter()
    hypothesis = model.transcribe(audio, language)
    return str(hypothesis), time.perf_counter() - started


def _load_indicconformer_int8(offline: bool):
    """Load a pinned public export with explicit CPU-only Torch and ONNX providers."""
    # Fail fast before importing Hub or model assets on hosts without ONNX CPU.
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("IndicConformer mode requires onnxruntime CPU dependencies") from exc
    if "CPUExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime CPUExecutionProvider is unavailable")

    import torch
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
    model = IndicASRModel(IndicASRConfig(ts_folder=str(model_dir), device="cpu"))
    model.eval()
    if str(model.d) != "cpu":
        raise RuntimeError(f"Expected CPU-only IndicConformer model, got {model.d}")
    available = set(getattr(model, "available_languages", []))
    missing_codes = set(INDICCONFORMER_REQUIRED_LANGUAGE_CODES) - available
    if missing_codes:
        raise FileNotFoundError(
            f"Pinned IndicConformer checkpoint lacks target heads: {sorted(missing_codes)}"
        )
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
        hypothesis = model(
            wav, INDICCONFORMER_LANGUAGE_CODES[language], decoding=decoding,
        )
    return str(hypothesis), time.perf_counter() - started


def run_benchmark(samples_by_language, publisher_rows_seen, output_dir, models, *, sample_count, seed,
                  threads=4, offline=False, bootstrap_replicates=2000,
                  allow_gemma_derived_vakya=False, allow_gemini_api=False,
                  allow_saaras_api=False, allow_sravaani15_official=False):
    if not models or len(set(models)) != len(models) or set(models) - set(MODEL_NAMES):
        raise ValueError("models must be a unique non-empty subset of MODEL_NAMES")
    if ({"gemini_transcribe_1", "gemini_35_transcribe"} & set(models)) and not allow_gemini_api:
        raise ValueError(
            "Gemini transcription is an external hosted API, not an open/downloadable model. "
            "Review API billing and data-handling terms, then pass --allow-gemini-api explicitly."
        )
    if "sravaani_15_official" in models and not allow_sravaani15_official:
        raise ValueError(
            "The official SraVaani 1.5 checkpoint is gated. Review/accept its access conditions "
            "then pass --allow-sravaani-15-official-download explicitly."
        )
    if "sravaani_15_official" in models and not os.environ.get("HF_TOKEN"):
        raise ValueError("Set HF_TOKEN for an account authorized to access official SraVaani 1.5.")

    if "saaras_v4" in models and not allow_saaras_api:
        raise ValueError(
            "Saaras V4 is an external hosted API. Review audio-transfer and billing terms, "
            "then pass --allow-saaras-api explicitly."
        )
    if "saaras_v4" in models and not os.environ.get("SARVAM_API_KEY"):
        raise ValueError("Set SARVAM_API_KEY before selecting saaras_v4.")

    has_google_api_key = bool(
        os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    )
    has_google_project = bool(os.environ.get("GOOGLE_CLOUD_PROJECT"))
    if ({"gemini_transcribe_1", "gemini_35_transcribe"} & set(models)) and not (
        has_google_api_key or has_google_project
    ):
        raise ValueError(
            "Set GOOGLE_API_KEY (or GEMINI_API_KEY), or set GOOGLE_CLOUD_PROJECT "
            "and configure Google Cloud Application Default Credentials."
        )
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

    # Fail before creating the result file or sending any hosted request if one
    # selected clip exceeds the REST endpoint's maximum duration.
    if "saaras_v4" in models:
        oversized = [
            (language, round(item["audio_seconds"], 3))
            for language, items in samples.items()
            for item in items
            if item["audio_seconds"] > 30.0
        ]
        if oversized:
            raise ValueError(
                "Saaras V4 REST accepts at most 30 seconds per clip; "
                f"preflight found {len(oversized)} over-limit clips: {oversized[:8]}"
            )

    scored = {model: [] for model in models}
    model_load_seconds = defaultdict(dict)
    model_language_file_bytes = {}
    prediction_path = output_dir / "prediction_metrics.jsonl"
    handle = prediction_path.open("w", encoding="utf-8")
    try:
        for name in models:
            if name in {"omniasr_ctc_300m_v2", "whisper_large_v3_turbo", "vakya_hima_asr", "gemini_transcribe_1", "gemini_35_transcribe", "indicconformer_int8_ctc", "indicconformer_int8_rnnt", "indicconformer_120m_ctc", "saaras_v4", "sravaani_15_official"}:
                started = time.perf_counter()
                if name == "omniasr_ctc_300m_v2":
                    model_pack = _load_omniasr(offline)
                elif name == "whisper_large_v3_turbo":
                    model_pack = _load_whisper(offline)
                elif name == "vakya_hima_asr":
                    model_pack = _load_vakya(offline)
                elif name in {"indicconformer_int8_ctc", "indicconformer_int8_rnnt"}:
                    model_pack = _load_indicconformer_int8(offline)
                elif name == "indicconformer_120m_ctc":
                    model_pack = _load_indicconformer_120m_ctc(threads, offline)
                elif name == "gemini_transcribe_1":
                    model_pack = _load_gemini(
                        location_default="us", allowed_locations=("us", "eu"),
                    )
                elif name == "gemini_35_transcribe":
                    model_pack = _load_gemini(
                        location_default="global", allowed_locations=("global", "us", "eu"),
                    )
                elif name == "saaras_v4":
                    model_pack = _load_saaras()
                elif name == "sravaani_15_official":
                    model_pack = _load_sravaani15_official(offline)
                model_load_seconds[name]["all_languages"] = time.perf_counter() - started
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
                        elif name == "indicconformer_120m_ctc":
                            if model_pack.loaded_language != language:
                                model_pack.load_language(language)
                                model_load_seconds[name][language] = model_pack.model_load_seconds.get(language, 0.0)
                            hypothesis, elapsed = _transcribe_indicconformer_120m_ctc(
                                model_pack, item["audio"], language,
                            )
                        elif name == "saaras_v4":
                            hypothesis, elapsed = _transcribe_saaras(
                                model_pack, item["audio"], language,
                            )
                        elif name == "sravaani_15_official":
                            hypothesis, elapsed = _transcribe_sravaani15_official(
                                model_pack, item["audio"], language,
                            )
                        else:
                            hypothesis, elapsed = _transcribe_gemini(
                                model_pack, item["audio"], language,
                                model_id=(MODEL_GEMINI_35_ID if name == "gemini_35_transcribe" else MODEL_GEMINI_ID),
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
                if name == "indicconformer_120m_ctc":
                    model_language_file_bytes[name] = dict(model_pack.model_file_bytes)
                    model_pack.close()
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
            "gemini_35_transcribe": MODEL_GEMINI_35_ID + " (provider-managed API alias; no downloadable revision)",
            "saaras_v4": MODEL_SAARAS_ID + " (provider-managed API alias; no downloadable revision)",
            "sravaani_15_official": f"{MODEL_SRAVAANI15_ID}@{MODEL_SRAVAANI15_REVISION}",
            "indicconformer_int8_ctc": MODEL_INDICCONFORMER_REVISION,
            "indicconformer_int8_rnnt": MODEL_INDICCONFORMER_REVISION,
            "indicconformer_120m_ctc": MODEL_INDICCONFORMER_120M_REVISION,
        },
        "models": models, "metrics": metrics,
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
                "may_incur_charges": True,
                "requires_api_key_or_google_cloud_project_adc": True,
                "open_weights": False,
                "mode": "VERBATIM",
                "api": "Google GenAI GenerateContent API (enterprise client)",
                "audio_sent_to_google": "only when explicitly selected and --allow-gemini-api is passed",
            } if "gemini_transcribe_1" in models else None,
            "sravaani_15_official": {
                "selected": "sravaani_15_official" in models,
                "model_id": MODEL_SRAVAANI15_ID,
                "revision": MODEL_SRAVAANI15_REVISION,
                "license": "MIT",
                "gated_download": True,
                "requires_hf_token": True,
                "open_weights": True,
                "audio_sent_to_external_api": False,
                "model_size_mb_approx": 940,
                "device": "CPU",
            } if "sravaani_15_official" in models else None,
            "saaras_v4": {
                "selected": "saaras_v4" in models,
                "model_id": MODEL_SAARAS_ID,
                "external_hosted_api": True,
                "may_incur_charges": True,
                "requires_api_key": True,
                "open_weights": False,
                "mode": "transcribe",
                "audio_sent_to_sarvam": "only when explicitly selected and --allow-saaras-api is passed",
                "price_reference": "https://docs.sarvam.ai/api/getting-started/pricing",
            } if "saaras_v4" in models else None,
            "gemini_35_transcribe": {
                "selected": "gemini_35_transcribe" in models,
                "model_id": MODEL_GEMINI_35_ID,
                "external_hosted_api": True,
                "may_incur_charges": True,
                "requires_api_key_or_google_cloud_project_adc": True,
                "open_weights": False,
                "mode": "VERBATIM",
                "api": "Google GenAI GenerateContent API (Vertex AI enterprise client)",
                "audio_sent_to_google": "only when explicitly selected and --allow-gemini-api is passed",
            } if "gemini_35_transcribe" in models else None,
        },
        "model_language_coverage": {
            "sravaani_15_official": {
                "supported_languages": sorted(SRAVAANI15_LANGUAGE_CODES),
                "language_codes": SRAVAANI15_LANGUAGE_CODES,
                "decoder": "official FastConformer hybrid TDT path",
                "script_restriction": "one known language per clip",
            } if "sravaani_15_official" in models else None,
            "saaras_v4": {
                "supported_languages": sorted(SAARAS_LANGUAGE_CODES),
                "language_codes": SAARAS_LANGUAGE_CODES,
                "mode": "transcribe",
                "rest_clip_limit_seconds": 30,
            } if "saaras_v4" in models else None,
            "gemini_35_transcribe": {
                "supported_languages": sorted(GEMINI_LANGUAGE_CODES),
                "language_codes": GEMINI_LANGUAGE_CODES,
                "publisher_readiness": GEMINI_LANGUAGE_READINESS,
            } if "gemini_35_transcribe" in models else None,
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
                "decoder": "CTC", "device": "CPUExecutionProvider",
                "quantization": "dynamic INT8 encoder; FP32 decoder heads",
            } if "indicconformer_int8_ctc" in models else None,
            "indicconformer_int8_rnnt": {
                "supported_languages": sorted(INDICCONFORMER_LANGUAGE_CODES),
                "language_codes": INDICCONFORMER_LANGUAGE_CODES,
                "decoder": "RNNT", "device": "CPUExecutionProvider",
                "quantization": "dynamic INT8 encoder; FP32 decoder heads",
            } if "indicconformer_int8_rnnt" in models else None,
            "indicconformer_120m_ctc": {
                "supported_languages": sorted(INDICCONFORMER_120M_LANGUAGE_CODES),
                "language_codes": INDICCONFORMER_120M_LANGUAGE_CODES,
                "decoder": "CTC", "device": "CPUExecutionProvider",
                "parameters_per_language": 120_000_000,
                "per_language_onnx_size_mb_approx": 470,
                "quantization": "float32 ONNX export; not quantized",
                "lazy_single_language_session": True,
            } if "indicconformer_120m_ctc" in models else None,
        },
        "model_load_seconds": dict(model_load_seconds),
        "model_language_file_bytes": model_language_file_bytes,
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
        help="Explicitly authorizes external Google GenAI requests for public FLEURS clips; may incur charges and requires GOOGLE_API_KEY or GOOGLE_CLOUD_PROJECT plus ADC.",
    )
    parser.add_argument(
        "--allow-sravaani-15-official-download", dest="allow_sravaani15_official_download", action="store_true",
        help="Explicitly authorize downloading the gated official MIT SraVaani 1.5 checkpoint; requires HF_TOKEN and access approval on Hugging Face.",
    )
    parser.add_argument(
        "--allow-saaras-api", action="store_true",
        help="Explicitly authorizes external Saaras V4 requests for public FLEURS clips; sends audio to Sarvam, may incur charges, and requires SARVAM_API_KEY.",
    )
    parser.add_argument("--sample-count-per-language", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()
    # Credential/terms gates run before FLEURS rows or audio are loaded.
    selected = set(args.models)
    if "sravaani_15_official" in selected:
        if not args.allow_sravaani15_official_download:
            parser.error(
                "The official SraVaani 1.5 repository is gated; pass "
                "--allow-sravaani-15-official-download after accepting its Hugging Face conditions."
            )
        if not os.environ.get("HF_TOKEN"):
            parser.error("Set HF_TOKEN for an account authorized to access the official SraVaani 1.5 checkpoint.")
    if "saaras_v4" in selected:
        if not args.allow_saaras_api or not os.environ.get("SARVAM_API_KEY"):
            parser.error("Saaras V4 requires --allow-saaras-api and SARVAM_API_KEY.")
    if {"gemini_transcribe_1", "gemini_35_transcribe"} & selected:
        if not args.allow_gemini_api or not (
            os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_CLOUD_PROJECT")
        ):
            parser.error("Gemini requires --allow-gemini-api and a valid API key or Google Cloud project/ADC.")
    samples, publisher_rows_seen = load_fleurs_samples(args.sample_count_per_language, args.seed)
    result = run_benchmark(
        samples, publisher_rows_seen, args.out_dir, args.models,
        sample_count=args.sample_count_per_language, seed=args.seed,
        threads=args.threads, offline=args.offline,
        bootstrap_replicates=args.bootstrap_replicates,
        allow_gemma_derived_vakya=args.allow_gemma_derived_vakya,
        allow_gemini_api=args.allow_gemini_api,
        allow_saaras_api=args.allow_saaras_api,
        allow_sravaani15_official=args.allow_sravaani15_official_download,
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
