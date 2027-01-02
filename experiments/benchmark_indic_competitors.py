#!/usr/bin/env python3
"""Controlled SOVEREIGN vs Indic ASR benchmark on a shared FLEURS DEV slice.

Providers:
- SOVEREIGN upstream INT4 native Linux CPU C API (local reference)
- ARTPARK-IISc/SraVaani-1.5 (gated Hugging Face weights, local CPU)
- IndicConformer-120M per-language CTC ONNX (pinned community export, local CPU)
- Sarvam Saaras v4 (paid API, explicit opt-in)
- Google Gemini Transcribe 1 (Developer API Free or paid tier, and paid Cloud WIF route)
  The API-key paid route is separate from the no-billing Free route and enforces
  a per-run USD estimate cap before uploading any public FLEURS audio.

Only aggregate metrics and audio hashes are written. No transcripts or per-clip
hypotheses are persisted. Publisher TEST is never loaded.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time
import unicodedata

import numpy as np
import soundfile as sf


LANGUAGES = ("as", "bn", "hi", "or")
LANGUAGE_NAMES = {"as": "assamese", "bn": "bengali", "hi": "hindi", "or": "odia"}
SARVAM_CODES = {"as": "as-IN", "bn": "bn-IN", "hi": "hi-IN", "or": "od-IN"}
GEMINI_CODES = {"as": "as-IN", "bn": "bn-IN", "hi": "hi-IN", "or": "or-IN"}

# Pinned TinyASR V10 multilingual packs. Hindi is a distinct hi-mr-ur pack.
TINYASR_PACK_LANGUAGES = {
    "gu-bn-pa-si-or-as": frozenset({"as", "bn", "or", "gu", "pa", "si"}),
    "hi-mr-ur": frozenset({"hi", "mr", "ur"}),
}


def tinyasr_pack_for_language(language: str) -> str:
    matches = [
        name for name, languages in TINYASR_PACK_LANGUAGES.items()
        if language.lower() in languages
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one TinyASR pack for {language!r}; found {matches}")
    return matches[0]

NORMALIZATION = (
    "Unicode NFC + casefold; retain Unicode letters/numbers/marks; replace "
    "punctuation and symbols with spaces; collapse whitespace. CER is edit "
    "distance over the resulting normalized string, including spaces. "
    "No language-specific transliteration or number rewriting."
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize(text: str) -> str:
    value = unicodedata.normalize("NFC", str(text or "")).casefold()
    chars = []
    for char in value:
        category = unicodedata.category(char)
        chars.append(char if category[0] in {"L", "N", "M"} or char.isspace() else " ")
    return " ".join("".join(chars).split())


def edit_distance(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (x != y),
            ))
        previous = current
    return previous[-1]


def sha256_manifest(samples: dict) -> str:
    """Hash exactly the supplied sample languages, including extended protocols."""
    payload = []
    for language in sorted(samples):
        for row in samples[language]:
            payload.append({
                "language": language,
                "audio_sha256": row["audio_sha256"],
                "duration": round(row["duration"], 6),
            })
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


# Google AI Studio published effective blended rate is approximately $0.0032/min.
GEMINI_TRANSCRIBE_1_USD_PER_MINUTE = 0.0032
SAARAS_V4_INR_PER_MINUTE_EX_GST = 0.49


def total_audio_minutes(samples: dict) -> float:
    return sum(
        float(row["duration"])
        for language in samples
        for row in samples[language]
    ) / 60.0


def estimate_provider_costs(samples: dict) -> dict[str, float]:
    minutes = total_audio_minutes(samples)
    return {
        "audio_minutes": minutes,
        "gemini_transcribe_1_usd": minutes * GEMINI_TRANSCRIBE_1_USD_PER_MINUTE,
        "saaras_v4_inr_ex_gst": minutes * SAARAS_V4_INR_PER_MINUTE_EX_GST,
    }


def enforce_cost_cap(provider: str, estimate: float, cap: float, currency: str) -> None:
    if not np.isfinite(estimate) or not np.isfinite(cap) or cap <= 0:
        raise ValueError(f"{provider}: a positive finite per-run cost cap is required")
    guarded_estimate = estimate * 1.15
    if guarded_estimate > cap:
        raise ValueError(
            f"{provider}: guarded estimate {guarded_estimate:.4f} {currency} exceeds "
            f"the configured per-run cap {cap:.4f} {currency}; no provider calls were made"
        )


def load_samples(validation_dir: Path, summary_path: Path) -> dict:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("publisher_test_split_accessed") is not False:
        raise RuntimeError("FLEURS materializer did not confirm publisher TEST exclusion")
    expected_total = 30 * len(LANGUAGES)
    if summary.get("total_examples") != expected_total:
        raise RuntimeError(
            f"Expected exactly {expected_total} validation clips; got {summary.get('total_examples')}"
        )

    samples = {}
    for language in LANGUAGES:
        manifest = validation_dir / "manifests" / "validation" / f"{language}.jsonl"
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        rows = []
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            audio = Path(row["audio_filepath"]).resolve()
            if not audio.is_file():
                raise FileNotFoundError(audio)
            info = sf.info(audio)
            if info.samplerate != 16000 or info.channels != 1:
                raise ValueError(f"Expected mono 16 kHz WAV: {audio}")
            duration = float(row["duration"])
            if duration <= 0:
                raise ValueError(f"Invalid FLEURS duration: {audio}")
            digest = str(row.get("audio_sha256") or "").lower()
            if len(digest) != 64:
                digest = sha256(audio)
            rows.append({
                "audio_path": audio,
                "text": str(row["text"]),
                "duration": duration,
                "audio_sha256": digest,
            })
        if len(rows) != 30:
            raise RuntimeError(f"Expected 30 validation clips for {language}; got {len(rows)}")
        samples[language] = rows
    return samples


def read_audio(path: Path) -> np.ndarray:
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if rate != 16000:
        raise ValueError(f"Expected 16 kHz audio, got {rate}: {path}")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    return np.ascontiguousarray(audio, dtype=np.float32)


def score_rows(rows: list[dict]) -> tuple[dict, list[dict]]:
    """Score per utterance in memory; persist only aggregate values."""
    by_language = {}
    scored = []
    all_word_errors = all_words = all_char_errors = all_chars = 0
    total_latency = total_audio = 0.0
    for row in rows:
        ref = normalize(row["reference"])
        hyp = normalize(row["hypothesis"])
        ref_words, hyp_words = ref.split(), hyp.split()
        word_errors = edit_distance(ref_words, hyp_words)
        char_errors = edit_distance(ref, hyp)
        item = {
            "language": row["language"],
            "audio_sha256": row["audio_sha256"],
            "word_errors": word_errors,
            "reference_words": len(ref_words),
            "char_errors": char_errors,
            "reference_characters": len(ref),
        }
        scored.append(item)
        cell = by_language.setdefault(row["language"], {
            "examples": 0, "word_errors": 0, "reference_words": 0,
            "char_errors": 0, "reference_characters": 0,
            "latency_seconds": 0.0, "audio_seconds": 0.0,
        })
        cell["examples"] += 1
        cell["word_errors"] += word_errors
        cell["reference_words"] += len(ref_words)
        cell["char_errors"] += char_errors
        cell["reference_characters"] += len(ref)
        cell["latency_seconds"] += float(row["latency_seconds"])
        cell["audio_seconds"] += float(row["duration"])
        all_word_errors += word_errors
        all_words += len(ref_words)
        all_char_errors += char_errors
        all_chars += len(ref)
        total_latency += float(row["latency_seconds"])
        total_audio += float(row["duration"])

    for cell in by_language.values():
        cell["wer"] = cell["word_errors"] / max(1, cell["reference_words"])
        cell["cer"] = cell["char_errors"] / max(1, cell["reference_characters"])
        cell["mean_latency_seconds"] = cell["latency_seconds"] / max(1, cell["examples"])
        cell["real_time_factor"] = cell["latency_seconds"] / max(1e-9, cell["audio_seconds"])
        del cell["latency_seconds"]
        del cell["audio_seconds"]

    summary = {
        "examples": len(rows),
        "macro_wer": float(np.mean([cell["wer"] for cell in by_language.values()])),
        "macro_cer": float(np.mean([cell["cer"] for cell in by_language.values()])),
        "micro_wer": all_word_errors / max(1, all_words),
        "micro_cer": all_char_errors / max(1, all_chars),
        "mean_latency_seconds": total_latency / max(1, len(rows)),
        "real_time_factor": total_latency / max(1e-9, total_audio),
        "total_audio_seconds": total_audio,
        "total_inference_seconds": total_latency,
        "languages": by_language,
    }
    return summary, scored


def bootstrap_delta(base: list[dict], candidate: list[dict], iterations: int = 2000) -> dict:
    """Paired, stratified utterance bootstrap for candidate-minus-baseline macro WER/CER."""
    expected_clips = 30 * len(LANGUAGES)
    if len(base) != expected_clips or len(candidate) != expected_clips:
        raise ValueError(f"Paired bootstrap requires all {expected_clips} clips for both systems")
    base_map = {x["audio_sha256"]: x for x in base}
    cand_map = {x["audio_sha256"]: x for x in candidate}
    if base_map.keys() != cand_map.keys():
        raise ValueError("Providers were not evaluated on the exact same 90 audio files")
    rng = np.random.default_rng(20261231)
    languages = LANGUAGES
    samples = {}
    for language in languages:
        ids = [key for key, value in base_map.items() if value["language"] == language]
        if len(ids) != 30:
            raise ValueError(f"Expected 30 paired clips for {language}")
        samples[language] = ids

    baseline_wer, candidate_wer = [], []
    baseline_cer, candidate_cer = [], []
    for _ in range(iterations):
        bwer, cwer, bcer, ccer = [], [], [], []
        for language in languages:
            chosen = rng.choice(samples[language], size=30, replace=True)
            b_items = [base_map[key] for key in chosen]
            c_items = [cand_map[key] for key in chosen]
            bwer.append(sum(x["word_errors"] for x in b_items) / max(1, sum(x["reference_words"] for x in b_items)))
            cwer.append(sum(x["word_errors"] for x in c_items) / max(1, sum(x["reference_words"] for x in c_items)))
            bcer.append(sum(x["char_errors"] for x in b_items) / max(1, sum(x["reference_characters"] for x in b_items)))
            ccer.append(sum(x["char_errors"] for x in c_items) / max(1, sum(x["reference_characters"] for x in c_items)))
        baseline_wer.append(float(np.mean(bwer)))
        candidate_wer.append(float(np.mean(cwer)))
        baseline_cer.append(float(np.mean(bcer)))
        candidate_cer.append(float(np.mean(ccer)))

    dwer = np.asarray(candidate_wer) - np.asarray(baseline_wer)
    dcer = np.asarray(candidate_cer) - np.asarray(baseline_cer)
    return {
        "candidate_minus_sovereign_macro_wer_delta": float(np.mean(dwer)),
        "macro_wer_delta_95pct_ci": [float(np.quantile(dwer, 0.025)), float(np.quantile(dwer, 0.975))],
        "candidate_minus_sovereign_macro_cer_delta": float(np.mean(dcer)),
        "macro_cer_delta_95pct_ci": [float(np.quantile(dcer, 0.025)), float(np.quantile(dcer, 0.975))],
        "bootstrap_unit": "utterance, stratified within language, paired by audio SHA-256",
        "bootstrap_iterations": iterations,
        "bootstrap_seed": 20261231,
    }


def native_sovereign(samples: dict, native_root: Path) -> tuple[list[dict], dict]:
    """Run each language through its exact pinned TinyASR INT4 pack."""
    import sys

    sys_path = str(native_root.resolve())
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from sovereign_fast.tinyasr_capi import TinyASRPack

    models = native_root / "models"
    library = native_root / "lib" / "libsovereign_tinyasr.so"
    vad_gz = models / "silero_vad.onnx.gz"
    vad_path = models / "silero_vad-benchmark.onnx"
    if not vad_gz.is_file():
        raise FileNotFoundError(vad_gz)
    if not vad_path.exists():
        with gzip.open(vad_gz, "rb") as source, vad_path.open("wb") as destination:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                destination.write(chunk)

    languages = tuple(samples.keys())
    pack_to_languages: dict[str, list[str]] = {}
    for language in languages:
        pack_to_languages.setdefault(tinyasr_pack_for_language(language), []).append(language)

    rows = []
    load_seconds_by_pack: dict[str, float] = {}
    for pack_name, pack_languages in pack_to_languages.items():
        model_gz = models / f"{pack_name}.tzf.gz"
        model_path = models / f"{pack_name}-benchmark.tzf"
        if not model_gz.is_file():
            raise FileNotFoundError(model_gz)
        if not model_path.exists():
            with gzip.open(model_gz, "rb") as source, model_path.open("wb") as destination:
                while True:
                    chunk = source.read(1024 * 1024)
                    if not chunk:
                        break
                    destination.write(chunk)

        started = time.perf_counter()
        with TinyASRPack(library, model_path, vad_path, threads=2) as pack:
            load_seconds_by_pack[pack_name] = time.perf_counter() - started
            available = {str(language).lower() for language in pack.languages}
            missing = set(pack_languages) - available
            if missing:
                raise RuntimeError(
                    f"TinyASR pack {pack_name} is missing required languages "
                    f"{sorted(missing)}; available={sorted(available)}"
                )
            for language in pack_languages:
                for item in samples[language]:
                    audio = read_audio(item["audio_path"])
                    started = time.perf_counter()
                    hypothesis = pack.transcribe(
                        audio, language, beam=4, chunk_samples=80000
                    )
                    latency = time.perf_counter() - started
                    rows.append({
                        "language": language,
                        "reference": item["text"],
                        "hypothesis": hypothesis,
                        "duration": item["duration"],
                        "latency_seconds": latency,
                        "audio_sha256": item["audio_sha256"],
                    })

    if len(rows) != sum(len(items) for items in samples.values()):
        raise RuntimeError("SOVEREIGN did not return one result for every selected clip")
    return rows, {
        "model_id": "SOVEREIGN upstream pretrained INT4",
        "decode": "native C API, beam=4, threads=2",
        "model_load_seconds_by_pack": load_seconds_by_pack,
        "model_pack_by_language": {
            language: tinyasr_pack_for_language(language) for language in languages
        },
    }


def run_sravaani(samples: dict, token: str) -> tuple[list[dict], dict]:
    import gc
    import torch
    from huggingface_hub import model_info
    from transformers import AutoModel

    model_id = "ARTPARK-IISc/SraVaani-1.5"
    if not token.strip():
        raise ValueError("HF_TOKEN is required for gated SraVaani access")
    info = model_info(model_id, token=token)
    revision = str(info.sha)
    torch.set_num_threads(2)
    started = time.perf_counter()
    model = AutoModel.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=True,
        token=token,
    ).to("cpu").eval()
    load_seconds = time.perf_counter() - started
    rows = []
    for language in samples:
        language_name = LANGUAGE_NAMES[language]
        for item in samples[language]:
            started = time.perf_counter()
            hypotheses = model.transcribe(
                [str(item["audio_path"])],
                languages=[language_name],
                return_hypotheses=True,
            )
            latency = time.perf_counter() - started
            if not hypotheses:
                hypothesis = ""
            else:
                hypothesis = getattr(hypotheses[0], "text", None)
                if hypothesis is None:
                    hypothesis = str(hypotheses[0])
            rows.append({
                "language": language,
                "reference": item["text"],
                "hypothesis": str(hypothesis),
                "duration": item["duration"],
                "latency_seconds": latency,
                "audio_sha256": item["audio_sha256"],
            })
    del model
    gc.collect()
    return rows, {
        "model_id": model_id,
        "model_revision": revision,
        "decode": "official model.transcribe; language-restricted ISO language names; no custom vocabulary",
        "device": "CPU, 2 torch threads",
        "model_load_seconds": load_seconds,
        "license": "MIT",
    }


def run_indicconformer_600m(samples: dict, token: str) -> tuple[list[dict], dict]:
    """Run official gated IndicConformer-600M CTC on identical local audio."""
    import gc
    import torch
    from huggingface_hub import model_info
    from transformers import AutoModel

    model_id = "ai4bharat/indic-conformer-600m-multilingual"
    if not token.strip():
        raise ValueError("HF_TOKEN is required for gated IndicConformer-600M access")

    # Resolve main to an immutable commit first; record it for reproduction.
    info = model_info(model_id, token=token)
    revision = str(info.sha)
    torch.set_num_threads(2)
    started = time.perf_counter()
    model = AutoModel.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=True,
        token=token,
    ).to("cpu").eval()
    load_seconds = time.perf_counter() - started

    rows = []
    for language in samples:
        for item in samples[language]:
            waveform = torch.from_numpy(read_audio(item["audio_path"])).unsqueeze(0)
            started = time.perf_counter()
            with torch.no_grad():
                transcription = model(waveform, language, "ctc")
            latency = time.perf_counter() - started
            if isinstance(transcription, (list, tuple)):
                transcription = transcription[0] if transcription else ""
            elif isinstance(transcription, dict):
                transcription = (
                    transcription.get("text")
                    or transcription.get("transcription")
                    or transcription.get("prediction")
                    or ""
                )
            rows.append({
                "language": language,
                "reference": item["text"],
                "hypothesis": str(transcription or "").strip(),
                "duration": item["duration"],
                "latency_seconds": latency,
                "audio_sha256": item["audio_sha256"],
            })

    del model
    gc.collect()
    return rows, {
        "model_id": model_id,
        "model_revision": revision,
        "decode": "publisher AutoModel forward, CTC, explicit ISO-639-1 language code",
        "device": "CPU, 2 torch threads",
        "model_load_seconds": load_seconds,
        "license": "MIT-tagged publisher model card; repository access is gated",
    }


def run_hima(samples: dict) -> tuple[list[dict], dict]:
    """Run the public Hima-ASR q4 ONNX package on the exact shared clips."""
    from huggingface_hub import snapshot_download
    import sys

    languages = tuple(samples.keys())
    too_long = [
        row for language in languages for row in samples[language]
        if row["duration"] > 30.0
    ]
    if too_long:
        raise RuntimeError(
            f"Hima-ASR accepts 1-30 second clips; {len(too_long)} shared clips exceed 30 seconds"
        )

    model_repo = "Prahaladha/hima-asr-ONNX"
    local = snapshot_download(
        model_repo,
        revision="18fa854f8ecaf2f48fe7416035643f86da3834d8",
        allow_patterns=[
            "*.py", "*.npy", "*.json", "decide/*",
            "onnx/encoder_model_q4.onnx*",
            "onnx/decoder_model_int8.onnx*",
        ],
    )
    if local not in sys.path:
        sys.path.insert(0, local)
    from hima_onnx import HimaONNX

    started = time.perf_counter()
    model = HimaONNX(local, precision="q4", threads=2)
    load_seconds = time.perf_counter() - started
    rows = []
    for language in languages:
        for item in samples[language]:
            started = time.perf_counter()
            hypothesis = model.transcribe(str(item["audio_path"]), language=language)
            latency = time.perf_counter() - started
            if not isinstance(hypothesis, str) or not hypothesis.strip():
                raise RuntimeError(f"Hima-ASR returned an empty transcript for {language}")
            rows.append({
                "language": language,
                "reference": item["text"],
                "hypothesis": hypothesis,
                "duration": item["duration"],
                "latency_seconds": latency,
                "audio_sha256": item["audio_sha256"],
            })
    del model
    return rows, {
        "model_id": model_repo,
        "model_revision": "18fa854f8ecaf2f48fe7416035643f86da3834d8",
        "precision": "q4 encoder + int8 decoder (publisher ONNX export)",
        "decode": "greedy; explicit language code; native script; no prompt/keyterms",
        "device": "ONNX Runtime CPU, two threads",
        "model_load_seconds": load_seconds,
        "license": "Apache-2.0 components plus Gemma Terms of Use for derived text decoder; see publisher NOTICE",
    }



def run_indicconformer_120m(samples: dict) -> tuple[list[dict], dict]:
    """Run the pinned per-language IndicConformer-120M CTC ONNX exports on CPU."""
    import gc
    import sovereign_fast

    # The native C-API benchmark bundle is inserted at the front of sys.path
    # and contains a partial sovereign_fast namespace (tinyasr_capi only).
    # Extend that namespace with the checked-out repository package directory
    # before importing the optional IndicConformer backend.
    repo_package = str(Path(__file__).resolve().parents[1] / "sovereign_fast")
    package_paths = getattr(sovereign_fast, "__path__", None)
    if package_paths is None:
        raise ImportError("sovereign_fast is not an importable package")
    if repo_package not in package_paths:
        package_paths.append(repo_package)
    from sovereign_fast.indicconformer_120m_onnx import IndicConformer120MCPU

    model = IndicConformer120MCPU(threads=2, offline=False)
    rows = []
    try:
        for language in LANGUAGES:
            language_name = LANGUAGE_NAMES[language]
            # The backend releases the old ONNX session before loading the next
            # language, so peak resident model memory is one ~470 MB checkpoint.
            model.load_language(language_name)
            for item in samples[language]:
                audio = read_audio(item["audio_path"])
                started = time.perf_counter()
                hypothesis = model.transcribe(audio, language_name)
                latency = time.perf_counter() - started
                if not isinstance(hypothesis, str) or not hypothesis.strip():
                    raise RuntimeError(f"IndicConformer-120M returned an empty transcript for {language}")
                rows.append({
                    "language": language,
                    "reference": item["text"],
                    "hypothesis": hypothesis,
                    "duration": item["duration"],
                    "latency_seconds": latency,
                    "audio_sha256": item["audio_sha256"],
                })
        return rows, {
            "model_id": "sulabhkatiyar/indicconformer-120m-onnx",
            "model_revision": "16f1697d0631c9bb88e371fca24577efe0aa8617",
            "architecture": "per-language 120M-class IndicConformer encoder with CTC head",
            "decoder": "greedy CTC, native-script BPE vocabulary, blank_id=len(vocab)",
            "device": "ONNX Runtime CPUExecutionProvider only, 2 intra-op threads",
            "model_load_seconds_by_language": dict(model.model_load_seconds),
            "model_file_bytes_by_language": dict(model.model_file_bytes),
            "license": "Unresolved provenance: current Hugging Face metadata reports MIT, while earlier provenance notes report CC-BY-4.0; inference-only pending verification",
        }
    finally:
        model.close()
        del model
        gc.collect()

def run_sarvam(
    samples: dict,
    api_key: str,
    *,
    language_hint: bool = True,
    max_cost_inr: float = 500.0,
) -> tuple[list[dict], dict]:
    """Run Saaras v4 on shared clips, optionally omitting language_code for auto-LID."""
    import requests

    # Natural-speech experiments can intentionally use a strict subset of
    # the FLEURS language list. Derive validation and inference loops from the
    # supplied pack rather than indexing every global language.
    languages = tuple(samples.keys())
    estimate = estimate_provider_costs(samples)["saaras_v4_inr_ex_gst"]
    enforce_cost_cap("Saaras V4", estimate, max_cost_inr, "INR (ex GST)")
    too_long = [
        row for language in languages for row in samples[language]
        if row["duration"] > 30.0
    ]
    if too_long:
        raise RuntimeError(f"Saaras REST endpoint is capped at 30 seconds; {len(too_long)} shared clips exceed the limit")
    rows = []
    for language in languages:
        for item in samples[language]:
            started = time.perf_counter()
            form_data = {
                "model": "saaras:v4",
                "mode": "transcribe",
            }
            # For automatic language identification, omit language_code entirely.
            # Do not send a blank value: omission is the actual no-hint condition.
            if language_hint:
                form_data["language_code"] = SARVAM_CODES[language]
            with item["audio_path"].open("rb") as audio:
                response = requests.post(
                    "https://api.sarvam.ai/speech-to-text",
                    headers={"api-subscription-key": api_key},
                    data=form_data,
                    files={"file": (item["audio_path"].name, audio, "audio/wav")},
                    timeout=120,
                )
            response.raise_for_status()
            payload = response.json()
            hypothesis = payload.get("transcript")
            if not isinstance(hypothesis, str):
                raise RuntimeError("Saaras response did not contain a transcript field")
            rows.append({
                "language": language,
                "reference": item["text"],
                "hypothesis": hypothesis,
                "duration": item["duration"],
                "latency_seconds": time.perf_counter() - started,
                "audio_sha256": item["audio_sha256"],
            })
    return rows, {
        "model_id": "saaras:v4",
        "decode": (
            "REST transcribe mode; automatic language identification (language_code omitted); no keyterms"
            if not language_hint else
            "REST transcribe mode; explicit BCP-47 language hint; no keyterms"
        ),
        "language_hint_mode": "explicit" if language_hint else "automatic",
        "max_audio_seconds_per_request": 30,
        "public_pay_as_you_go_price_inr_per_minute_ex_gst": SAARAS_V4_INR_PER_MINUTE_EX_GST,
        "estimated_cost_inr_ex_gst": estimate,
        "configured_run_cap_inr_ex_gst": max_cost_inr,
    }


def run_gemini(samples: dict, api_key: str) -> tuple[list[dict], dict]:
    """Run Gemini Transcribe 1 through the Gemini Developer API Free tier.

    This path deliberately uses an AI Studio API key, not Vertex AI credentials.
    Only public FLEURS validation audio is sent; Google states Free-tier content
    may be used to improve its products. Calls are paced below 30 RPM.
    """
    from google import genai

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    rows = []
    last_request_started = None
    for language in LANGUAGES:
        for item in samples[language]:
            # Stay below the documented 30 requests/minute Free-tier limit.
            if last_request_started is not None:
                elapsed = time.monotonic() - last_request_started
                if elapsed < 2.1:
                    time.sleep(2.1 - elapsed)
            started = time.perf_counter()
            last_request_started = time.monotonic()
            audio_file = client.files.upload(file=str(item["audio_path"]))
            try:
                response = client.interactions.create(
                    model="gemini-transcribe-1",
                    input=[{
                        "type": "audio",
                        "uri": audio_file.uri,
                        "mime_type": audio_file.mime_type,
                    }],
                    generation_config={
                        "transcription_config": {
                            "language_codes": [GEMINI_CODES[language]],
                            "mode": {"type": "verbatim"},
                        }
                    },
                )
            finally:
                # Delete each uploaded public sample immediately; Google also
                # auto-deletes Files API uploads after 48 hours.
                try:
                    client.files.delete(name=audio_file.name)
                except Exception:
                    pass
            latency = time.perf_counter() - started
            hypothesis = str(getattr(response, "output_text", "") or "").strip()
            if not hypothesis:
                raise RuntimeError("Gemini response did not contain transcription text")
            rows.append({
                "language": language,
                "reference": item["text"],
                "hypothesis": hypothesis,
                "duration": item["duration"],
                "latency_seconds": latency,
                "audio_sha256": item["audio_sha256"],
            })
    return rows, {
        "model_id": "gemini-transcribe-1",
        "api": "Gemini Developer API v1beta (Google AI Studio API key; Free tier only)",
        "decode": "Interactions API VERBATIM; explicit BCP-47 language hint; no custom vocabulary",
        "rate_limit_pacing_seconds_between_requests": 2.1,
        "free_tier_limits_documented": {"requests_per_minute": 30, "tokens_per_minute": 100000, "requests_per_day": 300},
        "free_tier_content_use": "Google states Free-tier content may be used to improve its products; only public FLEURS audio is sent by this benchmark",
        "expected_provider_charge_usd": 0.0,
    }


def run_gemini_paid_developer_api(
    samples: dict,
    api_key: str,
    *,
    max_cost_usd: float = 5.0,
) -> tuple[list[dict], dict]:
    """Run Gemini Transcribe 1 on the paid Developer API tier via an AI Studio key.

    The API request shape is the documented Gemini Developer API Files +
    Interactions flow. Billing tier is determined by the Google AI Studio
    project associated with the API key. Only public FLEURS audio is sent.
    The estimated request cost plus 15% headroom is checked before first upload.
    """
    if not api_key.strip():
        raise ValueError("GEMINI_API_KEY is required for paid Developer API Gemini")
    estimate = estimate_provider_costs(samples)["gemini_transcribe_1_usd"]
    enforce_cost_cap("Gemini Transcribe 1 Developer API", estimate, max_cost_usd, "USD")
    rows, metadata = run_gemini(samples, api_key)
    paid_metadata = dict(metadata)
    paid_metadata.update({
        "api": "Gemini Developer API v1beta (Google AI Studio API key; Paid tier)",
        "developer_api_tier": "Paid",
        "expected_provider_charge_usd": estimate,
        "published_effective_blended_price_usd_per_audio_minute": GEMINI_TRANSCRIBE_1_USD_PER_MINUTE,
        "paid_tier_data_use": "Google states paid-tier content is not used to improve its products; only public FLEURS validation audio is sent.",
        "configured_estimate_cap_usd": max_cost_usd,
        "estimate_headroom_fraction": 0.15,
    })
    paid_metadata.pop("free_tier_limits_documented", None)
    paid_metadata.pop("free_tier_content_use", None)
    paid_metadata.pop("expected_provider_charge_usd", None)
    paid_metadata["expected_provider_charge_usd"] = estimate
    return rows, paid_metadata


def run_gemini_enterprise(
    samples: dict,
    project_id: str,
    location: str,
    *,
    max_cost_usd: float = 5.0,
) -> tuple[list[dict], dict]:
    """Run Gemini Transcribe 1 through Google Cloud's paid Gemini platform API.

    Uses short-lived Application Default Credentials from GitHub OIDC / Workload
    Identity Federation. Only public FLEURS validation audio is sent.
    """
    if not project_id.strip():
        raise ValueError("GCP project ID is required for Gemini Cloud")
    if location not in {"us", "eu"}:
        raise ValueError("Gemini Transcribe 1 Cloud location must be us or eu")
    estimate = estimate_provider_costs(samples)["gemini_transcribe_1_usd"]
    enforce_cost_cap("Gemini Transcribe 1", estimate, max_cost_usd, "USD")

    from google import genai
    from google.genai import types

    client = genai.Client(
        enterprise=True,
        project=project_id,
        location=location,
    )
    rows = []
    for language in LANGUAGES:
        for item in samples[language]:
            started = time.perf_counter()
            audio_bytes = item["audio_path"].read_bytes()
            response = client.models.generate_content(
                model="gemini-transcribe-1",
                contents=[
                    types.Part.from_bytes(data=audio_bytes, mime_type="audio/wav"),
                ],
                config=types.GenerateContentConfig(
                    audio_transcription_config=types.AudioTranscriptionConfig(
                        mode="VERBATIM",
                        language_codes=[GEMINI_CODES[language]],
                    ),
                ),
            )
            latency = time.perf_counter() - started
            parts = getattr(response, "parts", []) or []
            text_parts = [
                str(getattr(part, "text", "") or "")
                for part in parts
                if getattr(part, "text", None)
            ]
            if not text_parts:
                text_parts = [
                    str(getattr(getattr(part, "audio_transcription", None), "text", "") or "")
                    for part in parts
                ]
            hypothesis = "".join(text_parts).strip()
            if not hypothesis:
                hypothesis = str(getattr(response, "text", "") or "").strip()
            if not hypothesis:
                raise RuntimeError("Gemini Cloud response contained no transcription text")
            rows.append({
                "language": language,
                "reference": item["text"],
                "hypothesis": hypothesis,
                "duration": item["duration"],
                "latency_seconds": latency,
                "audio_sha256": item["audio_sha256"],
            })
    return rows, {
        "model_id": "gemini-transcribe-1",
        "api": "Google Cloud Gemini platform GenerateContent; paid enterprise/Cloud billing",
        "location": location,
        "project_id": project_id,
        "decode": "VERBATIM; explicit BCP-47 language hint; no custom vocabulary; no timestamp/diarization",
        "price_usd_per_audio_minute": GEMINI_TRANSCRIBE_1_USD_PER_MINUTE,
        "estimated_cost_usd": estimate,
        "configured_run_cap_usd": max_cost_usd,
        "cost_guard_headroom_fraction": 0.15,
        "data_residency_note": "Gemini Transcribe 1 Cloud multi-regions are us and eu; no India multi-region is documented.",
    }


def safe_provider_run(
    name: str,
    enabled: bool,
    function,
    providers: dict,
    scored_rows: dict,
    expected_clips: int,
):
    if not enabled:
        providers[name] = {"status": "skipped", "reason": "not enabled or credentials unavailable"}
        return
    try:
        rows, metadata = function()
        if len(rows) != expected_clips:
            raise RuntimeError(
                f"Provider returned {len(rows)} of {expected_clips} required clips"
            )
        metrics, scored = score_rows(rows)
        providers[name] = {"status": "completed", "metadata": metadata, "metrics": metrics}
        scored_rows[name] = scored
        print(json.dumps({
            "provider": name,
            "status": "completed",
            "macro_wer_pct": round(100 * metrics["macro_wer"], 3),
            "macro_cer_pct": round(100 * metrics["macro_cer"], 3),
            "mean_latency_seconds": round(metrics["mean_latency_seconds"], 3),
            "real_time_factor": round(metrics["real_time_factor"], 4),
        }), flush=True)
    except Exception as exc:
        failure = {
            "status": "failed",
            "error_type": type(exc).__name__,
            "note": "Error text and provider response bodies are intentionally not saved.",
        }
        # A missing import name is safe, actionable diagnostic metadata; do not
        # persist exception messages, local paths, credentials, or provider bodies.
        if isinstance(exc, ModuleNotFoundError) and getattr(exc, "name", None):
            failure["missing_module"] = str(exc.name)
        providers[name] = failure
        event = {"provider": name, "status": "failed", "error_type": type(exc).__name__}
        if isinstance(exc, ModuleNotFoundError) and getattr(exc, "name", None):
            event["missing_module"] = str(exc.name)
        print(json.dumps(event), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--validation-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-sravaani", action="store_true")
    parser.add_argument("--run-hima", action="store_true")
    parser.add_argument("--run-indicconformer-120m", action="store_true")
    parser.add_argument("--run-sarvam", action="store_true")
    parser.add_argument("--saaras-auto-language", action="store_true",
                        help="Run Saaras without language_code so the service detects language automatically; requires paid opt-in")
    parser.add_argument("--run-gemini", action="store_true",
                        help="Run the Gemini Developer API Free tier only on public FLEURS audio")
    parser.add_argument("--run-gemini-developer-paid", action="store_true",
                        help="Run Gemini Transcribe 1 via the paid Developer API using GEMINI_API_KEY and the configured USD cap")
    parser.add_argument("--run-gemini-enterprise", action="store_true",
                        help="Run paid Google Cloud Gemini Transcribe 1 through ADC / Workload Identity Federation")
    parser.add_argument("--gemini-project", default=os.environ.get("GCP_PROJECT_ID", ""))
    parser.add_argument("--gemini-location", default=os.environ.get("GCP_GEMINI_LOCATION", "us"))
    parser.add_argument("--max-gemini-cost-usd", type=float, default=5.0)
    parser.add_argument("--max-sarvam-cost-inr", type=float, default=500.0)
    parser.add_argument("--allow-paid-apis", action="store_true")
    parser.add_argument(
        "--gemini-free-tier-confirmed", action="store_true",
        help="Confirm GEMINI_API_KEY belongs to a Gemini Developer API Free-tier project with no billing account attached",
    )
    args = parser.parse_args()

    if args.run_sarvam and not args.allow_paid_apis:
        raise SystemExit("Paid Saaras API calls are blocked unless --allow-paid-apis is explicitly supplied")
    if args.saaras_auto_language and not args.run_sarvam:
        raise SystemExit("--saaras-auto-language requires --run-sarvam")
    if args.run_gemini and not args.gemini_free_tier_confirmed:
        raise SystemExit("Gemini Developer API Free tier requires --gemini-free-tier-confirmed")
    if args.run_gemini and (args.run_gemini_developer_paid or args.run_gemini_enterprise):
        raise SystemExit("Choose only one Gemini route per run")
    if args.run_gemini_developer_paid and args.run_gemini_enterprise:
        raise SystemExit("Choose paid Developer API or paid Cloud WIF, not both")
    if args.run_gemini_developer_paid and not args.allow_paid_apis:
        raise SystemExit("Paid Gemini Developer API calls are blocked unless --allow-paid-apis is explicitly supplied")
    if args.run_gemini_enterprise and not args.allow_paid_apis:
        raise SystemExit("Paid Gemini Cloud calls are blocked unless --allow-paid-apis is explicitly supplied")
    if args.run_gemini_enterprise and (not args.gemini_project or args.gemini_location not in {"us", "eu"}):
        raise SystemExit("Paid Gemini Cloud requires --gemini-project and --gemini-location us|eu")

    samples = load_samples(args.validation_dir.resolve(), args.validation_summary.resolve())
    durations = [row["duration"] for language in LANGUAGES for row in samples[language]]
    total_audio_seconds = float(sum(durations))
    manifest_hash = sha256_manifest(samples)
    estimates = estimate_provider_costs(samples)
    if args.run_sarvam:
        enforce_cost_cap("Saaras V4", estimates["saaras_v4_inr_ex_gst"], args.max_sarvam_cost_inr, "INR (ex GST)")
    if args.run_gemini_enterprise or args.run_gemini_developer_paid:
        enforce_cost_cap("Gemini Transcribe 1", estimates["gemini_transcribe_1_usd"], args.max_gemini_cost_usd, "USD")
    print(json.dumps({
        "dataset": "google/fleurs",
        "split": "validation",
        "clips": sum(len(samples[language]) for language in LANGUAGES),
        "per_language": 30,
        "manifest_sha256": manifest_hash,
        "total_audio_minutes": round(total_audio_seconds / 60, 3),
        "estimated_saaras_cost_inr_ex_gst": round(estimates["saaras_v4_inr_ex_gst"], 2),
        "estimated_gemini_cloud_cost_usd": round(estimates["gemini_transcribe_1_usd"], 4),
        "configured_saaras_run_cap_inr_ex_gst": args.max_sarvam_cost_inr,
        "configured_gemini_run_cap_usd": args.max_gemini_cost_usd,
        "gemini_api_tier": (
            "Google Cloud paid enterprise" if args.run_gemini_enterprise
            else "Developer API paid" if args.run_gemini_developer_paid
            else "Developer API Free Tier" if args.run_gemini else "not enabled"
        ),
        "gemini_expected_api_charge_usd": (
            estimates["gemini_transcribe_1_usd"] if (args.run_gemini_enterprise or args.run_gemini_developer_paid)
            else 0.0 if args.run_gemini else None
        ),
        "publisher_test_split_accessed": False,
    }), flush=True)

    providers = {}
    scored_rows = {}
    baseline_rows, baseline_meta = native_sovereign(samples, args.native_root.resolve())
    baseline_metrics, baseline_scored = score_rows(baseline_rows)
    providers["sovereign_upstream_int4"] = {
        "status": "completed",
        "metadata": baseline_meta,
        "metrics": baseline_metrics,
    }
    scored_rows["sovereign_upstream_int4"] = baseline_scored

    hf_token = os.environ.get("HF_TOKEN", "").strip()
    safe_provider_run(
        "sravaani_1_5",
        args.run_sravaani and bool(hf_token),
        lambda: run_sravaani(samples, hf_token),
        providers,
        scored_rows,
        expected_clips=sum(len(items) for items in samples.values()),
    )

    safe_provider_run(
        "hima_asr_onnx_q4",
        args.run_hima,
        lambda: run_hima(samples),
        providers,
        scored_rows,
        expected_clips=sum(len(items) for items in samples.values()),
    )

    safe_provider_run(
        "indicconformer_120m_ctc_onnx",
        args.run_indicconformer_120m,
        lambda: run_indicconformer_120m(samples),
        providers,
        scored_rows,
        expected_clips=sum(len(items) for items in samples.values()),
    )

    sarvam_key = os.environ.get("SARVAM_API_KEY", "").strip()
    sarvam_provider_name = (
        "saaras_v4_auto_language" if args.saaras_auto_language else "saaras_v4"
    )
    safe_provider_run(
        sarvam_provider_name,
        args.run_sarvam and args.allow_paid_apis and bool(sarvam_key),
        lambda: run_sarvam(
            samples,
            sarvam_key,
            language_hint=not args.saaras_auto_language,
            max_cost_inr=args.max_sarvam_cost_inr,
        ),
        providers,
        scored_rows,
        expected_clips=sum(len(items) for items in samples.values()),
    )

    gemini_api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    safe_provider_run(
        "gemini_transcribe_1_free_tier",
        args.run_gemini and args.gemini_free_tier_confirmed and bool(gemini_api_key),
        lambda: run_gemini(samples, gemini_api_key),
        providers,
        scored_rows,
        expected_clips=sum(len(items) for items in samples.values()),
    )

    safe_provider_run(
        "gemini_transcribe_1_developer_paid",
        args.run_gemini_developer_paid and args.allow_paid_apis and bool(gemini_api_key),
        lambda: run_gemini_paid_developer_api(
            samples,
            gemini_api_key,
            max_cost_usd=args.max_gemini_cost_usd,
        ),
        providers,
        scored_rows,
        expected_clips=sum(len(items) for items in samples.values()),
    )

    safe_provider_run(
        "gemini_transcribe_1_cloud_paid",
        args.run_gemini_enterprise and args.allow_paid_apis,
        lambda: run_gemini_enterprise(
            samples,
            args.gemini_project,
            args.gemini_location,
            max_cost_usd=args.max_gemini_cost_usd,
        ),
        providers,
        scored_rows,
        expected_clips=sum(len(items) for items in samples.values()),
    )

    baseline_scored = scored_rows["sovereign_upstream_int4"]
    comparisons = {}
    for name, candidate in scored_rows.items():
        if name == "sovereign_upstream_int4":
            continue
        comparisons[name] = bootstrap_delta(baseline_scored, candidate)
    report = {
        "status": "completed",
        "dataset": "google/fleurs",
        "split": "validation",
        "dataset_revision_and_exclusion_ledger": "recorded by validation-summary artifact",
        "languages": list(LANGUAGES),
        "clips_per_language": 30,
        "total_clips": sum(len(samples[language]) for language in LANGUAGES),
        "manifest_sha256": manifest_hash,
        "audio_sha256s": {
            language: [row["audio_sha256"] for row in samples[language]]
            for language in LANGUAGES
        },
        "publisher_test_split_accessed": False,
        "normalization": NORMALIZATION,
        "scoring": "macro WER/CER is the unweighted mean of Assamese, Bengali, Hindi and Odia rates; micro scores pool references. Lower is better.",
        "decode_policy": "Saaras automatic-language mode is a separate no-language_code ablation when selected; all other providers use their documented decoder and explicit language hint where supported. No custom vocabulary, prompts, or transcript correction.",
        "providers": providers,
        "paired_bootstrap_vs_sovereign_upstream_int4": comparisons,
        "api_cost_estimate": {
            "total_audio_minutes": total_audio_seconds / 60,
            "saaras_v4_inr_ex_gst": total_audio_seconds / 60 * 0.49 if args.run_sarvam else 0.0,
            "gemini_transcribe_1_usd": (
                estimates["gemini_transcribe_1_usd"]
                if (args.run_gemini_enterprise or args.run_gemini_developer_paid)
                else 0.0 if args.run_gemini else None
            ),
            "gemini_tier": (
                "Google Cloud paid enterprise" if args.run_gemini_enterprise
                else "Developer API paid" if args.run_gemini_developer_paid
                else "Developer API Free tier" if args.run_gemini else "not enabled"
            ),
            "gemini_estimate_cap_usd": args.max_gemini_cost_usd if (args.run_gemini_enterprise or args.run_gemini_developer_paid) else None,
            "note": "Paid Gemini Developer API and Cloud routes enforce the estimated audio-minute cost plus 15% headroom before provider calls. Free-tier calls require explicit no-billing confirmation and Google states free-tier content may be used to improve its products. Only public FLEURS audio is sent; uploaded Files API audio is deleted after each request on a best-effort basis.",
        },
        "limitations": [
            "FLEURS is read speech, not spontaneous or code-switched conversation.",
            "Gemini Transcribe 1 marks Assamese, Bengali and Odia Experimental in current Google language-readiness documentation; Hindi is marked Supported.",
            "Provider-native decoding differs; this compares complete transcription systems, not identical decoder implementations.",
            "120 clips (30 per language) is a controlled DEV diagnostic, not a statistically definitive benchmark.",
            "FLEURS is read speech, not spontaneous or code-switched conversation.",
            "Google Cloud Gemini Transcribe 1 multi-regions are us/eu; review residency obligations before using private Indian recordings.",
        ],
        "promotion_eligible": False,
        "raw_transcripts_or_per_utterance_hypotheses_saved": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "provider_status": {name: value["status"] for name, value in providers.items()},
        "output": str(args.output),
    }), flush=True)
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main())
