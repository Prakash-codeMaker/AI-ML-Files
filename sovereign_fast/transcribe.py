#!/usr/bin/env python3
"""Low-latency CLI for SOVEREIGN's public multilingual ASR backends.

The CLI loads one backend once and can transcribe multiple files in one process.
It intentionally keeps speed and fidelity policies explicit rather than hiding
the accuracy/latency trade-off behind an unvalidated learned router.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

FLEURS_LANGUAGES = {
    "assamese": ("as_in", "as"),
    "bengali": ("bn_in", "bn"),
    "gujarati": ("gu_in", "gu"),
    "hindi": ("hi_in", "hi"),
    "kannada": ("kn_in", "kn"),
    "malayalam": ("ml_in", "ml"),
    "marathi": ("mr_in", "mr"),
    "odia": ("or_in", "or"),
    "punjabi": ("pa_in", "pa"),
    "tamil": ("ta_in", "ta"),
    "telugu": ("te_in", "te"),
    "urdu": ("ur_pk", "ur"),
}
SRAVAANI_LANGUAGES = {
    "bengali", "hindi", "kannada", "malayalam",
    "marathi", "punjabi", "tamil", "telugu",
}
LANGUAGE_ALIASES = {
    "as": "assamese", "as_in": "assamese",
    "bn": "bengali", "bn_in": "bengali",
    "gu": "gujarati", "gu_in": "gujarati",
    "hi": "hindi", "hi_in": "hindi",
    "kn": "kannada", "kn_in": "kannada",
    "ml": "malayalam", "ml_in": "malayalam",
    "mr": "marathi", "mr_in": "marathi",
    "or": "odia", "or_in": "odia",
    "pa": "punjabi", "pa_in": "punjabi",
    "ta": "tamil", "ta_in": "tamil",
    "te": "telugu", "te_in": "telugu",
    "ur": "urdu", "ur_pk": "urdu",
}
PRAVEGA_REPO = "dheeyantra/pravega-streaming-asr-v1"
PRAVEGA_REV = "5c3ef886ca037b9b5d0df62348796ce2dcdca69c"
SRAVAANI_REPO = "blackorbs/sravaani-1.5-sherpa-onnx"
SRAVAANI_REV = "be1c9942037af4589e4355af90bb525ac609e483"
INDICCONFORMER_REPO = "yashwork-byte/indic-conformer-600m-int8-onnx"
INDICCONFORMER_REV = "9c590ef62f537c30de47df62e525539938549f13"
INDICCONFORMER_120M_REPO = "sulabhkatiyar/indicconformer-120m-onnx"
INDICCONFORMER_120M_REV = "16f1697d0631c9bb88e371fca24577efe0aa8617"
INDICCONFORMER_120M_LANGUAGES = {
    "assamese": "as", "bengali": "bn", "gujarati": "gu", "hindi": "hi",
    "kannada": "kn", "malayalam": "ml", "marathi": "mr", "odia": "or",
    "punjabi": "pa", "tamil": "ta", "telugu": "te", "urdu": "ur",
}
INDICCONFORMER_LANGUAGES = {
    "assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or",
}
TINYASR_LANGUAGES = {
    "assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or",
}
TINYASR_PACKS = {
    "assamese": "gu-bn-pa-si-or-as.tzf",
    "bengali": "gu-bn-pa-si-or-as.tzf",
    "hindi": "hi-mr-ur.tzf",
    "odia": "gu-bn-pa-si-or-as.tzf",
}
INDICCONFORMER_REQUIRED_ASSETS = (
    "preprocessor.ts", "vocab.json", "language_masks.json", "encoder.onnx",
    "ctc_decoder.onnx", "rnnt_decoder.onnx", "joint_enc.onnx",
    "joint_pred.onnx", "joint_pre_net.onnx",
    "joint_post_net_as.onnx", "joint_post_net_bn.onnx",
    "joint_post_net_hi.onnx", "joint_post_net_or.onnx",
)
SRAVAANI_SHA256 = {
    "encoder.int8.onnx": "84ab83dda5fc5ac999635ce9655df38df524b65bd30e594de03e34123943ff6f",
    "decoder.int8.onnx": "bef88379ff35cc7c886a71c412b10fe8308e86602711cf6c24381b6727015e3e",
    "joiner.int8.onnx": "9ca7d313aff1c9e6c35b441ee71e0ecd9d8ca5b204c7dc5f25cb959de111c63f",
    "tokens.txt": "c7ec5663275afc974ef21cc412c46e6210befdb42b2a5b54df9fd895451be1a6",
}


def normalize_language(value: str) -> str:
    key = str(value).strip().lower().replace(" ", "").replace("-", "").replace("_", "_")
    key_compact = key.replace("_", "")
    if key in FLEURS_LANGUAGES:
        return key
    if key_compact in FLEURS_LANGUAGES:
        return key_compact
    alias = LANGUAGE_ALIASES.get(key) or LANGUAGE_ALIASES.get(key_compact)
    if alias:
        return alias
    raise ValueError(
        f"Unsupported language '{value}'. Choose one of: "
        + ", ".join(name.title() for name in FLEURS_LANGUAGES)
    )


def resolve_engine(language: str, mode: str = "fast") -> dict[str, str]:
    """Resolve a transparent, deterministic backend policy."""
    language = normalize_language(language)
    mode = mode.lower()
    if mode not in {"fast", "streaming", "balanced", "accuracy", "indicconformer-ctc", "indicconformer-rnnt", "indicconformer-120m", "indiccontext-preview", "tinyasr-int4"}:
        raise ValueError("mode must be one of: fast, streaming, balanced, accuracy, indicconformer-ctc, indicconformer-rnnt, indicconformer-120m, indiccontext-preview, tinyasr-int4")

    if mode == "tinyasr-int4":
        if language not in TINYASR_LANGUAGES:
            raise ValueError(
                "tinyasr-int4 currently supports only Assamese, Bengali, Hindi and Odia"
            )
        return {
            "backend": "tinyasr_int4",
            "decoder": "beam",
            "language": language,
            "language_code": TINYASR_LANGUAGES[language],
            "reason": "explicit TinyASR INT4 offline pack through the official native C API; no default routing change",
        }

    if mode == "indiccontext-preview":
        if language not in {"assamese", "bengali", "hindi", "odia"}:
            raise ValueError(
                "indiccontext-preview is currently limited to Assamese, Bengali, Hindi and Odia"
            )
        if language in {"bengali", "hindi"}:
            return {
                "backend": "indicconformer_int8",
                "decoder": "rnnt",
                "language": language,
                "reason": "speaker-clustered IndicContextEval favours RNNT for Bengali/Hindi; preview route pending independent conversational replication",
            }
        return {
            "backend": "pravega",
            "decoder": "beam",
            "language": language,
            "reason": "conservative Pravega beam fallback; IndicContextEval support is absent for Assamese and IndicConformer did not improve the Odia point estimate",
        }

    if mode == "indicconformer-120m":
        if language not in INDICCONFORMER_120M_LANGUAGES:
            raise ValueError(f"IndicConformer-120M does not declare support for {language.title()}")
        return {
            "backend": "indicconformer_120m_ctc",
            "decoder": "ctc",
            "language": language,
            "reason": "explicit per-language 120M CTC ONNX model; one CPU session loaded lazily and no automatic routing",
        }

    if mode in {"indicconformer-ctc", "indicconformer-rnnt"}:
        if language not in INDICCONFORMER_LANGUAGES:
            raise ValueError(
                f"{mode} supports only Assamese, Bengali, Hindi and Odia; got {language.title()}"
            )
        return {
            "backend": "indicconformer_int8",
            "decoder": "ctc" if mode.endswith("ctc") else "rnnt",
            "language": language,
            "reason": "explicit IndicConformer-600M public INT8 ONNX CPU mode; selected by caller, never by default routing",
        }

    if mode == "streaming":
        return {
            "backend": "pravega_streaming",
            "decoder": "greedy",
            "language": language,
            "reason": "incremental partial transcripts are emitted from 320 ms audio chunks",
        }
    if mode == "fast" and language in SRAVAANI_LANGUAGES:
        return {
            "backend": "sravaani_int8",
            "decoder": "greedy",
            "language": language,
            "reason": "lowest measured CPU latency among the tested supported backends",
        }
    decoder = "beam" if mode == "accuracy" else "greedy"
    reason = (
        "Pravega supports this language; SraVaani INT8 conversion has no declared support"
        if mode == "fast"
        else "Pravega greedy full-context decoding"
        if mode == "balanced"
        else "Pravega full-context beam search with language-model fusion"
    )
    return {
        "backend": "pravega",
        "decoder": decoder,
        "language": language,
        "reason": reason,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_audio(path: str | Path) -> tuple[Any, float, dict[str, Any]]:
    """Read WAV/FLAC/MP3, convert to mono float32, and resample to 16 kHz.

    MP3 decoding requires libsndfile >= 1.1.0. Modern python-soundfile wheels
    bundle a compatible library; a system libsndfile may be older.
    """
    import numpy as np
    import soundfile as sf

    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Audio file not found: {source}")
    if source.suffix.lower() == ".mp3":
        version_text = str(getattr(sf, "__libsndfile_version__", "0.0.0"))
        version_parts = tuple(int(part) for part in re.findall(r"\d+", version_text)[:3])
        version_parts = (version_parts + (0, 0, 0))[:3]
        if version_parts < (1, 1, 0):
            raise RuntimeError(
                f"MP3 requires libsndfile >= 1.1.0, but this environment has {version_text}. "
                "Install a current binary wheel with: python -m pip install --upgrade soundfile"
            )

    started = time.perf_counter()
    try:
        audio, sample_rate = sf.read(source, dtype="float32", always_2d=True)
    except (RuntimeError, ValueError) as exc:
        if source.suffix.lower() == ".mp3":
            raise RuntimeError(
                f"Could not decode MP3 {source}; verify libsndfile >= 1.1.0 and that the file is valid: {exc}"
            ) from exc
        raise
    if audio.size == 0:
        raise ValueError(f"Audio file is empty: {source}")
    if not np.isfinite(audio).all():
        raise ValueError(f"Audio contains NaN or infinite samples: {source}")

    original_channels = int(audio.shape[1])
    mono = np.ascontiguousarray(audio.mean(axis=1), dtype=np.float32)
    original_rate = int(sample_rate)
    if original_rate != 16000:
        from scipy.signal import resample_poly
        divisor = math.gcd(original_rate, 16000)
        mono = resample_poly(mono, 16000 // divisor, original_rate // divisor)
        mono = np.ascontiguousarray(mono, dtype=np.float32)

    duration = len(mono) / 16000.0
    if duration <= 0:
        raise ValueError(f"Audio contains no usable samples: {source}")
    metadata = {
        "source_sample_rate_hz": original_rate,
        "sample_rate_hz": 16000,
        "source_channels": original_channels,
        "duration_seconds": duration,
        "preprocess_ms": (time.perf_counter() - started) * 1000.0,
    }
    return mono, duration, metadata


def _download(repo: str, revision: str, allow_patterns: list[str], offline: bool) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Install huggingface_hub first: pip install huggingface_hub"
        ) from exc
    try:
        return Path(snapshot_download(
            repo_id=repo,
            revision=revision,
            allow_patterns=allow_patterns,
            local_files_only=offline,
        ))
    except Exception as exc:
        mode = "offline cache miss" if offline else "download failed"
        raise RuntimeError(f"{mode} for {repo}@{revision}: {exc}") from exc


def load_sravaani(threads: int, offline: bool = False):
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise RuntimeError(
            "Fast mode for this language requires SraVaani INT8. "
            "Install it with: pip install -r sovereign_fast/requirements-sravaani.txt"
        ) from exc

    directory = _download(
        SRAVAANI_REPO, SRAVAANI_REV, list(SRAVAANI_SHA256), offline
    )
    for filename, expected in SRAVAANI_SHA256.items():
        actual = _sha256(directory / filename)
        if actual != expected:
            raise RuntimeError(
                f"SHA-256 mismatch for {filename}: expected {expected}, got {actual}"
            )

    model = sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(directory / "encoder.int8.onnx"),
        decoder=str(directory / "decoder.int8.onnx"),
        joiner=str(directory / "joiner.int8.onnx"),
        tokens=str(directory / "tokens.txt"),
        num_threads=threads,
        sample_rate=16000,
        feature_dim=128,
        decoding_method="greedy_search",
        provider="cpu",
        model_type="nemo_transducer",
    )
    return model, str(directory)


def load_pravega(language: str, decoder: str, threads: int, offline: bool = False):
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "Pravega requires CPU PyTorch. Install the CPU wheel first, then "
            "pip install -r sovereign_fast/requirements-pravega.txt"
        ) from exc

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    _, language_code = FLEURS_LANGUAGES[language]
    patterns = [
        "config.json", "model.safetensors", "bpe.model", "tokens.txt",
        "pravega_asr/**",
    ]
    if decoder == "beam":
        patterns.extend([
            "lm/weights.json",
            f"lm/{language_code}.npz",
            f"lm/{language_code}.lodr.npz",
        ])
    directory = _download(PRAVEGA_REPO, PRAVEGA_REV, patterns, offline)
    if decoder == "beam":
        for filename in (
            "weights.json", f"{language_code}.npz", f"{language_code}.lodr.npz"
        ):
            path = directory / "lm" / filename
            if not path.is_file():
                raise RuntimeError(f"Missing pinned Pravega language-model asset: {path}")

    sys.path.insert(0, str(directory))
    try:
        from pravega_asr import Recognizer
    except ImportError as exc:
        raise RuntimeError(
            "Could not import pravega_asr from the pinned Pravega snapshot. "
            "Check the CPU PyTorch, safetensors and sentencepiece installations."
        ) from exc

    model = Recognizer(str(directory), device="cpu", decoding=decoder)
    return model, str(directory)



def load_indicconformer_int8(decoder: str, threads: int, offline: bool = False):
    """Load the pinned public IndicConformer INT8 export on CPU only."""
    if decoder not in {"ctc", "rnnt"}:
        raise ValueError("IndicConformer decoder must be ctc or rnnt")
    try:
        import torch
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from indicconformer_model_onnx import IndicASRConfig, IndicASRModel
    except ImportError as exc:
        raise RuntimeError(
            "IndicConformer mode requires the optional CPU dependencies: "
            "pip install -r sovereign_fast/requirements-indicconformer.txt"
        ) from exc

    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if "CPUExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("ONNX Runtime CPUExecutionProvider is not available")

    directory = Path(snapshot_download(
        repo_id=INDICCONFORMER_REPO,
        revision=INDICCONFORMER_REV,
        repo_type="model",
        local_files_only=offline,
        allow_patterns=["assets/**"],
    ))
    assets = directory / "assets"
    missing = [name for name in INDICCONFORMER_REQUIRED_ASSETS if not (assets / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Pinned IndicConformer export is incomplete; missing: {', '.join(missing)}"
        )
    model = IndicASRModel(IndicASRConfig(ts_folder=str(directory), device="cpu", onnx_intra_op_threads=threads))
    model.eval()
    available = set(getattr(model, "available_languages", ()))
    missing_languages = set(INDICCONFORMER_LANGUAGES.values()) - available
    if missing_languages:
        raise RuntimeError(
            f"Pinned IndicConformer export lacks language heads: {sorted(missing_languages)}"
        )
    if str(model.d) != "cpu":
        raise RuntimeError(f"Expected IndicConformer CPU device, received {model.d}")
    return model, str(directory)




def load_indicconformer_120m(language: str, threads: int, offline: bool = False):
    """Load the explicit language-specific 120M CTC ONNX model on CPU."""
    language = normalize_language(language)
    try:
        try:
            from .indicconformer_120m_onnx import IndicConformer120MCPU
        except ImportError:
            from indicconformer_120m_onnx import IndicConformer120MCPU
    except ImportError as exc:
        raise RuntimeError(
            "IndicConformer-120M requires optional dependencies: "
            "pip install -r sovereign_fast/requirements-indicconformer-120m.txt"
        ) from exc
    model = IndicConformer120MCPU(threads=threads, offline=offline)
    model_path = model.load_language(language)
    return model, model_path


def transcribe_one(
    model: Any, route: dict[str, str], audio: Any, duration: float,
    on_partial=None,
) -> tuple[str, float, float | None]:
    started = time.perf_counter()
    first_partial_ms = None
    if route["backend"] == "indicconformer_120m_ctc":
        text = str(model.transcribe(audio, route["language"]))
    elif route["backend"] == "tinyasr_int4":
        text = str(model.transcribe(audio, route["language_code"], beam=4))
    elif route["backend"] == "indicconformer_int8":
        import numpy as np
        import torch
        audio_array = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
        if audio_array.ndim != 1:
            raise ValueError("IndicConformer expects mono one-dimensional audio")
        if audio_array.size < 1600:
            audio_array = np.pad(audio_array, (0, 1600 - audio_array.size))
        if not np.isfinite(audio_array).all():
            raise ValueError("IndicConformer audio contains NaN or infinite samples")
        wav = torch.from_numpy(audio_array).float().unsqueeze(0)
        language_code = INDICCONFORMER_LANGUAGES[route["language"]]
        with torch.inference_mode():
            text = str(model(wav, language_code, decoding=route["decoder"]))
    elif route["backend"] == "sravaani_int8":
        stream = model.create_stream()
        stream.accept_waveform(16000, audio)
        model.decode_stream(stream)
        text = str(stream.result.text)
    elif route["backend"] == "pravega_streaming":
        _, language_code = FLEURS_LANGUAGES[route["language"]]
        stream = model.stream(language_code)
        chunk_samples = 5120  # 320 ms at 16 kHz, matching Pravega's streaming chunk size
        last_partial = ""
        for start in range(0, len(audio), chunk_samples):
            stream.accept(audio[start:start + chunk_samples])
            partial = str(stream.text)
            if partial and partial != last_partial:
                if first_partial_ms is None:
                    first_partial_ms = (time.perf_counter() - started) * 1000.0
                if on_partial is not None:
                    on_partial(partial)
                last_partial = partial
        text = str(stream.finish())
        if on_partial is not None and text and text != last_partial:
            on_partial(text)
    else:
        import torch
        _, language_code = FLEURS_LANGUAGES[route["language"]]
        with torch.inference_mode():
            text = str(model.transcribe(
                audio, language_code, mode="full", decoding=route["decoder"]
            ))
    elapsed = time.perf_counter() - started
    return text, elapsed, first_partial_ms


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fast local multilingual ASR using pinned CPU-only public models."
    )
    parser.add_argument(
        "audio", nargs="+",
        help="One or more WAV/FLAC files. The model is loaded once for the whole batch.",
    )
    parser.add_argument(
        "--language", required=True,
        help="Language name or code: as, bn, gu, hi, kn, ml, mr, or, pa, ta, te, ur.",
    )
    parser.add_argument(
        "--mode", choices=("fast", "streaming", "balanced", "accuracy", "indicconformer-ctc", "indicconformer-rnnt", "indicconformer-120m", "indiccontext-preview", "tinyasr-int4"), default="fast",
        help="fast: latency-first routing; streaming: incremental Pravega; balanced: Pravega greedy; "
             "accuracy: Pravega beam+LM; indicconformer-ctc/rnnt: four-language 600M INT8 ONNX CPU; "
             "indicconformer-120m: per-language 120M CTC ONNX CPU; tinyasr-int4: explicit offline TinyASR pack "
             "for Assamese/Bengali/Hindi/Odia; indiccontext-preview: experimental IndicContext route. Default: fast.",
    )
    parser.add_argument(
        "--tinyasr-library", type=Path,
        help="Path to the compiled TinyASR native shared library; required for --mode tinyasr-int4.",
    )
    parser.add_argument(
        "--tinyasr-models-dir", type=Path,
        help="Directory containing the uncompressed TinyASR .tzf packs and silero_vad.onnx.",
    )
    parser.add_argument(
        "--threads", type=int, default=min(4, os.cpu_count() or 1),
        help="CPU threads (default: min(4, logical cores)).",
    )
    parser.add_argument("--offline", action="store_true",
                        help="Use cached model files only; do not download.")
    parser.add_argument("--json", action="store_true",
                        help="Emit JSON results with latency and real-time factor.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.threads < 1 or args.threads > 64:
        raise SystemExit("--threads must be between 1 and 64")

    try:
        language = normalize_language(args.language)
        route = resolve_engine(language, args.mode)
        for path in args.audio:
            if not Path(path).expanduser().is_file():
                raise FileNotFoundError(f"Audio file not found: {path}")

        load_started = time.perf_counter()
        if route["backend"] == "tinyasr_int4":
            if args.tinyasr_library is None or args.tinyasr_models_dir is None:
                raise ValueError(
                    "--mode tinyasr-int4 requires both --tinyasr-library and --tinyasr-models-dir"
                )
            try:
                from .tinyasr_capi import TinyASRPack
            except ImportError:
                from tinyasr_capi import TinyASRPack
            pack_path = args.tinyasr_models_dir / TINYASR_PACKS[language]
            vad_path = args.tinyasr_models_dir / "silero_vad.onnx"
            model = TinyASRPack(
                args.tinyasr_library, pack_path, vad_path, threads=args.threads
            )
            available_codes = {code.lower() for code in model.languages}
            if route["language_code"].lower() not in available_codes:
                model.close()
                raise RuntimeError(
                    f"TinyASR pack {pack_path.name} does not declare {route['language_code']}"
                )
            model_path = str(pack_path)
            model_name = "Telegram TinyASR INT4 (native C API, CPU)"
        elif route["backend"] == "sravaani_int8":
            model, model_path = load_sravaani(args.threads, args.offline)
            model_name = "SraVaani 1.5 INT8 (Sherpa-ONNX CPU)"
        elif route["backend"] == "indicconformer_120m_ctc":
            model, model_path = load_indicconformer_120m(
                language, args.threads, args.offline
            )
            model_name = "IndicConformer-120M per-language CTC ONNX (CPU)"
        elif route["backend"] == "indicconformer_int8":
            model, model_path = load_indicconformer_int8(
                route["decoder"], args.threads, args.offline
            )
            model_name = f"IndicConformer-600M INT8 ONNX {route['decoder'].upper()} (CPU)"
        else:
            model, model_path = load_pravega(
                language, route["decoder"], args.threads, args.offline
            )
            if route["backend"] == "pravega_streaming":
                model_name = "Pravega v1 streaming greedy (CPU)"
            else:
                suffix = "beam + LM" if route["decoder"] == "beam" else "greedy"
                model_name = f"Pravega v1 {suffix} (CPU)"
        model_load_seconds = time.perf_counter() - load_started

        results = []
        for path in args.audio:
            audio, duration, meta = read_audio(path)
            partial_callback = None
            if route["backend"] == "pravega_streaming" and not args.json:
                if len(args.audio) > 1:
                    print(f"\n[{path}]")
                partial_callback = lambda partial: print(
                    "\r" + partial, end="", file=sys.stdout, flush=True
                )
            text, inference_seconds, first_partial_ms = transcribe_one(
                model, route, audio, duration, on_partial=partial_callback
            )
            results.append({
                "file": str(path),
                "language": language,
                "mode": args.mode,
                "backend": model_name,
                "decoder": route["decoder"],
                "transcript": text,
                "audio_seconds": duration,
                "preprocess_ms": round(meta["preprocess_ms"], 3),
                "inference_ms": round(inference_seconds * 1000.0, 3),
                "first_partial_ms": None if first_partial_ms is None else round(first_partial_ms, 3),
                "real_time_factor": round(inference_seconds / duration, 5),
                "model_load_seconds": round(model_load_seconds, 3),
            })

        if args.json:
            print(json.dumps({
                "results": results,
                "route": route,
                "model_cache_path": model_path,
                "model_load_seconds": round(model_load_seconds, 3),
                "threads": args.threads,
                "note": "Model was loaded once and reused across all input files.",
            }, ensure_ascii=False, indent=2))
        else:
            for item in results:
                if route["backend"] == "pravega_streaming":
                    print("", flush=True)
                else:
                    if len(results) > 1:
                        print(f"\n[{item['file']}]")
                    print(item["transcript"])
                partial_note = (
                    f" | first partial {item['first_partial_ms']:.1f} ms"
                    if item["first_partial_ms"] is not None else ""
                )
                print(
                    f"[{item['backend']} | {item['inference_ms']:.1f} ms"
                    f"{partial_note} | RTF {item['real_time_factor']:.3f}]",
                    file=sys.stderr,
                )
        return 0
    except (FileNotFoundError, ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f"sovereign-asr: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
