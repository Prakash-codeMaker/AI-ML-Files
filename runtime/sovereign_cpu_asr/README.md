# SOVEREIGN CPU ASR — offline four-language runtime

Prebuilt native CPU bundles are provided for **Linux x86_64** and **Windows x64**. Both run without CUDA, an NVIDIA GPU, an API key or a hosted inference service. After extraction and dependency installation, recognition runs locally and offline.

Supported languages (explicitly selected): Assamese (`as`), Bengali (`bn`), Hindi (`hi`) and Odia (`or`).

## Install and run

### Windows x64

1. Download and extract `SOVEREIGN-CPU-ASR-windows-x64.zip`.
2. Install Python 3.10+ and FFmpeg; make sure `python` and `ffmpeg` are on PATH.
3. Open PowerShell in the extracted `sovereign-cpu-asr` folder:

```powershell
python -m pip install -r requirements.txt
python .\run_sov_cpu_asr.py --audio .\sample.wav --language hi
```

### Linux x86_64

1. Download and extract `SOVEREIGN-CPU-ASR-linux-x86_64.zip`.
2. Install Python 3.10+, FFmpeg and the normal runtime libraries:

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-venv ffmpeg
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run_sov_cpu_asr.py --audio sample.wav --language hi
```

Replace `hi` with `as`, `bn` or `or` for Assamese, Bengali or Odia. Language selection is explicit: automatic spoken-language identification is not enabled. `--threads 2` is a good starting point for a low-power laptop; the default is up to four CPU threads. `--beam 4` is the upstream quality-oriented default; `--beam 1` can reduce CPU work at a possible accuracy cost.

The first run expands its selected compressed model pack and VAD asset locally. The Linux and Windows packages are separate native builds; never copy a `.so` between Windows and Linux or use the wrong archive.

## Runtime and weights

This release wraps the pinned upstream TinyASR INT4 C API CPU runtime. Runtime source commit: `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`. Model snapshot: `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. Assamese/Bengali/Odia use the `gu-bn-pa-si-or-as` pack; Hindi uses the separate `hi-mr-ur` pack. The wrapper is only a small ctypes launcher: decoding is done by the native upstream runtime.

The model packs and runtime declare Apache License 2.0; retain `licenses/` and `THIRD_PARTY_NOTICES.md` with any copy. The model card attributes training data to YODAS v3 under CC BY 3.0.

## Measured quality and performance — limited benchmark

In the project's matched 120-clip FLEURS validation comparison (30 clips per language), TinyASR INT4 measured **17.53% macro WER / 5.98% macro CER** with mean CPU latency **0.534 s per clip** (mean real-time factor 0.044). The same comparison measured IndicConformer INT8 CTC at 19.91% / 6.93% and 1.973 s per clip, and Pravega beam at 20.75% / 6.81% and 2.819 s per clip.

This is a small read-speech sample, not evidence of universal superiority. The paired WER confidence interval versus IndicConformer includes zero, and Hindi was a relative weakness (TinyASR 14.67% WER / 9.92% CER versus IndicConformer 13.88% / 6.28%). It does not establish quality on spontaneous conversation, noise, code-switching or every accent. Measure on your target data before deployment.

## Relationship to SOVEREIGN Micro-v0

The scratch-trained SOVEREIGN Micro-v0 Zapformer/TDT student is a separate research track. Its current tiny decode sample has not passed quality gates and is **not** included as a release model. This CPU package uses the upstream pretrained TinyASR weights for the immediately usable on-device recognizer. No SOVEREIGN student checkpoint is promoted or claimed to outperform other models.

## Latest matched native-runtime check — 31 December 2026

A separate 90-clip FLEURS validation run (30 each Assamese, Bengali and Odia) evaluated the pinned upstream INT4 pack with the native TinyASR CPU C API, beam 4 and two CPU threads. It measured 18.83% macro WER, 4.64% macro CER and 0.610 seconds mean latency per clip (real-time factor 0.050). On this exact audio, an exported pretrained INT4 reproduction matched those metrics; pretrained INT8 measured 19.44% macro WER / 4.76% macro CER. These measurements are distinct from the earlier 120-clip four-language result above and should not be combined.

The experimental 64-update SOVEREIGN adaptation is deliberately not packaged here. A paired clip-bootstrap in the Python TDT evaluator was favourable on 90 FLEURS DEV clips for Assamese, Bengali and Odia, but its INT8 and mixed-INT4 exports failed the corresponding native C API check (macro WER approximately 348% and 349%). This unresolved decoder/export/checkpoint mismatch blocks release. The original upstream INT4 pack remains the only validated package in this bundle.

No matched Saaras v4 or Gnani Prisma v3.0 evaluation has been run. This package makes no claim to outperform those systems. FLEURS read-speech results cannot establish conversational, code-switch, telephony or noisy-audio performance.
