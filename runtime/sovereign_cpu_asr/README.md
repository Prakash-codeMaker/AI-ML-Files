# SOVEREIGN CPU ASR — offline four-language runtime

The validated prebuilt CPU bundle is Linux x86_64. A Windows x64 build is being tested separately and is not yet a release. It recognises Assamese (as), Bengali (bn), Hindi (hi) and Odia (or) on-device. No CUDA, GPU, API key, login or network access is needed after the bundle has been downloaded and extracted.

## Quick start

Requirements: Linux x86_64, Python 3.10+, FFmpeg, and about 200 MB free disk space for extracted files and first-run model expansion.

\`\`\`bash
python -m pip install -r requirements.txt
python run_sov_cpu_asr.py --audio sample.wav --language hi
\`\`\`

Language codes: as = Assamese, bn = Bengali, hi = Hindi, or = Odia. The language is supplied explicitly; automatic spoken-language identification is not enabled. Use --threads 2 on a low-power CPU or --threads 4 on a typical laptop. Beam 4 is the upstream full-context default; beam 1 can reduce CPU work at a possible accuracy cost.

The first run expands the compressed model pack and VAD file into models/. Later runs reuse those files. Recognition does not call a hosted service.

## What this is

The bundle uses pinned upstream TinyASR INT4 model packs and its native Rust/C API CPU runtime. Assamese, Bengali and Odia use the gu-bn-pa-si-or-as pack; Hindi uses the separate hi-mr-ur pack. These are pre-trained upstream weights, not the newly trained SOVEREIGN Micro-v0 student.

## Measured evidence and limitations

On the project's matched 120-clip FLEURS validation comparison (30 clips per language), TinyASR INT4 measured 17.53% macro WER / 5.98% macro CER. The same comparison measured IndicConformer INT8 CTC at 19.91% / 6.93%, and Pravega beam at 20.75% / 6.81%. The paired WER uncertainty interval against IndicConformer included zero, and TinyASR was weaker on the Hindi slice. This is a small read-speech benchmark, not proof of superiority on every dataset, accent, noisy environment or conversational setting.

The SOVEREIGN Micro-v0 scratch TDT student is a separate research track. Its current 8-step CPU checkpoint is an engineering smoke only and has not passed native decoding or WER/CER quality gates. Do not substitute it for this working pretrained CPU recognizer.

## Files

- lib/libsovereign_tinyasr.so — pinned native CPU runtime and SOVEREIGN C bridge.
- models/*.tzf.gz, models/silero_vad.onnx.gz — compressed INT4 packs and VAD.
- sovereign_fast/tinyasr_capi.py — Python binding.
- run_sov_cpu_asr.py — offline launcher.
- THIRD_PARTY_NOTICES.md and licenses/ — upstream licences and attribution.

## Platform scope

The current archive contains an ELF shared library for Linux x86_64. Do not try to load this library on Windows. A Windows DLL will be listed separately only after its native build and load test pass. macOS and ARM binaries are not included.
