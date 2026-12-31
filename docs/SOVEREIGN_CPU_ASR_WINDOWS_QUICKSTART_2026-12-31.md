# SOVEREIGN CPU ASR — Windows x64 quick start

This is the Windows x64 CPU build. It does not need CUDA or an NVIDIA GPU. It supports explicitly selected Assamese (as), Bengali (bn), Hindi (hi) and Odia (or).

## Install

1. Download and extract \`sovereign-cpu-asr-windows-x64.zip\`.
2. Install Python 3.10+ and FFmpeg; ensure both \`python\` and \`ffmpeg\` are in PATH.
3. In PowerShell, open the extracted \`sovereign-cpu-asr\` folder and run:

\`\`\`powershell
python -m pip install -r requirements.txt
python .\\run_sov_cpu_asr.py --audio .\\sample.wav --language hi
\`\`\`

Replace \`hi\` with \`as\`, \`bn\` or \`or\` for Assamese, Bengali or Odia. Language is explicit; this build does not automatically identify the language. \`--threads 2\` is a good starting point for a low-power laptop. \`--beam 4\` is the upstream quality-oriented default; \`--beam 1\` may use less CPU at some accuracy cost.

The first run expands the compressed model pack and Silero VAD weights locally; subsequent runs reuse the unpacked files. Recognition runs offline after extraction.

## Evidence boundary

This bundle contains the pinned upstream TinyASR INT4 model packs and C API runtime. It is not the scratch-trained SOVEREIGN Micro-v0 student. The project's earlier 120-clip FLEURS comparison measured TinyASR at 17.53% macro WER / 5.98% macro CER, but the sample is small and Hindi was a relative weakness. Do not interpret this as a universal ranking or guarantee for conversational/noisy speech.

See \`README.md\` and \`THIRD_PARTY_NOTICES.md\` for full model/runtime details and licenses.
