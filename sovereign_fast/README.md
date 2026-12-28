# SOVEREIGN Fast CPU CLI

A low-dependency local command-line interface for the 12 target languages. It loads one recognizer once and can process multiple files in one process, avoiding repeated model initialization.

## Fast, balanced and accuracy modes

| Mode | Bengali / Hindi / Kannada / Malayalam / Marathi / Punjabi / Tamil / Telugu | Assamese / Gujarati / Odia / Urdu |
|---|---|---|
| \`fast\` (default) | SraVaani 1.5 INT8 via Sherpa-ONNX | Pravega greedy |
| \`balanced\` | Pravega greedy | Pravega greedy |
| \`accuracy\` | Pravega beam + language-model fusion | Pravega beam + language-model fusion |

The fast policy uses the lower-latency recognizer on languages supported by the public INT8 conversion. This is a speed/character-accuracy trade-off, not a claim of better transcription. In the 240-recording CPU pilot, SraVaani's median inference latency was 1.324 s versus 1.676 s for Pravega greedy. Pooled micro-WER was 24.47% for both, while SraVaani CER was 16.27% versus 10.37% for Pravega. These are small-sample development measurements on FLEURS read speech, not a guarantee on other devices or real-world code-mixed audio.

## Install

Python 3.11 is recommended. For SraVaani fast mode on its eight supported languages:

\`\`\`bash
python -m pip install -r sovereign_fast/requirements-sravaani.txt
\`\`\`

For all 12 languages with the Pravega fallback, first install CPU-only PyTorch, then the Pravega dependencies:

\`\`\`bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
python -m pip install -r sovereign_fast/requirements-pravega.txt
\`\`\`

To use both fast routing and all-language fallback, install both requirements files.

## Run

\`\`\`bash
python sovereign_fast/transcribe.py recording.wav --language Hindi
python sovereign_fast/transcribe.py recording.wav --language bn --mode fast
python sovereign_fast/transcribe.py recording.wav --language Assamese --mode balanced
python sovereign_fast/transcribe.py recording.wav --language Urdu --mode accuracy
\`\`\`

Transcribe several files while loading the selected model only once:

\`\`\`bash
python sovereign_fast/transcribe.py a.wav b.wav c.wav --language Hindi --mode fast --json
\`\`\`

The CLI reads WAV/FLAC, converts stereo to mono, resamples to 16 kHz, reports preprocessing, model initialization and inference times separately, and reports real-time factor. Model downloads are pinned to immutable revisions; the four SraVaani INT8 files are SHA-256 checked.

Use \`--offline\` after the models have been cached. Use \`--threads 2\` or \`--threads 4\` to tune CPU use for the target machine.

## Known limits

- SraVaani's public ONNX conversion auto-detects language but is only used for the eight languages listed above.
- Pravega is language-conditioned: pass the spoken language correctly. Heavily code-mixed speech should be tested with Pravega greedy rather than assuming that a monolingual language-model decoder will help.
- \`accuracy\` may take longer; it is not a streaming decoder.
- The CLI is a local batch/file interface, not a live microphone or production server.
- Benchmark numbers depend on CPU, thread count, audio length, model-cache state and filesystem.
- No model weights, source audio, paid API or paid GPU service are included.
