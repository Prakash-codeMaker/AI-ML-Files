# SOVEREIGN Fast CPU CLI

A low-dependency local command-line interface for the 12 target languages. It loads one recognizer once and can process multiple files in one process, avoiding repeated model initialization.

## Fast, streaming, balanced and accuracy modes

| Mode | Bengali / Hindi / Kannada / Malayalam / Marathi / Punjabi / Tamil / Telugu | Assamese / Gujarati / Odia / Urdu |
|---|---|---|
| **fast** (default) | SraVaani 1.5 INT8 via Sherpa-ONNX | Pravega greedy |
| **streaming** | Pravega incremental partial text | Pravega incremental partial text |
| **balanced** | Pravega full-context greedy | Pravega full-context greedy |
| **accuracy** | Pravega beam + language-model fusion | Pravega beam + language-model fusion |

The fast policy uses the lower-latency recognizer on languages supported by the public INT8 conversion. This is a speed/character-accuracy trade-off, not a claim of better transcription. In the 240-recording CPU pilot, SraVaani's median inference latency was 1.324 s versus 1.676 s for Pravega greedy. Pooled micro-WER was 24.47% for both, while SraVaani CER was 16.27% versus 10.37% for Pravega. These are small-sample development measurements on FLEURS read speech, not a guarantee on other devices or real-world code-mixed audio.

The 100-clip-per-language matched FLEURS replication gives a clearer accuracy warning for the third-party SraVaani INT8 conversion: on 100 Bengali plus 100 Hindi clips, Pravega beam+LM achieved 17.71% shared macro WER versus 21.59% for SraVaani, with a paired sentence-group 95% interval of 1.93–6.03 pp in Pravega's favour. SraVaani remains a speed-first option only; the result does not evaluate the official gated SraVaani 1.5 checkpoint. See the [replication report](../docs/SOVEREIGN_SRAVAANI_INT8_100_CLIP_REPLICATION_2026-12-29.md).

The streaming mode uses Pravega's incremental API, accepting 320 ms chunks and displaying partial transcripts as they become available. The model card reports a pooled test CER of 13.9% for streaming greedy versus 11.4% for full-context greedy, so streaming prioritizes responsiveness over the best final transcription score. This is the appropriate mode to try for interactive, live-style use; it is not a faster batch-accuracy guarantee.

### Measured CPU trade-offs (FLEURS validation development runs)

On a separate 240-recording matched subset across SraVaani's eight languages, SraVaani INT8 had 0.927 s median latency versus 2.371 s for Pravega beam+LM (about 2.56x faster), but its micro-WER was 24.84% versus 20.19% and micro-CER was 16.33% versus 8.85%. The paired SraVaani-minus-Pravega-beam deltas were +4.65 WER points (95% CI +2.68 to +6.80) and +7.47 CER points (+5.58 to +9.49). This makes fast mode explicitly latency-first.

Across 360 exactly matched recordings for all 12 languages, Pravega beam+LM improved micro-WER from 24.11% (greedy) to 20.21% and micro-CER from 9.82% to 8.42%; paired beam-minus-greedy 95% CIs were [-4.65, -3.20] WER points and [-1.66, -1.13] CER points. Median latency increased from 1.61 s to 2.28 s. These earlier runs used a 30-record sequential sample and clip-level bootstrap, so they are development evidence; the expanded full-validation reservoir sample is being evaluated separately.

## Install

Python 3.11 is recommended. For SraVaani fast mode on its eight supported languages:

    python -m pip install -r sovereign_fast/requirements-sravaani.txt

For all 12 languages with the Pravega fallback and streaming/full-context modes, first install CPU-only PyTorch, then the Pravega dependencies:

    python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
    python -m pip install -r sovereign_fast/requirements-pravega.txt

To use both fast routing and all-language fallback, install both requirements files.

## Run

    python sovereign_fast/transcribe.py recording.wav --language Hindi
    python sovereign_fast/transcribe.py recording.wav --language bn --mode fast
    python sovereign_fast/transcribe.py recording.wav --language Hindi --mode streaming
    python sovereign_fast/transcribe.py recording.wav --language Assamese --mode balanced
    python sovereign_fast/transcribe.py recording.wav --language Urdu --mode accuracy

Transcribe several files while loading the selected model only once:

    python sovereign_fast/transcribe.py a.wav b.wav c.wav --language Hindi --mode fast --json

The CLI reads WAV/FLAC, converts stereo to mono, resamples to 16 kHz, reports preprocessing, model initialization and inference times separately, reports real-time factor, and includes time-to-first-partial for streaming mode. Model downloads are pinned to immutable revisions; the four SraVaani INT8 files are SHA-256 checked.

Use --offline after the models have been cached. Use --threads 2 or --threads 4 to tune CPU use for the target machine.

## Optional low-parameter IndicConformer-120M CPU model

An independent ~120M CTC ONNX checkpoint is available for twelve Indic languages. It is one ~470 MB ONNX file per language, with one language model loaded at a time. It runs on CPU and is licensed CC BY 4.0; preserve attribution.

Install the optional dependencies:

    python -m pip install -r sovereign_fast/requirements-base.txt
    python -m pip install -r sovereign_fast/requirements-indicconformer-120m.txt

Example:

    python sovereign_fast/transcribe.py recording.wav --language Hindi --mode indicconformer-120m

Supports Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu and Urdu. The model is pinned to revision `16f1697d0631c9bb88e371fca24577efe0aa8617` and loads only the requested language. Its matched FLEURS accuracy/latency comparison is still running; do not treat its smaller size as evidence of better quality. See [120M CPU candidate report](../docs/SOVEREIGN_INDICCONFORMER_120M_CPU_CANDIDATE_2026-12-29.md).

## Evidence-based IndicContextEval preview route

For an explicit preview based on the speaker-clustered IndicContextEval evaluation, run:

    python sovereign_fast/transcribe.py recording.wav --language Bengali --mode indiccontext-preview
    python sovereign_fast/transcribe.py recording.wav --language Hindi --mode indiccontext-preview
    python sovereign_fast/transcribe.py recording.wav --language Odia --mode indiccontext-preview
    python sovereign_fast/transcribe.py recording.wav --language Assamese --mode indiccontext-preview

This experimental route chooses IndicConformer-600M RNNT for Bengali and Hindi, where the paired speaker-cluster bootstrap improved over Pravega; it keeps Pravega beam+LM for Odia and Assamese because the new contextual dataset did not cover Assamese and the Odia point estimate did not improve. This is a **preview**, not the default route, and requires the optional IndicConformer dependencies for Bengali/Hindi. The 95% interval for the overall three-language RNNT improvement was +0.42 to +2.08 WER points. Full details: [speaker-clustered report](../docs/SOVEREIGN_INDICCONTEXTEVAL_SPEAKER_CLUSTERED_RESULTS_2026-12-29.md).

## Explicit IndicConformer CPU modes (four measured languages)

An optional public INT8 ONNX export of IndicConformer-600M can be selected explicitly for Assamese, Bengali, Hindi and Odia. Its encoder is dynamic INT8; its CTC/RNNT decoder heads are FP32. The runtime pins the model revision, verifies required per-language assets, selects only ONNX Runtime CPUExecutionProvider, and forces the TorchScript preprocessor to CPU.

Install the optional dependencies after the base CPU CLI dependencies:

    python -m pip install -r sovereign_fast/requirements-base.txt
    python -m pip install -r sovereign_fast/requirements-indicconformer.txt

Run a file with the CTC head (fastest observed head):

    python sovereign_fast/transcribe.py recording.wav --language Assamese --mode indicconformer-ctc

Run with the RNNT head (better Odia point estimate in the current pilot):

    python sovereign_fast/transcribe.py recording.wav --language Odia --mode indicconformer-rnnt

Both modes support only Assamese, Bengali, Hindi and Odia. They are explicit experiments; \`--mode fast\` and all existing default routing are unchanged. Use \`--offline\` after the pinned assets have been downloaded and cached.

On the 120-clip FLEURS validation CPU screen, the CTC head achieved 19.53% macro WER / 6.78% macro CER at mean RTF 0.081 and p50 latency 0.93 s. The RNNT head achieved 18.54% macro WER / 6.87% macro CER at mean RTF 0.121 and p50 latency 1.37 s. Pravega beam+LM scored 20.75% macro WER / 6.81% macro CER at mean RTF 0.232 and p50 latency 2.66 s. Both paired macro-WER confidence intervals crossed zero, so these are promising CPU Pareto candidates, not statistically decisive accuracy wins. See [full benchmark evidence](../docs/SOVEREIGN_INDICCONFORMER_INT8_CPU_RESULTS_2026-12-29.md).

## Smaller per-language IndicConformer-120M CPU mode

The repository now includes an experimental CTC-only per-language ONNX backend for 12 Indic languages, including Assamese, Bengali, Hindi and Odia. It uses the pinned public model revision `16f1697d0631c9bb88e371fca24577efe0aa8617`, CC BY 4.0 attribution, the documented NeMo-compatible 80-bin log-mel frontend, and CPUExecutionProvider only.

Each language has its own ONNX file (about 470–493 MB per language). The runtime downloads and loads only the requested language model, reuses it across files in the same batch, and releases the session when switching to another language. The export is float32; do not describe it as INT8.

Install the optional backend:

    python -m pip install -r sovereign_fast/requirements-base.txt
    python -m pip install -r sovereign_fast/requirements-indicconformer-120m.txt

Run an explicit Assamese or Odia transcription:

    python sovereign_fast/transcribe.py recording.wav --language Assamese --mode indicconformer-120m
    python sovereign_fast/transcribe.py recording.wav --language Odia --mode indicconformer-120m

Use `--offline` after the requested language's ONNX and vocabulary files have been cached. This mode is experimental and is excluded from default routing until its matched WER, memory, cold-start and CPU-latency results are available. See the model registry entry `indicconformer-120m-ctc-onnx-per-language`.

## Per-language IndicConformer-120M CTC ONNX CPU candidate

SOVEREIGN now has an experimental option for a smaller per-language IndicConformer CTC model. It supports 12 Indic languages, including Assamese, Bengali, Hindi and Odia. The implementation uses the public model revision `16f1697d0631c9bb88e371fca24577efe0aa8617`, loads one language's ONNX model (~470–493 MB) and vocabulary lazily, releases the previous session on language changes, and forces CPUExecutionProvider. The export is float32 and licensed CC BY 4.0; preserve AI4Bharat attribution.

Install:

    python -m pip install -r sovereign_fast/requirements-base.txt
    python -m pip install -r sovereign_fast/requirements-indicconformer-120m.txt

Transcribe:

    python sovereign_fast/transcribe.py recording.wav --language Assamese --mode indicconformer-120m
    python sovereign_fast/transcribe.py recording.wav --language Odia --mode indicconformer-120m

This remains an explicit research mode. The normal `--mode fast` route is unchanged. Accuracy, peak RSS, cold-start and real CPU speed versus the 600M CTC/RNNT alternatives are still awaiting the matched benchmark.

## Known limits

- SraVaani's public ONNX conversion auto-detects language but is only used for the eight languages listed above. It can be substantially faster than Pravega beam+LM on the tested runner, but with a large CER/WER penalty.
- Pravega is language-conditioned: pass the spoken language correctly. Heavily code-mixed speech should be tested with Pravega greedy rather than assuming that a monolingual language-model decoder will help.
- Accuracy mode may take longer; it uses full-context decoding and is not a streaming decoder.
- Streaming mode prints evolving partial text while processing a file. Its final accuracy is lower than the full-context version in the model card's pooled test results.
- The CLI is a local batch/file interface with incremental progress for files, not a live microphone or production server.
- Benchmark numbers depend on CPU, thread count, audio length, model-cache state and filesystem.
- Whisper Tiny CTranslate2 INT8 was tested on 90 matched FLEURS clips (30 each in Assamese, Gujarati and Urdu). It was about 1.53× faster than Pravega greedy, but micro-WER was 125.01% vs 23.02% and micro-CER was 125.84% vs 8.60%; it is rejected for routing. Whisper Base INT8 (145 MB model file) is being evaluated on the same sample; neither Whisper candidate declares Odia support.
- For Odia, an Odia-specific 197 MB IndicConformer CTC ONNX model with dynamic INT8 MatMul/Gemm quantization has been located. The publisher reports 19.7% WER / 5.5% CER and 364 ms/clip on 8 CPU threads over its first 30 FLEURS dev clips. This is a candidate, not yet a SOVEREIGN benchmark result; our full-validation reservoir comparison against Pravega is pending. Model: https://huggingface.co/sachinmallick/openflow-odia-asr-int8.
- No model weights, source audio, paid API or paid GPU service are included.
