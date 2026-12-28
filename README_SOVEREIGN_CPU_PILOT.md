# SOVEREIGN public CPU real-speech pilot

This is an isolated experimental folder. It does not modify the repository's existing notebook or default branch.

## Experiment
- Dataset: Google FLEURS **validation** split, pinned revision. A seeded uniform reservoir sample is drawn from the entire validation split per language (not simply the first rows); the seed and eligible population counts are recorded.
- Languages: Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu and Urdu.
- Pravega v1: public 297.6M-parameter Zipformer2/RNN-T, both greedy and official 4-hypothesis beam search with per-language 5-gram LM + LODR, full-context CPU decoding, on the exact same recordings. Beam-LM assets are pinned to the model revision and SHA-256 recorded.
- SraVaani 1.5: public third-party Sherpa-ONNX INT8 conversion, eight declared languages. Four model files are SHA-256 checked before inference.
- Outputs: per-clip predictions, WER/CER, per-language and paired bootstrap intervals, median latency/RTF, SraVaani token-confidence diagnostics, separate WER- and CER-oriented out-of-fold routing experiments, and speaker metadata when available.
- Compute: standard GitHub-hosted CPU runner only. No GPU, API key, secret or paid endpoint. Original source audio is not uploaded as an artifact.
- A 90-clip CTranslate2 Whisper Tiny INT8 experiment completed for Assamese, Gujarati and Urdu. It was about 1.53× faster but micro-WER/CER were 125.01%/125.84%, compared with Pravega's 23.02%/8.60%; therefore Tiny was rejected. A 145 MB Whisper Base INT8 checkpoint is being tested on the same recordings. Neither Whisper candidate declares Odia support.
- A separate Odia-specialist option has been identified: a 197 MB ONNX IndicConformer CTC model with dynamic INT8 quantization. The publisher reports 19.7% WER / 5.5% CER and 364 ms per clip on 8 CPU threads using 30 FLEURS dev recordings; SOVEREIGN is now benchmarking it on a seeded full-validation sample against Pravega before any routing change.

## Measured decoder trade-off

On 360 exact waveform-hash matched recordings, Pravega beam+LM compared with Pravega greedy produced micro-WER 20.21% versus 24.11% and micro-CER 8.42% versus 9.82%. Paired clip-bootstrap 95% CIs for beam minus greedy were [-4.65, -3.20] WER points and [-1.66, -1.13] CER points. Median latency rose from 1.61 s to 2.28 s. On 240 shared-language recordings, SraVaani INT8 was faster than Pravega beam+LM (0.927 s versus 2.371 s median latency) but had worse micro-WER (24.84% versus 20.19%) and CER (16.33% versus 8.85%). These are development results from the earlier fixed 30-clip sample, not independent final scores. The beam+LM validation score is also not independent because its fusion weights were tuned on validation.

## Important limits
This is a development validation experiment, not a final leaderboard. FLEURS test remains untouched. Pravega's model card states its beam-LM fusion weights were tuned on the FLEURS validation set; therefore beam+LM results on this split are development evidence, not an independent final estimate. A frozen evaluation on untouched test data is still required.
Bootstrap intervals resample speaker clusters within language when the pinned data supplies speaker IDs, and otherwise resample clips. Router cross-validation holds speakers out between folds when IDs are available, with an explicit clip-level fallback otherwise.
Pravega is language-conditioned; SraVaani performs automatic language detection and supports eight languages in this public INT8 conversion. Use Pravega greedy for heavily code-mixed speech because its monolingual language models can hurt code-mixed transcription. The coverage difference is disclosed. Do not claim superiority over Sarvam or Gemini based on this experiment.

## Attributions and licences
- FLEURS: CC-BY-4.0.
- Pravega weights and language models: CC-BY-4.0; inference code: Apache-2.0.
- SraVaani source model and the third-party Sherpa-ONNX conversion: MIT as declared by the model publisher.
- No model weights or source audio are committed to this repository.

The workflow produces a seven-day Actions artifact containing metrics, predictions, OOF router assignments and an execution report.

## End-user CPU CLI

For local WAV/FLAC transcription with explicit latency/fidelity choices, see [the SOVEREIGN Fast CLI](sovereign_fast/README.md). Its default `fast` mode uses SraVaani INT8 on the eight supported languages and Pravega greedy on the remaining four; `balanced` uses Pravega greedy and `accuracy` uses Pravega beam+LM. The CLI loads one model once for multiple files and reports inference latency separately from model initialization.

The observed speed/accuracy trade-off is documented in the CLI guide. The fast mode is a deliberate latency-first option, not a claim of superior CER. The WER-only learned router remains experimental because its initial out-of-fold result improved WER but worsened CER.
