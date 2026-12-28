# SOVEREIGN public CPU real-speech pilot

This is an isolated experimental folder. It does not modify the repository's existing notebook or default branch.

## Experiment
- Dataset: Google FLEURS **validation** split, pinned revision. A seeded uniform reservoir sample is drawn from the entire validation split per language (not simply the first rows); the seed and eligible population counts are recorded.
- Languages: Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu and Urdu.
- Pravega v1: public 297.6M-parameter Zipformer2/RNN-T, both greedy and official 4-hypothesis beam search with per-language 5-gram LM + LODR, full-context CPU decoding, on the exact same recordings. Beam-LM assets are pinned to the model revision and SHA-256 recorded.
- SraVaani 1.5: public third-party Sherpa-ONNX INT8 conversion, eight declared languages. Four model files are SHA-256 checked before inference.
- Outputs: per-clip predictions, WER/CER, per-language and paired bootstrap intervals, median latency/RTF, SraVaani token-confidence diagnostics, separate WER- and CER-oriented out-of-fold routing experiments, and speaker metadata when available.
- Compute: standard GitHub-hosted CPU runner only. No GPU, API key, secret or paid endpoint. Original source audio is not uploaded as an artifact.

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
