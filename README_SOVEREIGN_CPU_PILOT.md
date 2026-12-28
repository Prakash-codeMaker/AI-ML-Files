# SOVEREIGN public CPU real-speech pilot

This is an isolated experimental folder. It does not modify the repository's existing notebook or default branch.

## Experiment
- Dataset: Google FLEURS **validation** split, pinned revision, 30 real recordings per language for the development comparison.
- Languages: Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu and Urdu.
- Pravega v1: public 297.6M-parameter Zipformer2/RNN-T, greedy full-context CPU decoding, all 12 languages.
- SraVaani 1.5: public third-party Sherpa-ONNX INT8 conversion, eight declared languages. Four model files are SHA-256 checked before inference.
- Compute: standard GitHub-hosted CPU runner only. No GPU, API key, secret or paid endpoint.
- Outputs: per-clip predictions, WER/CER, stratified clip-bootstrap intervals and paired deltas, median latency and real-time factor. Original audio is not uploaded as an artifact.

## Important limits
This is a development validation experiment, not a final leaderboard. FLEURS test is never read. FLEURS rows do not expose speaker IDs here, so confidence intervals resample clips stratified by language, not speakers. Pravega is language-conditioned; SraVaani performs automatic language detection. The coverage difference is disclosed. Do not claim superiority over Sarvam or Gemini based on this experiment.

## Attributions and licences
- FLEURS: CC-BY-4.0.
- Pravega weights: CC-BY-4.0; inference code: Apache-2.0.
- SraVaani source model and the third-party Sherpa-ONNX conversion: MIT as declared by the model publisher.
- No model weights or source audio are committed to this repository.

The workflow produces a seven-day Actions artifact containing metrics, predictions and an execution report.
