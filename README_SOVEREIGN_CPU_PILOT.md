# SOVEREIGN public CPU real-speech pilot

This is an isolated experimental project branch. It does not modify the repository's existing notebook or default branch.

## End-user CPU CLI

See [the SOVEREIGN Fast CLI](sovereign_fast/README.md) for installation and commands.

The default `fast` route now uses a quantized CPU model for all 12 target languages:

| Languages | Fast backend |
|---|---|
| Bengali, Hindi, Kannada, Malayalam, Marathi, Punjabi, Tamil, Telugu | SraVaani 1.5 INT8 Sherpa-ONNX |
| Assamese, Gujarati, Urdu | Broad IndicConformer CTC INT8 Sherpa-ONNX |
| Odia | Odia-specific IndicConformer CTC INT8 ONNX Runtime |

Other profiles remain separately available: `streaming` (Pravega incremental partials), `balanced` (Pravega full-context greedy) and `accuracy` (Pravega beam+LM). Models are loaded once and reused across several audio files. Audio is converted to mono 16 kHz; preprocessing, model-load, inference and real-time factor are reported separately.

A real-audio CLI integration run produced non-empty transcripts on four FLEURS clips:
- Assamese IndicConformer: 8.52 s audio, 289 ms inference, RTF 0.034.
- Gujarati IndicConformer: 11.88 s, 416 ms, RTF 0.035.
- Urdu IndicConformer: 9.42 s, 314 ms, RTF 0.033.
- Odia specialist INT8: 10.08 s, 348 ms, RTF 0.035.
These are single-recording CPU smoke tests, not general hardware guarantees. [Integration workflow](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52371717416).

## Real-speech evaluation

- Dataset: Google FLEURS **validation** split, pinned revision. Samples use deterministic uniform reservoir sampling over each full validation stream, not the first N rows.
- Target coverage: Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu and Urdu.
- Pravega v1: greedy and official 4-hypothesis beam search with per-language 5-gram LM + LODR, full-context CPU decoding.
- SraVaani 1.5: public third-party Sherpa-ONNX INT8 conversion, eight languages.
- Broad IndicConformer: per-language INT8 ONNX CTC files with a shared tokenizer; public repository Apache-2.0, upstream AI4Bharat model MIT.
- Odia specialist: AI4Bharat IndicConformer CTC INT8 ONNX; model card declares CC-BY-4.0.
- All model revisions and the required model/token files are pinned and SHA-256 checked.
- Compute: standard GitHub-hosted CPU runners only. No paid GPU, commercial API, metered service or paid compute.
- Original speech recordings and model weights are not committed or uploaded as artifacts.

## Current benchmark evidence

### Pravega decoder comparison — 360 full-validation reservoir clips

Run 10 used 30 uniformly reservoir-sampled clips per language across all 12 target languages:
- Pravega greedy: **25.45% micro-WER / 9.92% micro-CER**, median latency 1.784 s.
- Pravega beam+LM: **22.07% / 8.75%**, median latency 2.461 s.
- On the eight shared languages (240 exact waveform matches), beam+LM was **22.77% WER / 9.37% CER** vs greedy **26.95% / 10.70%**.
- Beam+LM minus greedy paired clip-bootstrap 95% CIs: -4.19 WER points ([-5.08, -3.31]) and -1.32 CER points ([-1.62, -1.03]).

The beam decoder improved transcription quality but is slower. Pravega's model card states its beam-LM fusion weights were tuned on FLEURS validation, so these are development scores—not independent final estimates.

### SraVaani INT8 — eight shared languages

On the same 240 matched FLEURS recordings:
- SraVaani INT8: **27.16% WER / 18.10% CER**, median latency 0.949 s.
- Pravega beam+LM: **22.77% / 9.37%**, median latency 2.628 s.
- SraVaani was about 2.77× faster on that runner, but substantially worse on both WER and CER. It remains an explicit latency-first fast option, not a quality-equivalent replacement.

### Broad IndicConformer INT8 — Assamese, Gujarati and Urdu

On 90 FLEURS validation recordings, 30 per language, exactly matched against Pravega:
- IndicConformer INT8: **19.66% WER / 6.45% CER**, median latency 0.210 s.
- Pravega greedy: 23.02% / 8.60%, median 0.606 s.
- Pravega beam+LM: 20.87% / 7.77%, median 1.035 s.
- IndicConformer was about 2.9× faster than greedy. Candidate-minus-greedy paired 95% CIs: -3.36 WER points ([-5.33, -1.50]); -2.15 CER points ([-2.98, -1.40]).
- Candidate-minus-beam CER delta: -1.32 points ([-2.03, -0.60]); WER delta -1.21 points ([-2.98, +0.61], includes zero).

### Odia-specific INT8

On 30 exact FLEURS Odia waveform matches in the broad-vs-specialist head-to-head:
- Odia specialist: **18.20% WER / 5.70% CER**, median latency 0.345 s.
- Pravega greedy: 22.06% / 8.20%, median 1.474 s.
- Pravega beam+LM: 20.77% / 7.09%, median 2.014 s.
- Broad shared IndicConformer Odia model: 23.90% / 11.30%, median 0.325 s.
- Specialist-minus-Pravega-greedy paired 95% CIs: -3.86 WER points ([-6.69, -1.22]) and -2.50 CER points ([-3.62, -1.46]).
- Specialist-versus-broad confidence intervals included zero; the small sample does not prove which INT8 model is better. The Odia specialist is selected for fast mode because it improves on Pravega greedy in the paired sample while remaining substantially faster.

[Odia comparison workflow and metrics artifact](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52371220470).

### Rejected and active candidates

- Whisper Tiny INT8 on 90 Assamese/Gujarati/Urdu clips: 125.01% WER / 125.84% CER; rejected despite lower latency.
- Whisper Base INT8: 91.87% / 95.51%; rejected.
- An additional exact-matched 240-recording experiment is running for broad IndicConformer INT8 versus SraVaani and Pravega on Bengali, Hindi, Kannada, Malayalam, Marathi, Punjabi, Tamil and Telugu. The SraVaani fast routes will only be changed after the paired results are reviewed.

## Important evaluation limits

This is a development validation project, not a final leaderboard. The pinned FLEURS validation revision exposes no speaker IDs; bootstrap intervals and router cross-validation are clip-level, stratified within language—not speaker-disjoint. FLEURS is read speech, and these experiments do not establish robustness to spontaneous, noisy, telephone or code-switched speech.

FLEURS test remains untouched. A frozen final evaluation on an independent speaker-disjoint test set is still required. Do not claim superiority over Sarvam or Gemini from these experiments.

## Attributions and licences

- FLEURS: CC-BY-4.0.
- Pravega weights and language models: CC-BY-4.0; inference code: Apache-2.0.
- SraVaani third-party Sherpa-ONNX conversion: MIT as declared by publisher.
- Broad IndicConformer export repository: Apache-2.0; upstream AI4Bharat model: MIT.
- Odia specialist export: CC-BY-4.0 as declared by publisher.
- No model weights or source audio are committed to this repository.
