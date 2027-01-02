# SOVEREIGN vs Pravega — held-out FLEURS test CPU benchmark

**Date:** 2 January 2027  
**Status:** Benchmark implementation added; hosted execution is triggered by the companion workflow. No new accuracy result is claimed until that workflow completes.

## Why this benchmark

The earlier public hosted smoke run used only 5 clips per language from the FLEURS validation split (35 clips total). That was a portability check, not a defensible comparative evaluation. This track uses the untouched publisher TEST split and a matched multilingual CPU competitor.

The IndicVoices natural-speech workflow remains available but needs a repository HF_TOKEN because its corpus/model access is gated. This new FLEURS path is public and does not require a private token or a paid API.

## Dataset contract

- Dataset: google/fleurs
- Pinned revision: 70bb2e84b976b7e960aa89f1c648e09c59f894dd
- License: CC-BY-4.0; preserve the FLEURS attribution and paper citation.
- Only the publisher `test` split is loaded.
- Languages: Assamese (`as_in`), Bengali (`bn_in`), Odia (`or_in`).
- The official FLEURS card says training speakers differ from dev/test speakers.
- The official test set has been published and Pravega's authors report their own FLEURS test scores. This is therefore a matched public-test reproduction, not a blind hidden evaluation.
- The evaluation code never loads FLEURS `train` or `validation`.

FLEURS sources:
- Dataset card: https://huggingface.co/datasets/google/fleurs
- Paper: https://arxiv.org/abs/2205.12446

## Systems

### SOVEREIGN reference

- Current upstream TinyASR INT4 runtime packs used by SOVEREIGN.
- Native Linux x86_64 CPU C API.
- Beam 4, two CPU threads.
- Explicit language route for each FLEURS configuration.
- No student checkpoint is trained or promoted.

### Pravega Streaming ASR v1

- Publisher: DheeYantra Research Labs.
- Pinned revision: 5c3ef886ca037b9b5d0df62348796ce2dcdca69c.
- 298M inference parameters.
- Supports 32 languages, including Assamese, Bengali and Odia.
- CPU inference is explicitly supported by the model card.
- Evaluate both full-context greedy decoding and full-context beam search with each language's n-gram language model.
- Weights and language models: CC-BY-4.0. Inference code: Apache-2.0. Preserve attribution.
- The model author has previously published FLEURS test results, so this run is a reproduction and comparison, not an independent blind test.

Official references:
- Model card, decoding procedure and per-language FLEURS test scores: https://huggingface.co/dheeyantra/pravega-streaming-asr-v1
- Pinned model revision: https://huggingface.co/dheeyantra/pravega-streaming-asr-v1/commit/5c3ef886ca037b9b5d0df62348796ce2dcdca69c

## Scoring and measurement

- Both models receive the same decoded, mono, 16 kHz float32 waveform for each test utterance.
- WER/CER use one shared normalization: Unicode NFC + casefold; keep letters, numbers and combining marks; remove punctuation/symbols; collapse whitespace.
- Report per-language and macro/micro WER/CER.
- Report model-load time, median/P90 per-clip latency after one warm-up clip per language, real-time factor and process RSS.
- Paired, language-stratified utterance bootstrap (2,000 replicates) compares SOVEREIGN minus Pravega; positive values favour Pravega.
- The current FLEURS feature schema may not expose speaker IDs on every revision. The published train-vs-dev/test speaker separation is used for the split boundary; bootstrap is therefore at utterance level unless explicit speaker IDs are present.
- The report labels model-level peak RSS as process RSS, which also includes Python, decoded test audio and shared libraries; it is not model-only memory.

## Privacy, compute and promotion

- Public dataset/model downloads only; no HF_TOKEN, private corpus, external inference API or paid provider.
- CPU-only hosted benchmark. No GPU is requested.
- Audio, references, hypotheses, file paths, speaker identifiers and per-utterance scores remain in ephemeral runner memory.
- Only aggregate metrics, host/runtime metadata and bootstrap intervals are uploaded.
- No model training, checkpoint promotion, default runtime routing or production baseline change.

## Reproduction

- Script: `experiments/benchmark_sovereign_vs_pravega_fleurs_test.py`
- Contract tests: `experiments/test_sovereign_pravega_fleurs_test.py`
- Workflow: `.github/workflows/sovereign-pravega-fleurs-test-benchmark.yml`

The workflow builds the pinned SOVEREIGN CPU runtime, downloads the pinned Pravega model and only Assamese/Bengali/Odia n-gram language models, runs the complete available FLEURS TEST split, and uploads aggregate JSON only.

## Promotion rule

A result on public read speech is useful comparative evidence, not proof of field performance. Keep SOVEREIGN's production routing unchanged until a larger natural-speech speaker-disjoint test (such as IndicVoices), noisy/telephony evaluation, cross-domain tests and per-language non-regression gates are complete.
