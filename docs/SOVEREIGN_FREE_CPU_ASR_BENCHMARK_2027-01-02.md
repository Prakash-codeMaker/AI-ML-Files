# SOVEREIGN — free CPU Indic ASR competitor benchmark

**Date:** 2 January 2027  
**Workflow:** [#53249924669](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53249924669)  
**Artifact:** `18446861648` — aggregate JSON and validation manifest summary  
**Branch:** `sovereign-tinyasr-student-distill-2026-12-30`  
**Status:** Completed diagnostic. No paid APIs, no Gemini calls, no Saaras calls.

## Executive result

On this matched 90-clip FLEURS read-speech diagnostic, neither Hima-ASR Q4 nor IndicConformer-120M demonstrated a statistically reliable macro WER or CER improvement over SOVEREIGN's pinned upstream TinyASR INT4 baseline. SOVEREIGN was fastest in the measured CPU runner. Hima had a promising Odia WER result; IndicConformer had results close to the baseline overall. Both deserve further investigation, but neither should replace the current baseline on this evidence.

## Dataset and reproducibility

- Dataset: Google FLEURS `validation` split only.
- Languages: Assamese (`as`), Bengali (`bn`), Odia (`or`).
- Sample: 30 clips per language, 90 total.
- Manifest SHA-256: `f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d`.
- Total evaluated audio duration: 1,094.58 seconds (18.243 minutes).
- Publisher TEST split was not accessed.
- Audio bytes were paired by SHA-256; scoring used the same Unicode NFC + casefold normalizer and WER/CER implementation.
- Paired bootstrap: 2,000 resamples, stratified within language and paired by audio SHA-256; resampling unit was utterance, not speaker.
- All models ran on CPU with two threads in GitHub-hosted CI. These timings are CI-runner measurements, not a general laptop guarantee.

## Overall results

Lower is better.

| System | Macro WER | Macro CER | Micro WER | Micro CER | Mean latency / clip | RTF |
|---|---:|---:|---:|---:|---:|---:|
| SOVEREIGN upstream TinyASR INT4 | 18.826% | **4.640%** | 18.901% | 4.658% | **0.476 s** | **0.0391** |
| Hima-ASR Q4 ONNX | **18.154%** | 4.638% | **18.252%** | 4.649% | 1.687 s | 0.1387 |
| IndicConformer-120M CTC ONNX | 18.714% | 4.815% | 18.783% | 4.842% | 0.585 s | 0.0481 |

SOVEREIGN inference was approximately 3.54x faster than Hima-ASR and 1.23x faster than IndicConformer in this runner. Model load is excluded from per-clip latency; SOVEREIGN's measured pack load was 0.214 s, Hima's was 1.942 s, and IndicConformer loaded a separate model per language (about 4.59–8.29 s in this run).

## Per-language results

WER / CER:

| Language | SOVEREIGN INT4 | Hima-ASR Q4 | IndicConformer-120M |
|---|---:|---:|---:|
| Assamese | 18.750% / 4.471% | 20.777% / 5.333% | 19.088% / 4.902% |
| Bengali | **15.660% / 4.193%** | 15.472% / **4.222%** | 16.038% / 4.074% |
| Odia | 22.067% / 5.258% | **18.214% / 4.359%** | 21.016% / 5.469% |

Hima's Odia result is worth studying, but its aggregate macro confidence interval does not establish a reliable win. Do not infer an all-language superiority from one 30-clip Odia slice.

## Paired comparisons against SOVEREIGN

Candidate-minus-SOVEREIGN deltas; negative means the candidate has lower error.

| Candidate | Macro WER delta | Paired 95% CI | Macro CER delta | Paired 95% CI |
|---|---:|---:|---:|---:|
| Hima-ASR Q4 | -0.681 pp | [-2.542, +1.289] pp | +0.001 pp | [-0.816, +0.835] pp |
| IndicConformer-120M | -0.096 pp | [-1.868, +1.732] pp | +0.183 pp | [-0.656, +1.134] pp |

Both candidates' paired intervals cross zero for both metrics. This run therefore does **not** establish a statistically reliable global macro WER or CER improvement over SOVEREIGN.

## Model provenance and license boundaries

### SOVEREIGN baseline
- Model: pinned upstream TinyASR INT4; no SOVEREIGN-trained checkpoint was promoted.
- Decoder: native C API, beam 4, two CPU threads.
- The separately trained SOVEREIGN Micro student remains excluded from the release.

### Hima-ASR Q4
- Repository: `Prahaladha/hima-asr-ONNX`
- Revision: `18fa854f8ecaf2f48fe7416035643f86da3834d8`
- Quantization: Q4 encoder + INT8 decoder; greedy decoding; explicit language code.
- Publisher notice describes Apache-2.0 components plus Gemma Terms of Use for the derived text decoder. Used inference-only here; do not bundle or redistribute its model assets as part of SOVEREIGN.

### IndicConformer-120M
- Repository: `sulabhkatiyar/indicconformer-120m-onnx`
- Revision: `16f1697d0631c9bb88e371fca24577efe0aa8617`
- Architecture: per-language 120M-class CTC encoder; greedy CTC decoding; ONNX Runtime CPUExecutionProvider only.
- Each of the evaluated per-language model files was 493,060,285 bytes (~470 MiB).
- License provenance remains unresolved: current Hub metadata reports MIT while earlier provenance notes report CC-BY-4.0. Used inference-only; do not use these weights for student training, pseudo-label generation or distribution until licensing is reconciled.

## Providers skipped and spend

| Provider | Status | Reason / spend |
|---|---|---|
| Gemini Transcribe 1 Free tier | Skipped | No Free-tier API key configured; no request sent; $0 |
| Sarvam Saaras v4 | Skipped | Paid route deliberately disabled; ₹0 |
| SraVaani 1.5 | Skipped | Gated model access token not configured |
| Hima-ASR Q4 | Completed | Local CPU inference |
| IndicConformer-120M | Completed | Local CPU inference |

No paid service was called. The benchmark's Gemini Free-tier route remains optional and requires a private `GEMINI_API_KEY` from an AI Studio project with no billing account attached, plus a manual no-billing confirmation. Only public FLEURS audio is approved for that route because Google states Free-tier content may be used to improve its products.

## Decision

1. Keep SOVEREIGN's pinned TinyASR INT4 runtime as the preview baseline. No challenger is promoted.
2. Use Hima's Odia result as a research lead only. Confirm on a larger, speaker-disjoint Odia natural-speech set before any routing decision.
3. Use IndicConformer as a CPU comparison candidate, not a training source, until its license provenance is reconciled.
4. Extend evaluation to Gujarati, Marathi and Punjabi before advertising quality evidence for all seven exposed languages.
5. Add a real speaker-disjoint natural-speech benchmark and critical-entity review. FLEURS read speech does not validate spontaneous conversation, telephony, code-switching or noisy environments.
6. Direct Gemini Transcribe 1 comparison remains unrun. It must use the Gemini Developer API Free tier only, not Vertex or paid billing.

**Promotion eligible:** No. **Model promotion / production routing changes:** None.
