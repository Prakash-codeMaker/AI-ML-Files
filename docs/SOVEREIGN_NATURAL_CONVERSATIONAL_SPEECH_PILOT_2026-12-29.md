# SOVEREIGN — Natural Indic conversational speech CPU pilot

**Completed:** 29 December 2026  
**Workflow:** [GitHub Actions run 52521591730](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52521591730)  
**Artifact:** `sovereign-eqourse-natural-indic-speech-pilot` (metrics and private-safe manifest only; no source audio or hypotheses).

## Dataset and limits

- Dataset: `eQOURSE/multilingual-speech`
- Metadata revision: `68de945ebf85bf150419a895a3ee9653d9372020`
- Audio revision: `ce601c80f7061172080ebebe4713697c563cf2d1`
- Declared license: CC-BY-4.0
- No declared train/DEV/TEST split in the release.
- 41 usable segments across four languages: Assamese 9, Bengali 11, Hindi 12, Odia 9.
- **Only one source conversation recording per language.** The 41 segments are not 41 independent recordings or 41 independent speakers. The two diarisation speaker groups per recording are not sufficient for a meaningful generalisation interval.
- One Hindi metadata row was invalid and skipped. No duration mismatches were found.
- Audio was decoded and resampled from 44.1/48 kHz mono/stereo to 16 kHz mono as required.
- The benchmark artifact deliberately excludes raw speaker IDs, demographics, source transcripts, audio and ASR hypotheses.

This is a genuine natural/conversational speech *screen*, but it is still tiny and highly clustered. Do not report confidence intervals, speaker-disjoint claims, population-level quality, or a product accuracy guarantee from it.

## Systems

All systems used pinned revisions and CPU inference:

| System | Pinned revision |
|---|---|
| Pravega beam+LM | `5c3ef886ca037b9b5d0df62348796ce2dcdca69c` |
| IndicConformer-600M INT8 CTC/RNNT | `9c590ef62f537c30de47df62e525539938549f13` |
| SraVaani 1.5 Q8 GGUF | `5cae75a8747d22c965dea4904f47139318612228` |

## Results

WER/CER are measured against the dataset's segment references after the fixed normalisation pipeline.

| Model | Macro WER | Micro WER | Macro CER | Micro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|---:|---:|
| Pravega beam+LM | 63.44% | 64.50% | 51.98% | 52.25% | 0.253 | 1.151 s |
| IndicConformer INT8 CTC | **55.80%** | **56.94%** | **40.52%** | **40.82%** | **0.154** | **0.762 s** |
| IndicConformer INT8 RNNT | 56.67% | 57.12% | 42.98% | 43.21% | 0.218 | 0.999 s |
| SraVaani 1.5 Q8 GGUF | 69.75% | 69.95% | 64.90% | 64.93% | **0.113** | **0.524 s** |

### Per-language WER

| Language | Pravega beam+LM | IndicConformer CTC | IndicConformer RNNT | SraVaani Q8 GGUF |
|---|---:|---:|---:|---:|
| Assamese | 41.80% | **32.79%** | 34.43% | 67.21% |
| Bengali | 87.39% | 73.95% | **72.27%** | 80.67% |
| Hindi | 76.04% | 67.19% | **60.42%** | 74.48% |
| Odia | 48.53% | 49.26% | 59.56% | 56.62% |

### Interpretation

1. IndicConformer CTC has the best pooled and macro WER/CER point estimates on this tiny natural-speech sample. It is about 1.65× faster than Pravega by mean RTF (0.154 vs 0.253) and has a lower median latency (0.762 vs 1.151 s).
2. RNNT is better than CTC on Bengali and Hindi WER point estimates, but worse on Odia and overall macro WER/CER. It is slower than CTC.
3. SraVaani Q8 GGUF is the fastest path but has a large accuracy penalty on every language in this sample. Do not route natural speech to it on speed alone; investigate its quantisation/export and script-normalisation behaviour before further use.
4. Bengali and Hindi errors are very high for every model, with especially high CER on the mixed-script references. This indicates a need for dedicated code-switching/mixed-script evaluation and possibly mixed-script-aware text normalisation. Do not “fix” the benchmark by silently dropping Latin text from the references.
5. Odia remains a weak point for both IndicConformer heads, particularly RNNT.

## Decision and next experiment

- Retain IndicConformer CTC as the first conversational candidate to test at scale, not as a promoted winner.
- Keep Pravega beam+LM as the comparator and retain RNNT as a separate alternate head.
- Do not use the Q8 GGUF conversion in default routing until a quantisation and native-script regression is resolved.
- Expand the same public conversational collection to multiple independent recordings and speakers per language; preserve recording/speaker group boundaries.
- Add a frozen multilingual code-switch benchmark with explicit native-script and Latin-script reference policies.
- Report per-recording and per-speaker metrics with cluster-aware intervals only after enough independent groups exist.
- Add a second natural-speech source before any model-promotion decision.

## Reproducibility

The workflow used CPU-only execution, exact pinned model revisions and a deterministic dataset manifest. Run link: [52521591730](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52521591730).
