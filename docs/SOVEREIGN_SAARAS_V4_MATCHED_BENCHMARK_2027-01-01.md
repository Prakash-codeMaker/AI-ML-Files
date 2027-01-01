# SOVEREIGN vs Saaras v4 — matched FLEURS benchmark

**Evaluation date:** 1 January 2027  
**Repository:** `Prakash-codeMaker/AI-ML-Files`  
**Branch:** `sovereign-tinyasr-student-distill-2026-12-30`  
**Workflow run:** [#53138254700, attempt 2](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53138254700)  
**Aggregate artifact:** [sovereign-indic-competitive-benchmark-results](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53138254700/artifacts/18401208466)  
**Artifact SHA-256:** `1b638291595112994d7a51d49f46498ac307175d9e191efb0da19f9216295407`

## Executive result

Saaras v4 achieved lower WER and CER than the current SOVEREIGN upstream INT4 baseline on this exact 90-clip, three-language FLEURS validation slice. SOVEREIGN was materially faster in the same hosted CPU run.

| Metric | SOVEREIGN upstream INT4 | Sarvam Saaras v4 | Saaras minus SOVEREIGN |
|---|---:|---:|---:|
| Macro WER | 18.826% | **15.223%** | **-3.602 pp** |
| Macro CER | 4.640% | **3.492%** | **-1.148 pp** |
| Micro WER | 18.901% | **15.298%** | -3.604 pp |
| Micro CER | 4.658% | **3.509%** | -1.148 pp |
| Mean latency per clip | **0.492 s** | 2.042 s | +1.550 s |
| Mean real-time factor | **0.04043** | 0.16790 | +0.12747 |

On this slice, Saaras reduced macro WER by approximately 19.1% relative to SOVEREIGN and macro CER by approximately 24.7% relative. SOVEREIGN's mean latency was approximately 4.15 times lower. Both systems operated faster than audio playback in aggregate (RTF below 1).

## Per-language results

Each language has 30 clips.

| Language | System | WER | CER | Mean latency/clip |
|---|---|---:|---:|---:|
| Assamese | SOVEREIGN INT4 | 18.750% | 4.471% | 0.491 s |
| Assamese | Saaras v4 | **16.216%** | **3.690%** | 2.077 s |
| Bengali | SOVEREIGN INT4 | 15.660% | 4.193% | 0.504 s |
| Bengali | Saaras v4 | **12.642%** | **2.982%** | 1.962 s |
| Odia | SOVEREIGN INT4 | 22.067% | 5.258% | 0.480 s |
| Odia | Saaras v4 | **16.813%** | **3.804%** | 2.087 s |

Saaras had lower WER and CER in all three tested languages. Odia remains the highest-error language for both systems, although the Saaras gap is largest there.

## Paired uncertainty analysis

The artifact reports a paired, language-stratified utterance bootstrap (2,000 iterations; seed 20261231), with pairing by audio SHA-256.

| Candidate-minus-SOVEREIGN delta | Point estimate | 95% interval |
|---|---:|---:|
| Macro WER | -3.573 pp | [-5.116, -1.889] pp |
| Macro CER | -1.139 pp | [-1.868, -0.470] pp |

Both intervals exclude zero for this evaluation slice. This is evidence that Saaras scored better on these selected clips under this scoring protocol; it is not a speaker-cluster confidence interval and does not establish performance on the wider population of Indian speech.

## Evaluation protocol and provenance

- Dataset: `google/fleurs`, `validation` split, pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- Languages: Assamese (`as`), Bengali (`bn`), Odia (`or`); 30 unique clips per language, 90 total.
- Audio: 18.243 minutes (1,094.58 seconds).
- License recorded by the validation pack: CC-BY-4.0.
- Manifest SHA-256: `f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d`.
- Exclusion-ledger SHA-256: `3179ac6262ea7b195bb33a642c70e57166baddacf79396a6623064396ee90253`.
- Publisher FLEURS TEST split was not accessed or materialized.
- Saaras model: `saaras:v4`, REST transcribe mode, explicit BCP-47 language hints, no keyterms.
- SOVEREIGN: upstream pretrained INT4 model, native C API, beam 4, two threads.
- Scoring normalization: Unicode NFC + casefold; retain Unicode letters, numbers and marks; punctuation/symbols become spaces; collapse whitespace. CER is measured on normalized text including spaces.
- Raw audio, reference transcripts, and per-utterance hypothesis text were not persisted in the aggregate artifact. The artifact contains aggregate results and audio hashes.

## Cost accounting

The recorded estimate is ₹8.93907 (approximately ₹8.94) before GST, using the published ₹0.49/minute rate and 18.243 minutes of audio. This is an estimate only; the workflow artifact does not establish the final amount billed or any credits applied.

## Interpretation and release decision

1. The current SOVEREIGN upstream INT4 model does **not** outperform Saaras v4 on this matched FLEURS slice in WER or CER.
2. SOVEREIGN's measurable advantage here is local CPU speed and the offline/local-inference deployment profile, not transcription accuracy.
3. Do not claim general Saaras superiority or general SOVEREIGN inferiority from 90 read-speech clips. FLEURS is read speech and does not represent spontaneous conversation, code-switching, noisy calls, or telephony.
4. The result artifact sets `promotion_eligible: false`. Keep the upstream INT4 runtime as the validated SOVEREIGN release baseline; this run does not promote a new SOVEREIGN checkpoint or change any production route.
5. Do not tune on this same validation slice and then continue to present it as held-out evidence. The next quality gate should use a larger, speaker-disjoint, hidden natural-speech evaluation, with clean/noisy/8 kHz/code-switched subsets and human-reviewed entity accuracy. Report latency, memory, package size and energy on named target devices.

## Providers not evaluated

SraVaani 1.5, Hima-ASR q4, IndicConformer-120M CTC ONNX and Gemini Transcribe 1 were skipped in this Saaras-only run. Their absence must not be interpreted as a zero score or a failed provider result.

---
This report is based on the aggregate JSON produced by workflow run #53138254700, attempt 2. It intentionally contains no API credentials, raw audio, raw transcripts, or per-utterance hypotheses.
