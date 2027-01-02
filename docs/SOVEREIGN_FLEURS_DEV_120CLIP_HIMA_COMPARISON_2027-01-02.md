# SOVEREIGN 120-clip FLEURS DEV: Hima-ASR Q4 comparison

**Run:** [GitHub Actions #53306595428](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53306595428)  
**Artifact:** sovereign-indic-competitive-benchmark-results (SHA-256 `48537140a674537264cb838b120b06a3ff342633fe98a0a04aa24780ef5ea898`)  
**Date:** 2 January 2027  
**Branch commit used:** `582622e5ee2008d6994fabd03350680a1ebea1fb`

## Protocol

- Dataset: Google FLEURS, pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, public VALIDATION split.
- Languages: Assamese, Bengali, Hindi and Odia; 30 clips per language; 120 clips total.
- Audio duration: 24.165 minutes.
- Manifest SHA-256: `e6661165d901d2e1fd112aa2da6608a21132295125849aef73901cbf2b8f90c0`.
- Exclusion: the materializer confirmed the publisher TEST split was not accessed and excluded known validation/test audio hashes from the DEV sample. Only aggregate reports and audio hashes were saved; no transcripts or per-utterance hypotheses were exported.
- Models: local SOVEREIGN upstream TinyASR INT4 (native beam 4, two CPU threads) and Hima-ASR Q4 ONNX (Q4 encoder + INT8 decoder, greedy, explicit language code, two CPU threads).
- Hima model revision: `18fa854f8ecaf2f48fe7416035643f86da3834d8`.

## Aggregate metrics

| Metric | SOVEREIGN TinyASR INT4 | Hima-ASR Q4 ONNX |
|---|---:|---:|
| Macro WER | 16.080% | **15.529%** |
| Micro WER | 15.460% | **14.972%** |
| Macro CER | 4.391% | **4.014%** |
| Micro CER | 4.394% | **4.000%** |
| Mean clip latency | **0.358 s** | 1.293 s |
| Real-time factor | **0.0296** | 0.1070 |
| Total inference time | **42.95 s** | 155.20 s |

Hima's macro WER is numerically lower by **0.571 percentage points**, but its paired 95% interval for (Hima minus SOVEREIGN) is **−1.940 to +0.787 points**, which includes zero. The paired macro CER difference is −0.377 points, 95% interval **−1.095 to +0.346**, also including zero. These are paired utterance-level bootstrap intervals (2,000 iterations, stratified by language); the DEV split has 30 utterances per language and is not a final speaker-cluster evaluation. This result does not establish Hima as a statistically reliable accuracy winner.

SOVEREIGN is about **3.6× faster** in total inference time on this CPU runner and has a substantially lower RTF.

## Per-language WER

| Language | SOVEREIGN | Hima-ASR Q4 | Numerically lower WER |
|---|---:|---:|---|
| Assamese | 18.750% | 19.932% | SOVEREIGN |
| Bengali | 15.660% | 15.472% | Hima (0.189 pp) |
| Hindi | 7.843% | 7.974% | SOVEREIGN (0.131 pp) |
| Odia | 22.067% | 18.739% | Hima (3.328 pp) |

The most actionable local gap is Odia. Assamese favours SOVEREIGN. Bengali and Hindi are close on this small sample.

## Interpretation

1. This is a **FLEURS DEV validation** result. It is not the separate 160-clip FLEURS TEST comparison against IndicConformer-600M.
2. DEV macro WER for SOVEREIGN (16.080%) should not be compared directly with the TEST macro WER from run #53305146744 (16.890%) as though they were the same sample.
3. Hima is a local Q4 ONNX comparator, not Gemini, Saaras, or a gold-standard leaderboard.
4. Hima's metadata describes Apache-2.0 components plus Gemma Terms of Use for its derived text decoder. A separate model/license review is required before using it as a teacher, distillation target, or commercial product dependency.
5. Gemini Transcribe 1, Saaras V4 and SraVaani 1.5 were skipped in this run. No API costs were incurred.
6. FLEURS is read speech and does not measure noisy spontaneous speech, dialects, telephony, code-switching or speaker-disjoint field generalization.

## Decision

Keep SOVEREIGN as the faster edge baseline. Prioritize Odia error analysis and data/decoder improvements, then rerun the same 120-clip DEV set only as a regression check while reserving fresh speaker-disjoint audio for the actual acceptance gate. Do not copy Hima weights or distil from Hima until its license terms are reviewed. No model promotion is authorized by this run.
