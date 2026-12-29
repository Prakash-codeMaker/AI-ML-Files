# SOVEREIGN — SraVaani 1.5 Q8_0 GGUF CPU results

**Date:** 29 December 2026  
**Status:** Completed four-language development benchmark; compact CPU candidate, not an accuracy default.  
**Run:** [52518861536](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52518861536)  
**Metrics artifact:** [18143543024](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52518861536/artifacts/18143543024)

## Candidate and provenance

- Community conversion: `RamanaS25/sravaani-1.5-gguf`
- Immutable revision: `5cae75a8747d22c965dea4904f47139318612228`
- File: `sravaani-1.5-Q8_0.gguf`, approximately 540 MB.
- Source model: `ARTPARK-IISc/SraVaani-1.5`.
- Quantization: GGUF Q8_0.
- Runtime: `handy-computer/transcribe.cpp` at `fcdf11ce393741db1bf7a84c9d3b6d74c6684866`, Python bindings version 0.6.0.
- Execution device: explicitly CPU; four threads.
- Actual model file SHA-256: `7ec68b916bd514ef1d492f7d5f3cd6d8b045f90eb009d6ac6b5151e00cf41814`.
- License metadata: MIT on both public conversion and source model; preserve ARTPARK-IISc and conversion attribution.
- The benchmark downloaded only the public GGUF conversion; it did not access or accept the gated official model repository.

## Protocol

- Dataset: `google/fleurs`, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- Split: validation only; publisher TEST never accessed.
- Deterministic selection: 30 clips per language; Assamese, Bengali, Hindi, Odia; 120 clips total.
- Same audio hashes and references compared with Pravega beam+LM.
- 2,000 paired sentence-group bootstrap replicates.
- FLEURS rows do not expose reliable speaker IDs in this representation. Uncertainty is sentence-group clustered, not speaker-clustered; this is read-speech DEV evidence.

## Exact metrics

| System | Macro WER | Micro WER | Macro CER | Micro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|---:|---:|
| Pravega beam+LM | 20.75% | 20.59% | 6.81% | 6.73% | 0.2420 | 2.78 s |
| SraVaani 1.5 GGUF Q8_0 | 20.72% | 20.51% | 10.76% | 10.60% | 0.1131 | 1.28 s |

The paired macro-WER point improvement (Pravega minus GGUF) is just **+0.03 percentage points**, with 95% CI **[-1.64, +1.83]**. This is statistically indistinguishable on the current sample.

The GGUF conversion is approximately **2.14× faster by mean RTF** and **2.18× faster by median latency**, but it has **3.96 percentage points worse macro CER**. It is not an overall accuracy win; it is a compact, latency-first alternative that trades away character-level fidelity.

## Per-language comparison

| Language | Pravega WER | GGUF Q8 WER | Pravega CER | GGUF Q8 CER |
|---|---:|---:|---:|---:|
| Assamese | 21.79% | 23.81% | 7.62% | 10.71% |
| Bengali | 21.50% | 19.31% | 5.38% | 9.22% |
| Hindi | 15.93% | 16.72% | 7.40% | 14.04% |
| Odia | 23.79% | 23.05% | 6.83% | 9.09% |

The GGUF conversion is better by WER point estimate for Bengali and Odia, worse for Assamese and Hindi. CER is worse for all four languages in this sample.

## Runtime and conversion limitations

The summary records:
- `transcribe-cpp` 0.6.0;
- runtime source commit `fcdf11ce393741db1bf7a84c9d3b6d74c6684866`;
- explicit CPU backend;
- four threads;
- ~540 MB model file;
- auto language detection (no forced language argument).

The conversion card states that punctuation and capitalization are not emitted; Urdu and Kashmiri may be rendered in Devanagari; longer audio above approximately 20 seconds may use local attention and differ from the original implementation. Its own 24-clip smoke test is not evidence of 22-language parity.

## Decision

1. Keep as a separate compact, low-latency CPU alternative, not the quality default.
2. Do not replace Pravega or the IndicConformer CTC/RNNT heads solely on this WER result.
3. Preserve the CER regression as a first-class product limitation; evaluate text-normalization, punctuation and named entities separately before any post-processing.
4. Test long-form audio, natural conversational speech, code-switching, ordinary Windows CPU installation, cold-start and peak RAM before promoting to user-facing default routing.
5. If a future runtime integration is added, keep it opt-in and preserve the exact GGUF hash and C++ runtime commit.

## Strategic placement

- **Best measured character fidelity on this FLEURS screen:** Pravega / IndicConformer CTC are substantially better than this GGUF conversion.
- **Best macro-WER point estimate:** IndicConformer RNNT at 18.54% (confidence interval still crosses zero versus Pravega).
- **Compact 540 MB, fast inference option:** SraVaani Q8_0 GGUF.
- **No universal winner yet:** none of these small read-speech comparisons resolves conversational/code-switch performance or independent speaker-disjoint generalization.
