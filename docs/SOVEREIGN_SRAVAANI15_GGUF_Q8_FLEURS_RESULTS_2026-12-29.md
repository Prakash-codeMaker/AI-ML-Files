# SOVEREIGN — SraVaani 1.5 Q8_0 GGUF FLEURS CPU results

Date: 2026-12-29

## Run provenance

- GitHub Actions run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52518861536
- Run ID: `52518861536`; job conclusion: success.
- CPU-only native runtime: `transcribe.cpp` version `0.6.0`, source commit `fcdf11ce393741db1bf7a84c9d3b6d74c6684866`.
- Model: `RamanaS25/sravaani-1.5-gguf`, immutable revision `5cae75a8747d22c965dea4904f47139318612228`, file `sravaani-1.5-Q8_0.gguf`.
- Actual model file SHA-256: `7ec68b916bd514ef1d492f7d5f3cd6d8b045f90eb009d6ac6b5151e00cf41814`.
- Runtime explicitly selected the CPU backend (`CPU`), four threads. GPU backends were disabled in the native build.
- Dataset: `google/fleurs`, pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, validation split only.
- Sample: 30 deterministic clips per language across Assamese, Bengali, Hindi and Odia (120 total); same clips for Pravega and SraVaani.
- Paired uncertainty: 2,000 sentence-group bootstrap replicates. FLEURS group IDs are not speaker IDs; this is not a speaker-disjoint result.
- Publisher TEST was not accessed.

## Aggregate comparison

| Model | Macro WER | Micro WER | Macro CER | Micro CER | Mean latency | p50 latency | p90 latency | Mean RTF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pravega beam | 20.75% | 20.59% | 6.81% | 6.73% | 2.875 s | 2.778 s | 4.300 s | 0.242 |
| SraVaani 1.5 Q8_0 GGUF | 20.72% | 20.51% | 10.76% | 10.60% | 1.352 s | 1.277 s | 2.017 s | 0.113 |

### Interpretation

- **Speed:** SraVaani Q8_0 cut mean latency by 53.0% (about 2.13× faster) and lowered mean real-time factor by 53.3% on this runner.
- **WER:** macro-WER improvement was only **0.03 percentage points**; the paired 95% interval was **−1.64 to +1.83 pp**. The result is statistically indistinguishable from Pravega on this sample.
- **CER:** SraVaani's macro-CER was **3.96 pp worse** (10.76% versus 6.81%). Its micro-CER was 3.87 pp worse. The character-level regression is material even though WER is almost tied.
- **Decision:** keep Q8_0 as a fast CPU option for further investigation, not as an accuracy promotion. Do not claim it outperforms Pravega.

## Per-language results

| Language | Pravega WER / CER | SraVaani Q8_0 WER / CER | WER improvement (pp) |
|---|---:|---:|---:|
| Assamese | 21.79% / 7.62% | 23.81% / 10.71% | −2.01 |
| Bengali | 21.50% / 5.38% | 19.31% / 9.22% | +2.18 |
| Hindi | 15.93% / 7.40% | 16.72% / 14.04% | −0.79 |
| Odia | 23.79% / 6.83% | 23.05% / 9.09% | +0.74 |

SraVaani improves the WER point estimate for Bengali and Odia, but regresses on Assamese and Hindi. CER is worse in all four target languages. Do not average away these language-specific differences.

## Paired uncertainty

| Comparison | Shared clips | Macro-WER improvement | Paired 95% CI |
|---|---:|---:|---:|
| SraVaani Q8_0 vs Pravega beam | 120 | +0.03 pp | −1.64 to +1.83 pp |

Per-language paired 95% WER intervals:

| Language | Improvement interval (pp) |
|---|---:|
| Assamese | −5.86 to +1.79 |
| Bengali | −1.16 to +5.27 |
| Hindi | −2.92 to +1.37 |
| Odia | −3.50 to +5.11 |

All intervals include zero. This pilot does not establish an accuracy improvement in any language.

## Coverage and limitations

- The conversion metadata declares 22 scheduled Indian-language codes; this run tests four target languages only. It does not validate the remaining 18 language codes.
- The conversion card notes that punctuation and capitalization are not emitted, Urdu and Kashmiri may be rendered in Devanagari in this port, and long audio may use local attention and differ from the original implementation.
- FLEURS is read speech. These results do not establish performance on spontaneous, conversational or code-switched speech.
- The model's measured speed depends on this GitHub-hosted CPU runner and four-thread configuration; edge-device memory and throughput need separate measurement.

## Artifacts

- Artifact name: `sovereign-sravaani15-gguf-q8-all-four-target-metrics`.
- Artifact contains `summary.json` and `prediction_metrics.jsonl` (240 prediction rows: 120 per model).
- Artifact digest: `sha256:3c32731d00f5c666d0513ca27a956d838928dcca0ff5788d1e524ceb3ce525e9`.
- No audio, raw transcript, or hypothesis was included in the artifact.

## Sources

- Public Q8_0 conversion: https://huggingface.co/RamanaS25/sravaani-1.5-gguf
- Official SraVaani 1.5 model: https://huggingface.co/ARTPARK-IISc/SraVaani-1.5
- Runtime source: https://github.com/handy-computer/transcribe.cpp/tree/fcdf11ce393741db1bf7a84c9d3b6d74c6684866
