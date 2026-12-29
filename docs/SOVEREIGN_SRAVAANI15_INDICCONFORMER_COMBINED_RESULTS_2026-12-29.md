# SOVEREIGN — combined SraVaani and IndicConformer CPU benchmark

Date: 2026-12-29

## Run provenance

- GitHub Actions run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52516353699
- Run ID: `52516353699`; conclusion: success.
- FLEURS revision: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`; validation split only.
- Sample: 30 deterministic clips per language for Assamese, Bengali, Hindi, Odia (120 total); SraVaani sherpa INT8 is supported only on Bengali/Hindi and was evaluated on 60 shared clips.
- Bootstrap: 2,000 paired sentence-group replicates; sentence groups are not speakers. This is not a speaker-disjoint benchmark.
- Publisher TEST was not accessed; no gated official SraVaani model checkpoint or dataset was opened.

## Aggregate results

| Candidate | Coverage | Macro WER | Micro WER | Macro CER | Micro CER | Mean latency | Mean RTF |
|---|---|---:|---:|---:|---:|---:|---:|
| Pravega beam | 4/4 languages | 20.75% | 20.59% | 6.81% | 6.73% | 2.753 s | 0.232 |
| IndicConformer INT8 CTC | 4/4 languages | 19.53% | 19.19% | 6.78% | 6.69% | 0.947 s | 0.0807 |
| IndicConformer INT8 RNNT | 4/4 languages | 18.54% | 18.31% | 6.87% | 6.76% | 1.406 s | 0.1210 |
| SraVaani 1.5 sherpa INT8 | 2/4 (bn, hi) | **N/A** | 20.38%* | **N/A** | 11.92%* | 1.046 s | 0.0857 |

`*` SraVaani micro scores are only over Bengali and Hindi's 60 clips; they are not comparable to four-language micro scores. Its four-language macro fields are intentionally null.

## Paired sentence-group comparison with Pravega

| Candidate | Shared clips | Macro-WER improvement | Paired 95% CI |
|---|---:|---:|---:|
| IndicConformer CTC | 120 | +1.22 pp | −0.99 to +3.16 pp |
| IndicConformer RNNT | 120 | +2.21 pp | −0.25 to +4.37 pp |
| SraVaani sherpa INT8 | 60 | −1.64 pp (regression) | −3.99 to +0.64 pp |

All three intervals include zero. These results are directional pilot evidence, not proof of a statistically decisive quality improvement.

## Per-language WER / CER

| Language | Pravega | IndicConformer CTC | IndicConformer RNNT | SraVaani sherpa INT8 |
|---|---:|---:|---:|---:|
| Assamese | 21.79% / 7.62% | 21.43% / 7.48% | 21.43% / 7.99% | Not supported by this ONNX conversion |
| Bengali | 21.50% / 5.38% | 17.29% / 4.31% | 16.98% / 4.24% | 23.83% / 11.96% |
| Hindi | 15.93% / 7.40% | 13.56% / 6.00% | 14.20% / 6.60% | 16.88% / 11.87% |
| Odia | 23.79% / 6.83% | 25.84% / 9.23% | 21.56% / 8.64% | Not supported by this ONNX conversion |

SraVaani's eight-language sherpa conversion is substantially faster than Pravega in this run, but has worse Bengali/Hindi WER and much worse CER. It should not be promoted as an accuracy candidate on these two languages from this evidence.

IndicConformer RNNT has the best four-language WER point estimate, but its overall paired confidence interval includes zero. Its language profile is uneven: good Bengali and Odia WER point estimates, weaker character accuracy on Assamese and Odia. CTC is fastest and has better Bengali/Hindi scores, but Odia WER/CER regresses materially.

## Decision

- Keep IndicConformer RNNT and CTC as research candidates; do not claim a statistically established improvement yet.
- RNNT is the current quality-first candidate from the four-language point estimates; CTC is the low-latency candidate with an Odia weakness.
- Do not promote the SraVaani sherpa INT8 partial conversion for accuracy. Its 2-language point estimate regresses and character error is high.
- Continue evaluating the public SraVaani 1.5 Q8_0 GGUF conversion separately; it declares all four current target languages and is being tested through a CPU-only native runtime.
- Collect more balanced, consented natural/code-switched speech and speaker-disjoint evaluation before broader claims.

## Artifact

Run artifact: `sovereign-sravaani15-indicconformer-int8-four-language-metrics`, containing `summary.json` and `prediction_metrics.jsonl` (420 prediction records).
