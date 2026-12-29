# SOVEREIGN — IndicConformer INT8 CPU validation results

Date: 2026-12-29

## Run provenance

- GitHub Actions run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52515351774
- Run ID: `52515351774`; job conclusion: success.
- Candidate checkpoint: `yashwork-byte/indic-conformer-600m-int8-onnx` at immutable revision `9c590ef62f537c30de47df62e525539938549f13`.
- Decoding heads: CTC and RNNT.
- Runtime: CPU-only ONNX Runtime plus TorchScript preprocessor, PyTorch 2.15-compatible range; four CPU threads.
- Dataset: `google/fleurs`, validation split only, pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- Sample: deterministic 30 clips per language across Assamese, Bengali, Hindi, Odia (120 clips total); 2000 paired sentence-group bootstrap replicates.
- Publisher TEST was not accessed. FLEURS rows do not expose reliable speaker IDs, so bootstrap groups are sentence IDs, not speakers.

## Aggregate results

| Model | Macro WER | Micro WER | Macro CER | Micro CER | Mean latency | Mean RTF |
|---|---:|---:|---:|---:|---:|---:|
| Pravega beam | 20.75% | 20.59% | 6.81% | 6.73% | 2.896 s | 0.242 |
| IndicConformer INT8 CTC | 19.91% | 19.58% | 6.93% | 6.84% | 1.398 s | 0.119 |
| IndicConformer INT8 RNNT | 18.47% | 18.22% | 6.80% | 6.69% | 1.903 s | 0.163 |

RNNT had the lowest macro and micro WER on this run. Its macro-WER improvement over Pravega was 2.28 percentage points, with a paired 95% sentence-group bootstrap interval of **−0.09 to +4.33 pp**. The interval narrowly includes zero, so this sample does not establish a statistically decisive quality win.

CTC improved macro-WER by 0.84 pp, with a paired 95% interval of **−1.40 to +2.90 pp**. Its macro-CER was slightly worse than Pravega's. It had the lowest measured latency and RTF.

These latency and RTF measurements are from one shared GitHub Actions CPU runner and should not be generalized to every edge device. A dedicated, repeatable memory and throughput evaluation remains outstanding.

## Per-language results

| Language | Pravega WER / CER | CTC WER / CER | RNNT WER / CER |
|---|---:|---:|---:|
| Assamese | 21.79% / 7.62% | 22.71% / 7.82% | 21.43% / 8.02% |
| Bengali | 21.50% / 5.38% | 17.60% / 4.38% | 16.82% / 4.14% |
| Hindi | 15.93% / 7.40% | 13.88% / 6.28% | 13.88% / 6.38% |
| Odia | 23.79% / 6.83% | 25.46% / 9.23% | 21.75% / 8.64% |

## Paired uncertainty by language

All values below are percentage-point improvement in WER over Pravega beam, with 95% paired sentence-group bootstrap intervals.

| Language | CTC improvement 95% CI | RNNT improvement 95% CI |
|---|---:|---:|
| Assamese | −4.28 to +2.84 | −3.37 to +4.20 |
| Bengali | +1.34 to +6.27 | +1.74 to +7.31 |
| Hindi | −0.00 to +4.18 | −0.69 to +4.26 |
| Odia | −9.91 to +5.40 | −5.96 to +8.50 |

Bengali is the clearest improvement for both heads. Odia has a large uncertainty interval, and CTC regresses on the point estimate. These results motivate more Odia-specific analysis before any model promotion.

## Decision

- Keep both heads as candidates; do not declare an overall winner yet.
- RNNT is the current quality-first choice on this small validation sample, but its overall paired interval includes zero.
- CTC is the current low-latency choice, but its Odia WER/CER regression is material.
- Run larger, repeated, speaker-safe evaluations and natural/code-switched speech checks before claiming improvement.
- The existing baseline and all per-clip predictions are retained in the run artifact.

## Artifacts

- GitHub Actions artifact: `sovereign-indicconformer-int8-four-language-metrics` (run 52515351774).
- Contents: `summary.json`, `prediction_metrics.jsonl` (360 records: 120 per model).
- The artifact reports `speaker_disjoint: false` and `test_accessed: false`.
