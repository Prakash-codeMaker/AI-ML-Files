# SOVEREIGN — IndicConformer-600M public INT8 ONNX CPU results

**Date:** 29 December 2026  
**Status:** Completed development benchmark; candidate retained, not promoted as a universal winner.  
**Evidence runs:** [52516353699](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52516353699) and [52515351774](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52515351774).  
**Metrics artifact:** [18142922158](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52515351774/artifacts/18142922158) and [18142783056](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52516353699/artifacts/18142783056).

## Candidate provenance

- Public export: `yashwork-byte/indic-conformer-600m-int8-onnx`
- Pinned revision: `9c590ef62f537c30de47df62e525539938549f13`
- Base family: `ai4bharat/indic-conformer-600m-multilingual`
- Separate CTC and RNNT decoder-head variants.
- Encoder: dynamic INT8 ONNX. Decoder heads are FP32 according to the export report; do not call the entire 600M network INT8.
- Execution provider: ONNX Runtime `CPUExecutionProvider` only.
- Public export and upstream model metadata declare MIT. Preserve AI4Bharat attribution and the vendored upstream notice.
- This benchmark uses the public pinned export; it did not accept or bypass the gated original AI4Bharat model repository.

## Protocol

- Dataset: `google/fleurs`, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- Split: validation only; publisher TEST not accessed.
- 30 deterministic clips per language, 120 total; identical audio hashes for every system.
- Languages: Assamese, Bengali, Hindi, Odia.
- Baseline: SOVEREIGN Pravega v1 beam+LM.
- 2,000 paired sentence-group bootstrap replicates.
- FLEURS rows in this representation do not expose reliable speaker IDs; uncertainty is sentence-group clustered, not speaker-clustered. This is read speech, not conversational evidence.

## Exact primary result (run 52516353699)

| Model/head | Assamese WER | Bengali WER | Hindi WER | Odia WER | Macro WER | Macro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pravega beam+LM | 21.79% | 21.50% | 15.93% | 23.79% | 20.75% | 6.81% | 0.232 | 2.66 s |
| IndicConformer INT8 CTC | 21.43% | 17.29% | 13.56% | 25.84% | 19.53% | 6.78% | 0.081 | 0.93 s |
| IndicConformer INT8 RNNT | 21.43% | 16.98% | 14.20% | 21.56% | 18.54% | 6.87% | 0.121 | 1.37 s |

| Head | Macro-WER point improvement over Pravega | Paired 95% sentence-group CI |
|---|---:|---:|
| CTC | +1.22 pp | [-0.99, +3.16] pp |
| RNNT | +2.21 pp | [-0.25, +4.33] pp |

Both intervals include zero. The point estimates suggest an accuracy/latency Pareto trade-off, not a statistically decisive win. The CTC head is approximately 2.9× faster by mean RTF and 2.87× faster by median latency; the RNNT head is approximately 1.9× faster by mean RTF and 1.95× faster by median latency.

## Per-language interpretation

- Assamese: both heads 21.43% WER, close to Pravega 21.79%; RNNT's CER is higher (7.99% vs Pravega 7.62%).
- Bengali: CTC 17.29% and RNNT 16.98% vs Pravega 21.50%; paired per-language intervals favour both IndicConformer heads on this sample.
- Hindi: CTC 13.56% and RNNT 14.20% vs Pravega 15.93%; differences are smaller and per-language intervals cross zero.
- Odia: RNNT 21.56% improves the point estimate vs Pravega 23.79%; CTC 25.84% is worse. Odia specialist integration remains important.

## Decision

1. Keep both heads as separate, selectable CPU candidates.
2. Do not promote CTC or RNNT as a universal default from this 120-clip FLEURS DEV sample.
3. Investigate language-specific head choice only with held-out DEV and a fixed, pre-registered objective; avoid tuning on publisher TEST.
4. Repeat with 100+ clips per language and then a genuinely speaker-disjoint, multi-domain test including code-switching and spontaneous speech.
5. Measure peak RAM, cold start, model file size, CPU utilization and p95 latency on an ordinary Windows laptop before an end-user recommendation.

## Secondary rebase run

The rebase run [52515351774](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52515351774) reproduced the same broad pattern: RNNT macro WER 18.47% vs Pravega 20.75% (paired CI [-0.09, +4.33] pp); CTC macro WER 19.91% (paired CI [-1.40, +2.90] pp). It strengthens implementation repeatability but uses the same 120-clip sample, so it is not an independent dataset replication.

## Limitations

- FLEURS is read speech, not spontaneous/conversational or code-switched speech.
- No reliable speaker IDs in this converted FLEURS representation.
- Sample size is only 30 clips per language.
- No independent final test or product-wide superiority claim.
- Encoder-only INT8 quantization; decoder heads remain FP32.
- Performance and latency depend on CPU, thread count, memory, I/O and ONNX Runtime version.

## 100-clip-per-language replication launched

A second matched CPU run is configured to evaluate Pravega beam+LM and both IndicConformer INT8 heads on 100 FLEURS validation clips per language (400 clips total), with 5,000 paired sentence-group bootstrap replicates. It uses the same pinned validation revision and does not access the publisher TEST split. The results will be appended here after the metrics artifact is available.
