# SOVEREIGN Evaluation — IndicConformer-120M FLEURS Validation Result

**Run date:** 2026-12-30  
**Status:** completed; development comparison only  
**Branch:** `sovereign-frontier-research-2026-12-29`  
**Workflow:** [SOVEREIGN IndicConformer-120M direct matched CPU benchmark](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52800461241)  
**Commit under test:** `89a62ffc1fec53eebdec0dcc340813a16cfe7828`  
**Artifact:** `sovereign-indicconformer-120m-direct-metrics` (GitHub artifact ID `18260704782`)

## Result

The existing IndicConformer-120M CTC ONNX checkpoint outperformed Pravega Beam on this matched four-language FLEURS validation sample.

| Metric | Pravega Beam | IndicConformer-120M CTC | Change |
|---|---:|---:|---:|
| Macro WER | 20.75% | **18.44%** | **−2.32 pp** |
| Micro WER | 20.59% | **18.26%** | −2.33 pp |
| Macro CER | 6.81% | **5.98%** | −0.83 pp |
| Mean clip latency | 2.74 s | **0.94 s** | 2.92× faster |
| Mean real-time factor | 0.231 | **0.078** | 2.97× faster |

The macro-WER absolute reduction is approximately 11.2% relative to Pravega's WER on this sample.

## Position against previously measured read-speech systems

This is a clear improvement over Pravega, but it is not yet the best FLEURS result in the project. The earlier matched 120-clip FLEURS comparison recorded TinyASR INT4 at **17.53% macro WER** and IndicConformer 600M third-party INT8 CTC at **19.47%**. IndicConformer-120M at 18.44% is therefore 1.03 pp better than the earlier 600M INT8 CTC result, but 0.91 pp behind TinyASR. Those figures are from a prior matched run rather than this direct invocation; use them as cross-run context, not a newly recomputed joint confidence interval. TinyASR remains research-only until its conflicting license metadata is resolved.

The strongest speaker-grouped contextual comparison remains a separate IndicContextEval task (Bengali/Hindi/Odia only), where IndicConformer RNNT recorded 17.06% macro native WER and a positive speaker-cluster interval against Pravega. Do not compare that number directly with FLEURS: the speech conditions and evaluation units differ.

## Per-language results

| Language | Pravega WER | IndicConformer-120M WER | WER improvement | CER improvement |
|---|---:|---:|---:|---:|
| Assamese | 21.79% | 21.98% | −0.18 pp | −0.68 pp |
| Bengali | 21.50% | 19.16% | +2.34 pp | +1.02 pp |
| Hindi | 15.93% | 13.09% | +2.84 pp | +1.53 pp |
| Odia | 23.79% | 19.52% | +4.27 pp | +1.45 pp |

Positive improvement means the candidate's error rate is lower. Assamese is a small regression and must remain an explicit guardrail; the result is driven by Bengali, Hindi and Odia.

## Uncertainty

A paired sentence-group bootstrap (5,000 replicates; seed `20262220`) estimated a macro-WER improvement of **2.32 percentage points**, with a 95% interval of **0.66 to 4.03 pp**.

Per-language improvement intervals:
- Assamese: −4.29 to +3.93 pp
- Bengali: −0.34 to +4.77 pp
- Hindi: +0.84 to +4.97 pp
- Odia: +0.35 to +8.54 pp

These are **sentence-group intervals, not speaker-cluster intervals**. FLEURS rows used here do not expose reliable speaker IDs.

## Protocol

- Dataset: `google/fleurs`, pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, `validation` split, CC-BY-4.0.
- 30 deterministic clips per language (120 total), seed `20261229`.
- Languages: Assamese (`as_in`), Bengali (`bn_in`), Hindi (`hi_in`), Odia (`or_in`).
- Paired systems: Pravega Beam revision `5c3ef886ca037b9b5d0df62348796ce2dcdca69c`; IndicConformer-120M CTC revision `16f1697d0631c9bb88e371fca24577efe0aa8617`.
- Runtime: CPU-only ONNX execution; four threads; no external hosted transcription APIs.
- `test_accessed=false`; this run used validation only.

## Interpretation and next gates

This supports keeping IndicConformer-120M as a strong **inference baseline/candidate** for the four-language stack. It does **not** show that SOVEREIGN trained or owns this model, and it does not establish superiority over Saaras, Gemini Transcribe, or other systems that were not run in this job.

Do not promote it as a general SOVEREIGN model on this result alone. FLEURS is read speech, not spontaneous conversation; the sample is small; speaker-disjoint uncertainty is unavailable; and one reference per clip means OIWER was not computed. The next meaningful gate is a locked, speaker-safe natural-speech benchmark, with explicit per-language non-regression checks—especially for Assamese—before any promotion decision.
