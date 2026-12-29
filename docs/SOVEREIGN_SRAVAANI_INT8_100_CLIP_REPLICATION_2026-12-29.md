# SOVEREIGN — SraVaani 1.5 third-party INT8 conversion: 100-clip FLEURS replication

**Completed:** 29 December 2026  
**Workflow:** [GitHub Actions run 52519216815](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52519216815)  
**Artifact:** `sovereign-sravaani-int8-fleurs-replication` (summary and per-clip text/metrics; no source audio).

## Scope

This run evaluates only the public third-party conversion `blackorbs/sravaani-1.5-sherpa-onnx` at immutable revision `be1c9942037af4589e4355af90bb525ac609e483`. It is **not** the official gated SraVaani 1.5 FP16 TorchScript checkpoint or the official INT8 ONNX package.

- Dataset: `google/fleurs`, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, validation only.
- 100 deterministic clips per language (Assamese, Bengali, Hindi, Odia), same audio hashes for Pravega and SraVaani.
- SraVaani conversion only declares support for Bengali and Hindi in this four-language subset; no four-language SraVaani macro score is produced.
- 5,000 paired sentence-group bootstrap replicates.
- The FLEURS representation has no reliable speaker IDs; bootstrap units are sentence groups, not speakers.
- No publisher TEST split accessed.

## Metrics

### Pravega beam+LM (all four target languages)

| Language | Clips | WER | CER |
|---|---:|---:|---:|
| Assamese | 100 | 23.02% | 6.83% |
| Bengali | 100 | 18.77% | 5.75% |
| Hindi | 100 | 16.64% | 7.70% |
| Odia | 100 | 21.76% | 5.74% |
| **Four-language macro** | **400** | **20.05%** | **6.50%** |

Mean RTF 0.249; median latency 2.786 s.

### Shared Bengali/Hindi subset

| System | Bengali WER | Hindi WER | Shared-language macro WER |
|---|---:|---:|---:|
| Pravega beam+LM | 18.77% | 16.64% | 17.71% |
| Third-party SraVaani INT8 | 23.62% | 19.56% | 21.59% |

SraVaani INT8 macro WER on the shared Bengali/Hindi subset is **3.88 percentage points worse** than Pravega beam+LM. Paired sentence-group bootstrap 95% interval for Pravega-minus-SraVaani improvement: **[-6.03, -1.93] pp**. The interval excludes zero and favours Pravega on this sample.

SraVaani is faster: mean RTF 0.117 vs 0.249 for Pravega; median latency 1.331 s vs 2.786 s. Its shared-subset micro-CER is 13.23% vs Pravega's 6.47%, a substantial character-accuracy penalty.

## Decision

- **Do not use this third-party INT8 conversion as an accuracy-oriented default.** The larger matched comparison confirms a meaningful Bengali/Hindi WER and CER penalty, despite lower CPU latency.
- Keep it as a speed-only comparator if a user explicitly prioritises throughput over transcript quality; not the default for SOVEREIGN's accuracy objective.
- Do not transfer this conclusion to the official SraVaani 1.5 checkpoint. The official model has a different artifact, and its publisher reports substantially different multi-dataset scores; official weights and official INT8 exports have not been evaluated here.
- The official SraVaani 1.5 checkpoint remains the highest-priority external open Indic challenger after its account access gate is reviewed.
