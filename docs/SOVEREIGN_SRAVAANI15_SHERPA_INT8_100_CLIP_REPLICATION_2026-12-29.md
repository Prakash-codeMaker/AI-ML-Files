# SOVEREIGN — SraVaani 1.5 third-party Sherpa INT8 100-clip replication

**Date:** 29 December 2026  
**Run:** [52519216815](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52519216815)  
**Artifact:** [18144343574](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52519216815/artifacts/18144343574)

## Candidate identity

This benchmark evaluates only the third-party conversion `blackorbs/sravaani-1.5-sherpa-onnx` at the pinned revision already used in SOVEREIGN (`be1c9942037af4589e4355af90bb525ac609e483`). It is an eight-language INT8 Sherpa-ONNX conversion covering Bengali and Hindi among the target pilot languages. It is **not** the official gated `ARTPARK-IISc/SraVaani-1.5` TorchScript checkpoint and **not** the separate community Q8_0 GGUF conversion.

## Protocol

- Dataset: `google/fleurs`, revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- Split: `validation`; publisher TEST not accessed.
- 100 deterministic clips per language across Assamese, Bengali, Hindi and Odia are drawn, but SraVaani inference is run only on its supported Bengali/Hindi intersection.
- Exact same 100 Bengali and 100 Hindi audio hashes are compared against Pravega beam+LM.
- 5,000 paired sentence-group bootstrap replicates.
- FLEURS exposes no reliable speaker IDs in the project's current representation. Uncertainty is sentence-group, not speaker-cluster. This is read-speech DEV evidence.

## Results on the matched 200-clip Bengali/Hindi intersection

| Model | Bengali WER | Hindi WER | Bengali CER | Hindi CER | Shared-language macro WER | Mean RTF |
|---|---:|---:|---:|---:|---:|---:|
| Pravega beam+LM | 18.77% | 16.64% | 5.75% | 7.70% | 17.71% | 0.2493 |
| SraVaani 1.5 Sherpa INT8 | 23.62% | 19.56% | 10.39% | 16.41% | 21.59% | 0.1172 |

Paired sentence-group bootstrap for macro-WER improvement (Pravega minus SraVaani) is **-3.88 pp**, 95% CI **[-6.03, -1.93]**. Because the CI excludes zero in the negative direction, the tested SraVaani Sherpa conversion is reliably worse than Pravega on this particular 200-clip subset.

The Sherpa conversion is approximately **2.13× faster** by mean RTF (0.117 vs 0.249), with p50 latency 1.33 s vs 2.79 s. However, it loses 3.88 WER points and has much worse CER. It is therefore a fast but lower-accuracy conversion in this sample—not an accuracy teacher for Bengali/Hindi.

## Decision

1. Keep this exact third-party INT8 conversion as a speed baseline, not as the primary quality teacher.
2. Do not generalize this conclusion to the official gated SraVaani 1.5 weights or the separately converted Q8_0 GGUF.
3. The official SraVaani checkpoint remains a high-priority challenger because its publisher-reported multi-set results are materially stronger; the official checkpoint must be evaluated separately once access is legally reviewed.
4. Don't calculate a four-language SraVaani macro: this conversion's tested coverage is only Bengali and Hindi.
5. FLEURS read-speech DEV results cannot stand in for natural conversation or code-switching.

## Summary

The initial 30-clip screen suggested a modest difference with a wide interval. The 100-clip-per-language replication resolves that for this conversion: it is distinctly faster but significantly worse than Pravega beam+LM on the supported Bengali/Hindi overlap. Do not conflate the Sherpa conversion with other SraVaani 1.5 distributions.
