# SOVEREIGN — SraVaani 1.5 INT8 CPU comparison

Date: 2026-12-29

## Decision

Evaluate the public community sherpa-onnx INT8 conversion of SraVaani 1.5 as a partial-coverage CPU candidate. It covers Bengali and Hindi among SOVEREIGN's current FLEURS target languages. It does not cover Assamese or Odia in this conversion, so it must never receive a four-language macro score.

The official SraVaani 1.5 model is a much broader strategic candidate: Project Vaani states that it supports all 22 scheduled Indian languages and 67 Indian languages/dialects overall. The official Hugging Face repository is marked gated in its current metadata. No gated acceptance or official checkpoint download is performed by this workflow.

## Candidate provenance

- Official model: `ARTPARK-IISc/SraVaani-1.5`.
- Public benchmark conversion: `blackorbs/sravaani-1.5-sherpa-onnx`.
- Pinned immutable revision in the existing runtime: `be1c9942037af4589e4355af90bb525ac609e483`.
- Runtime: sherpa-onnx NeMo transducer, 128-dim features, 16 kHz, greedy decoding, CPU provider.
- Declared language codes: Bengali (`bn`), Hindi (`hi`), Tamil (`ta`), Telugu (`te`), Marathi (`mr`), Kannada (`kn`), Malayalam (`ml`), Punjabi (`pa`).
- Current core-target overlap: Bengali and Hindi.
- Core targets not covered by this conversion: Assamese and Odia.
- Model-card licence metadata: MIT. Preserve attribution to ARTPARK-IISc and the conversion authors.
- The runtime validates the published SHA-256 values for `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, and `tokens.txt` before inference.

The conversion's model card says the ONNX files are an unchanged copy of a SraVaani 1.5 conversion and quantization, with no additional training. It provides these file digests:

| File | SHA-256 |
|---|---|
| encoder.int8.onnx | 84ab83dda5fc5ac999635ce9655df38df524b65bd30e594de03e34123943ff6f |
| decoder.int8.onnx | bef88379ff35cc7c886a71c412b10fe8308e86602711cf6c24381b6727015e3e |
| joiner.int8.onnx | 9ca7d313aff1c9e6c35b441ee71e0ecd9d8ca5b204c7dc5f25cb959de111c63f |
| tokens.txt | c7ec5663275afc974ef21cc412c46e6210befdb42b2a5b54df9fd895451be1a6 |

## Benchmark protocol

The added comparison uses the existing matched FLEURS validation track:

- Dataset: `google/fleurs`, immutable revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- Split: `validation` only; publisher TEST is not opened.
- Sample: 30 deterministic clips per language, 120 total across Assamese, Bengali, Hindi, and Odia.
- Baseline: SOVEREIGN's pinned Pravega beam decoder, evaluated on all 120 clips.
- SraVaani: evaluated only on the 60 Bengali and Hindi clips; Assamese and Odia are explicitly skipped.
- Additional comparator: pinned IndicConformer INT8 CTC and RNNT heads, subject to their own benchmark run.
- Metrics: per-language WER/CER, micro scores, mean/p50/p90 latency, real-time factor, and paired sentence-group bootstrap intervals against Pravega on shared clips.
- The FLEURS conversion does not expose reliable speaker IDs. Bootstrap clusters are sentence groups, not speakers. This is not a speaker-disjoint or spontaneous-speech benchmark.

A partial-coverage SraVaani result must expose its Bengali and Hindi per-language scores and shared-language comparison only. Its four-language macro WER/CER must remain null.

## Published results — not SOVEREIGN results

The community conversion's model card reports a separate FLEURS TEST experiment with 30 sentences per language and its own pause-based chunking: Bengali 33.1% WER / 24.1% CER and Hindi 18.6% WER / 16.8% CER. It warns that longer chunks can drop complete sentences. These are third-party publisher results on a different split and protocol; they must not be compared numerically with SOVEREIGN's validation scores.

Project Vaani reports an average WER of 20.1% across 18 languages on nine public/research test sets in its December 2026 evaluation. This is also a publisher-reported aggregate, not a matched FLEURS comparison. The report says SraVaani 1.5 improved over SraVaani 1.0 in 15 of 18 widely spoken languages and 24 of 29 low-resource languages evaluated on both versions. Treat these as claims from the model publisher, not independently reproduced outcomes.

## Next decision gate

1. Confirm the combined GitHub Actions run completes and inspect the artifact's `summary.json` and `prediction_metrics.jsonl`.
2. Compare SraVaani with Pravega on Bengali and Hindi only. Do not produce or imply an all-four-language score for SraVaani.
3. Compare IndicConformer CTC/RNNT with Pravega over all four target languages.
4. Promote a candidate only if the paired intervals, language-wise performance, latency, memory footprint, and repeatability justify it.
5. For all-22-language SraVaani benchmarking, require the account holder to review and accept access conditions for the official model checkpoint, or obtain an openly accessible official export. This workflow does neither.

## Sources

- Official SraVaani 1.5 model card: https://huggingface.co/ARTPARK-IISc/SraVaani-1.5
- Project Vaani SraVaani 1.5 technical and results page: https://vaani.iisc.ac.in/models/sravaani-1.5
- Public sherpa-onnx conversion and file hashes: https://huggingface.co/blackorbs/sravaani-1.5-sherpa-onnx
- Existing SOVEREIGN runtime adapter: `sovereign_fast/transcribe.py`
