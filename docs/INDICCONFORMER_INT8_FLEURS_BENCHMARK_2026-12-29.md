# IndicConformer-600M INT8 FLEURS comparison (2026-12-29)

This branch adds an optional, pinned CPU comparison for the public INT8 export
of AI4Bharat IndicConformer-600M. It does not alter the model defaults or
promote the candidate automatically.

## Candidate

- Model repository: https://huggingface.co/yashwork-byte/indic-conformer-600m-int8-onnx
- Immutable revision: `9c590ef62f537c30de47df62e525539938549f13`
- Base model: `ai4bharat/indic-conformer-600m-multilingual` (AI4Bharat)
- Decoders: CTC and RNNT, evaluated as separate model variants
- Intended coverage in this experiment: Assamese, Bengali, Hindi and Odia
- The model card declares 12 language tags; this benchmark requests only the
  four languages listed above and checks their actual per-language head files.
- Checkpoint metadata declares MIT; upstream AI4Bharat model is also MIT-tagged.
  Preserve the upstream notice included with the vendored model-wiring source.
- The runner verifies the shared model assets and the four target-language heads.
  The vendored loader discovers additional heads only when both the mask and
  corresponding ONNX asset are present, avoiding assumptions about all 22 heads.
- The model is loaded from a pinned public export. No gated HF checkpoint is
  accessed and no account gate is accepted or bypassed.

The model's encoder is INT8 ONNX; decoder components are retained in FP32
according to the upstream quantization report. This benchmark measures quality,
latency and real-time factor on this exact CPU execution path, not a claim that
all 600M parameters are INT8.

## Protocol

- Dataset: FLEURS validation only, revision
  `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- 30 deterministic clips per language by default, identical audio hashes for
  Pravega beam, IndicConformer CTC and IndicConformer RNNT.
- Baseline: Pravega streaming ASR v1, beam decoder.
- 2,000 paired sentence-ID-group bootstrap replicates; FLEURS rows in this
  pipeline do not expose reliable speaker IDs, so this is not speaker-disjoint.
- FLEURS TEST is not accessed. The workflow artifact contains no audio, but
  the per-clip JSONL intentionally includes public FLEURS reference text,
  model hypotheses, audio hashes, metric counts and latency for auditability.
  Restrict redistribution of those records to the same dataset terms.
- CPU-only workflow. No API costs, paid compute or hosted inference endpoint.

## Claim boundaries

FLEURS is read speech. This is a small development comparison and cannot show
spontaneous/conversational accuracy, robust speaker-disjoint generalization,
22-language leadership or superiority over Sarvam/Gemini. A result that beats
Pravega on this sample must be confirmed on a larger, speaker-disjoint,
multi-domain set before model selection.
