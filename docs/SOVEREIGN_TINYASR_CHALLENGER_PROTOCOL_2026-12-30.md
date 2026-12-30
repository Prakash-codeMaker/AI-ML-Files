# SOVEREIGN TinyASR challenger — benchmark protocol

Date: 30 December 2026 (Asia/Kolkata)

## Research question

Does the recently Apache-2.0-licensed Telegram TinyASR INT4 model improve on SOVEREIGN's current CPU baselines for Assamese, Bengali, Hindi and Odia, while offering a materially smaller offline model footprint?

Upstream claims are not treated as SOVEREIGN results. The comparison must run the model on the exact same FLEURS validation clips as the existing baselines.

## Pinned candidates

| Candidate | Source | Revision | Route |
|---|---|---|---|
| Pravega beam+LM | `dheeyantra/pravega-streaming-asr-v1` | `5c3ef886ca037b9b5d0df62348796ce2dcdca69c` | full-context beam |
| IndicConformer 600M INT8 CTC export | `yashwork-byte/indic-conformer-600m-int8-onnx` | `9c590ef62f537c30de47df62e525539938549f13` | CTC, CPU ONNX |
| TinyASR INT4 | `TelegramMessenger/TinyASR` | `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239` | native C API, full-context file mode, beam 4 |

TinyASR runtime source is pinned to `dkaraush/tinyasr` commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, C API version 10. The exact model/runtime provenance and licence references are in [third_party/tinyasr/UPSTREAM.md](../third_party/tinyasr/UPSTREAM.md).

## Languages and weights

- Assamese: `as`, pack `gu-bn-pa-si-or-as.tzf`
- Bengali: `bn`, pack `gu-bn-pa-si-or-as.tzf`
- Odia: `or`, pack `gu-bn-pa-si-or-as.tzf`
- Hindi: `hi`, pack `hi-mr-ur.tzf`

The benchmark downloads two quantized INT4 packs and Silero VAD from the pinned Hugging Face revision. The weights are not committed to Git and are not uploaded in the Actions artifacts.

## Data and evaluation

- Dataset: `google/fleurs`
- Revision: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`
- Split: publisher VALIDATION only
- Sample: 30 deterministic clips per language
- Seed: `20261229`
- Identical audio clips and references for all three systems
- Input: mono 16 kHz float32; explicit language code per recognition
- TinyASR mode: official full-context file API, beam width 4
- Primary metrics: per-language WER/CER, four-language macro and micro WER/CER, inference latency and real-time factor
- Uncertainty: paired sentence-group bootstrap (2,000 replicates); FLEURS IDs are sentence groups, not speaker identities.

The sample selection reuses the same FLEURS reservoir sampler as the established SOVEREIGN benchmark. Publisher TEST is never accessed. This is a read-speech development comparison, not a final speaker-disjoint or conversational evaluation.

## Engineering and privacy

- CPU-only GitHub Actions runner; no paid GPU or hosted transcription API.
- TinyASR runtime is built at its pinned source commit using the official C API.
- The integration bridge is SOVEREIGN-authored and does not reimplement ASR.
- Outputs contain aggregate numerical metrics, revision IDs, pack checksums and counts only.
- No audio, reference transcripts, hypotheses or per-clip prediction files are uploaded.

## Decision gate

TinyASR remains an optional challenger until the run succeeds and its results are inspected. Even if its FLEURS score is better, it must also pass a separate natural conversational, code-switch and speaker-disjoint evaluation before any default routing change. No protected SOVEREIGN checkpoint is changed by this experiment.
