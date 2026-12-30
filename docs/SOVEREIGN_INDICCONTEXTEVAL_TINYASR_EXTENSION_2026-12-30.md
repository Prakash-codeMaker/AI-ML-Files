# SOVEREIGN IndicContextEval × TinyASR extension

Date: 2026-12-30
Status: separate research branch; benchmark execution is triggered by the branch push.

## Objective

Extend the existing speaker-grouped IndicContextEval CPU comparison with pinned Telegram TinyASR INT4. This is a **matched evaluation-only** comparison on the same selected utterances as Pravega, IndicConformer CTC/RNNT and SraVaani. No IndicContextEval row is used for training, pseudo-labelling, calibration, decoding selection, or model tuning.

## Dataset and selection

- Dataset: `ai4bharat/IndicContextEval`, immutable revision `d9c03758652771b6ac9dc98d06a5ba6e15c6bd5a`, CC BY 4.0.
- Target languages: Bengali, Hindi and Odia. IndicContextEval does not include Assamese in this protocol.
- Deterministic speaker-balanced selection, at most one segment per available `code_mixing × speech_style` stratum per speaker, fixed seed, maximum speaker cap inherited from the parent protocol.
- Both Read and Extempore speech are retained and reported separately. Code-mixed and native-only subsets are reported separately.
- Primary reference: `reference_text_no_tags` with the existing per-segment 2× WER error cap; surface-form sensitivity reference remains `reference_text_no_brackets`.
- Results remain separate from FLEURS, Common Voice, NortheastBench and eQOURSE. Do not pool metrics across datasets.

## TinyASR integration

- Weights: `TelegramMessenger/TinyASR@fd84d0d9d53869464859e521b7e783ddae89f056`.
- Runtime: `dkaraush/tinyasr@c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, C API v10.
- Backend: pinned INT4 packs, CPU-only persistent Rust runner, beam 4, explicit language code.
- Pack reuse: Bengali uses `bn.tzf.gz`; Hindi uses `hi-mr-ur.tzf.gz`; Odia uses the shared `gu-bn-pa-si-or-as.tzf.gz`. One runner is loaded per pack and reused across selected utterances.
- All downloaded model/VAD archive SHA-256 hashes are verified before decompression. The audio, references and hypotheses remain local to the runner.

## Metrics and safeguards

- Same utterance/audio hashes for every candidate.
- Per-language and macro/micro WER/CER; separate native-only and surface-form metrics; Read/Extempore and code-mixing slices.
- Paired speaker-cluster bootstrap against Pravega by language and macro average.
- Latency, real-time factor, model load times, and run-specific CPU settings.
- Artifacts omit speaker IDs, demographics, raw audio, reference strings and model hypotheses.
- No publisher TEST split or held-out DiarBench data is accessed.
- Keep TinyASR non-default and research-only.

## Licensing

The upstream model-weight licensing declarations remain inconsistent between the pinned README and current Hub metadata. The research runner reports this conflict and must not be used to redistribute or package weights until the publisher clarifies the applicable license. The runtime library has a separate Apache-2.0 declaration.

## Interpretation

IndicContextEval contains read and extempore utterances, but it is not a natural two-speaker turn-taking benchmark. It offers a larger speaker-aware contextual/code-mixing evaluation than the 41-segment eQOURSE smoke test, especially for extempore speech. It does not replace the frozen Indic DiarBench evaluation or prove noisy-field performance.
