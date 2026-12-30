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


## Completed run and results — 30 December 2026

Run: [52721515888](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52721515888)  
Artifact: [speaker-grouped metrics and privacy-preserving provenance](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52721515888/artifacts/18230489804)  
Artifact SHA-256: `64f7f394c2a3ce24bf8dc4afff3fe0bb6f884087cdbcc4a49bd4736dfc82bd5a`

The matched evaluation completed successfully with 228 segments from 79 speakers: Bengali 89 segments/30 speakers, Hindi 81/30, and Odia 58/19. It includes Read and Extempore speech and code-mixed/native-only slices. Every model saw the same selected audio. Two thousand speaker-cluster bootstrap replicates were used.

### Aggregate comparison

Primary metric is macro mean of language-level native WER, with the established per-segment 2× WER error cap. A positive bootstrap improvement means lower WER than Pravega.

| System | Macro native WER | Macro native CER | Mean latency | Mean RTF |
|---|---:|---:|---:|---:|
| Pravega beam + LM | 18.30% | 5.47% | 3.76 s | 0.314 |
| IndicConformer INT8 CTC | 17.78% | 5.02% | 2.02 s | 0.166 |
| IndicConformer INT8 RNNT | **17.06%** | 5.11% | 2.23 s | 0.184 |
| SraVaani 1.5 community GGUF Q8 | 24.02% | 17.06% | 2.50 s | 0.205 |
| Telegram TinyASR INT4 | 20.98% | 11.21% | **0.89 s** | **0.073** |

### Paired speaker-cluster bootstrap against Pravega

| Candidate | Mean macro WER improvement | 95% CI | Interpretation |
|---|---:|---:|---|
| IndicConformer RNNT | +1.26 pp | +0.42 to +2.08 pp | Aggregate improvement supported by interval |
| IndicConformer CTC | +0.50 pp | −0.39 to +1.37 pp | Direction favourable; interval includes zero |
| TinyASR INT4 | −2.68 pp | −4.62 to −0.98 pp | Aggregate accuracy significantly worse |
| SraVaani Q8 GGUF | −5.73 pp | −7.44 to −4.00 pp | This specific community conversion underperforms |

### Per-language findings

| Language | Pravega WER | RNNT WER | TinyASR WER |
|---|---:|---:|---:|
| Bengali | 17.54% | **15.19%** | 15.68% |
| Hindi | 16.31% | **14.34%** | 25.00% |
| Odia | **21.04%** | 21.65% | 22.26% |

RNNT's aggregate improvement comes from Bengali and Hindi; Odia remains a regression, with its paired interval crossing zero. TinyASR slightly improves Bengali, but has a material Hindi regression (+8.66 pp vs Pravega) and a smaller Odia regression. Its speed is attractive, but this result disqualifies the current TinyASR INT4 model as the accuracy teacher or flagship for these three-language contextual conditions.

Code-mixed speech is harder for all candidates. For TinyASR, native WER was 24.33% in the code-mixed subset versus 15.52% in native-only speech. RNNT was 18.30% versus 13.11%. Both Read and Extempore slices are reported in the artifact; neither should be pooled with FLEURS.

### Decision

1. Prioritize the IndicConformer RNNT decoder path as the current best tested accuracy baseline for Bengali/Hindi/Odia contextual speech.
2. Keep CTC as a lower-latency ablation; it has lower latency and CER in this sample, but no supported macro WER win over Pravega.
3. Do not train the SOVEREIGN flagship from TinyASR consensus alone. TinyASR can still be a speed/quantization teacher for a separate micro student, but only with language- and domain-specific filtering; its Hindi output should be excluded from student targets until independently corrected.
4. Treat Odia as the first clear data/decoder gap. Collect more verified Odia extempore/code-mixed gold, investigate tokenization and reference policy, and do not mask the regression with an aggregate score.
5. Reproduce these findings on a fresh, speaker-disjoint natural-speech DEV set before model selection. This 228-segment selected subset is small and does not include Assamese or full multi-speaker turn-taking conversations.
6. Do not substitute this community SraVaani GGUF Q8 result for the official gated SraVaani 1.5 checkpoint. The official model has not yet been downloaded or independently measured here.

This evaluation did not use IndicContextEval for training, pseudo-labeling, calibration, decoder selection, routing or tuning. Its artifacts exclude speaker IDs, demographics, audio, reference text and hypotheses.
