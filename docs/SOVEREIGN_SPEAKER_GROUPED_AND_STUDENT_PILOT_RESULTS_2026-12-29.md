# SOVEREIGN — Speaker-grouped IndicContextEval and CPU student pilot results

Date: 2026-12-29

## Executive result

The strongest new evidence in this update is the IndicContextEval speaker-cluster benchmark. On a deterministic evaluation-only subset of **228 segments from 79 speakers** across Bengali, Hindi and Odia, IndicConformer INT8 RNNT achieved **17.06% macro native WER**, compared with **18.30%** for Pravega beam. The paired 2,000-replicate speaker-cluster bootstrap estimates a **1.26 percentage-point improvement** (95% CI **[0.42, 2.08] pp**).

This is a statistically supported improvement on this selected three-language benchmark, not a claim of overall ASR leadership. The result does not cover Assamese, and Odia remains a weakness: RNNT's Odia point estimate is slightly worse than Pravega's.

The same update includes a first independent low-cost student-training smoke test using Whisper-Tiny on CPU. It improved substantially on the small DEV set, but its post-finetuning macro WER remains **99.23%**. That checkpoint is not suitable for routing or release.

## 1. IndicContextEval speaker-grouped evaluation

### Dataset and protocol

- Dataset: [AI4Bharat IndicContextEval](https://huggingface.co/datasets/ai4bharat/IndicContextEval), pinned revision `d9c03758652771b6ac9dc98d06a5ba6e15c6bd5a`.
- License declared by the dataset: CC BY 4.0. Preserve attribution.
- README reference: [AI4Bharat README at pinned commit](https://github.com/AI4Bharat/IndicContextEval/blob/fe8f683740d6b3d814d8f671d9786ddc37da47c5/README.md).
- Languages available in this experiment: Bengali, Hindi and Odia. IndicContextEval does not provide Assamese.
- The benchmark has language-named public evaluation splits rather than a publisher-defined train/dev/test division. The selected rows were evaluation-only; they were not used for training, tuning or threshold selection.
- Sampling seed: `20261229`; maximum 30 speakers per language; at most one utterance per available `code_mixing × speech_style` stratum per speaker.
- Primary score: native-script `reference_text_no_tags`, SOVEREIGN NFC/casefold/punctuation normalization and a per-segment 2× WER error cap. This is not claimed to reproduce the paper's Indic NLP Library normalization exactly.
- Surface-form scores use `reference_text_no_brackets` separately; they are not mixed with the native-script primary score.
- Uncertainty: paired speaker-cluster bootstrap, 2,000 replicates within each language. Positive improvement means the candidate has lower WER than Pravega.

| Language | Speakers | Segments | Code-mixed | Read | Extempore |
|---|---:|---:|---:|---:|---:|
| Bengali | 30 | 89 | 50 | 56 | 33 |
| Hindi | 30 | 81 | 46 | 51 | 30 |
| Odia | 19 | 58 | 31 | 38 | 20 |
| **Total** | **79** | **228** | **127** | **145** | **83** |

Speaker identifiers were held in memory for sampling and bootstrap only. No speaker IDs, demographics, source audio, reference transcripts or model hypotheses are included in the artifact.

### Matched results

All four systems processed the same selected segments.

| Model | Macro native WER | Micro native WER | Macro native CER | Mean latency | Mean RTF |
|---|---:|---:|---:|---:|---:|
| Pravega beam | 18.30% | 17.84% | 5.47% | 3.00 s | 0.251 |
| IndicConformer INT8 CTC | 17.78% | 17.17% | **5.02%** | **1.40 s** | **0.120** |
| **IndicConformer INT8 RNNT** | **17.06%** | **16.33%** | 5.11% | 1.97 s | 0.172 |
| SraVaani 1.5 Q8_0 GGUF | 24.02% | 23.93% | 17.06% | 1.38 s | 0.113 |

The latency/RTF values are from this four-thread CPU workflow and should not be treated as universal laptop measurements. The CTC head is the fastest of the higher-accuracy candidates; RNNT is the current quality-first candidate on this benchmark.

### Per-language native WER

| Language | Pravega | IndicConformer CTC | IndicConformer RNNT | SraVaani Q8_0 |
|---|---:|---:|---:|---:|
| Bengali | 17.54% | 16.78% | **15.19%** | 22.86% |
| Hindi | 16.31% | 15.08% | **14.34%** | 24.41% |
| Odia | **21.04%** | 21.48% | 21.65% | 24.78% |

### Speaker-cluster bootstrap versus Pravega

| Candidate | Mean macro WER improvement | 95% CI | Interpretation |
|---|---:|---:|---|
| IndicConformer INT8 CTC | +0.50 pp | [-0.39, +1.37] | Not statistically decisive |
| **IndicConformer INT8 RNNT** | **+1.26 pp** | **[+0.42, +2.08]** | Interval excludes zero on this sample |
| SraVaani 1.5 Q8_0 | -5.73 pp | [-7.44, -4.00] | Significantly worse WER on this sample |

RNNT's language-level changes are informative:

| Language | Mean WER improvement | 95% CI |
|---|---:|---:|
| Bengali | +2.38 pp | [+1.03, +3.82] |
| Hindi | +2.00 pp | [+0.84, +3.18] |
| Odia | -0.61 pp | [-2.43, +1.17] |

This is not uniform language coverage performance: the measurable RNNT gain is in Bengali and Hindi, while Odia has no established gain. SraVaani Q8_0 is fast, but the WER and CER regressions make it unsuitable as the accuracy-first route based on this comparison.

### Error slices

The primary benchmark also shows the gap between code-mixed and non-code-mixed speech. For RNNT, native WER was 18.30% on 127 code-mixed segments and 13.11% on 101 non-code-mixed segments. It was 14.04% on 145 Read segments and 20.40% on 83 Extempore segments. These are descriptive slices of this selected sample, not independent significance tests.

### Run integrity and repeat

- Original workflow: [GitHub Actions run 52524831906](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52524831906).
- Metrics artifact: [speaker-grouped benchmark artifact](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52524831906).
- The benchmark routine completed and wrote a summary whose internal status is `completed`. The workflow then failed in final console-summary serialization because the wrapper referenced a stale aggregate key (`native_wer_clamped_2x`) rather than the model-level macro/micro keys. The metrics artifact was successfully uploaded.
- The exporter was corrected on the speaker-evaluation branch; corrected workflow run [52551984895](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52551984895) was in progress when this note was prepared. Treat the first artifact as recovered completed inference, not as a green workflow. Replace this qualification after the corrected run is complete and its artifact is checked.

## 2. Expanded FLEURS validation replication

The 100-clip-per-language CPU replication is separate from the speaker-grouped evaluation above.

- Dataset: [Google FLEURS](https://huggingface.co/datasets/google/fleurs), immutable revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, publisher validation split, CC BY 4.0.
- 100 clips per language, 400 Pravega clips total; deterministic seed `20261229`.
- FLEURS rows in this conversion do not expose reliable speaker IDs. Bootstrap groups are sentence IDs, not speakers.
- No publisher TEST examples were accessed.

| System | Coverage | Macro WER | Micro WER | Mean RTF |
|---|---|---:|---:|---:|
| Pravega beam | 4/4 | 20.05% | 19.84% | 0.249 |
| SraVaani Sherpa INT8 | Bengali + Hindi only | 21.59% on the shared two-language subset | 21.44% | 0.117 |

On the 200 exact Bengali/Hindi clips shared by both systems, the paired sentence-group bootstrap for Pravega-minus-SraVaani is **-3.88 pp**, 95% CI **[-6.03, -1.93] pp**. SraVaani is faster but materially worse in WER and CER on this conversion. Do not report a four-language SraVaani aggregate: this conversion does not cover Assamese or Odia.

Evidence: [GitHub Actions run 52519216815](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52519216815).

## 3. First independent CPU student-training smoke test

The project has now completed a small end-to-end student fine-tuning experiment without gated datasets, gated model access, API keys or paid compute.

- Base model: `openai/whisper-tiny`, pinned revision `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`, 37.8M parameters, Apache-2.0.
- Dataset: FLEURS revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, CC BY 4.0.
- Training data: 64 publisher TRAIN examples per language (256 total).
- DEV: 16 previously unexposed validation examples per language (64 total). The prior 30-per-language validation sample used by SOVEREIGN was explicitly excluded.
- Training: CPU-only, two threads, 80 optimizer steps, batch size 4, learning rate `2e-5`, approximately 544 seconds.
- Publisher TEST was not loaded.
- Odia uses a newly initialized `<|or|>` language token and remains particularly experimental.

| DEV metric | Before fine-tuning | After fine-tuning |
|---|---:|---:|
| Macro WER | 120.90% | 99.23% |
| Macro CER | 140.46% | 86.42% |

The point estimate improved by 21.67 WER points and 54.03 CER points, but post-finetuning WER remains close to 100%. The checkpoint is therefore **not routeable and not a usable product model**. This pilot demonstrates that the CPU training pipeline can complete and produce a reproducible artifact; it does not demonstrate competitive accuracy.

Evidence: [GitHub Actions run 52530861487](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52530861487).

Before investing in longer training, the next engineering checks should verify language/task prompt IDs, target-tokenization and decoding, Unicode normalization, and per-language token coverage. Then compare a small, controlled step-count/learning-rate sweep against an encoder-based student initialized for multilingual acoustic transfer. Keep all selection on the new DEV partition and reserve a speaker-disjoint natural-speech test for final model selection. Do not infer that simply extending the current Whisper-Tiny run will yield a useful model.

## 4. Current engineering decision

1. **Keep IndicConformer RNNT as the leading quality-first CPU candidate for Bengali/Hindi natural speech**, pending successful rerun and independent evaluation on more recordings. It is not yet the universal default.
2. **Keep IndicConformer CTC as the latency-first accuracy candidate.** It had the strongest CER and speed in this benchmark; its macro WER bootstrap interval crosses zero.
3. **Do not promote SraVaani Q8_0 as accuracy-first.** It remains a speed reference only until its decoding/runtime and natural-speech accuracy are improved.
4. **Do not promote Whisper-Tiny.** Its first CPU training checkpoint remains far from acceptable WER.
5. Expand speaker-grouped conversational evaluation to Assamese and more independent recordings, then build a locked, speaker-disjoint multi-domain test. Continue to report language-specific results and confidence intervals; do not pool FLEURS, eQOURSE and IndicContextEval into one score.
6. Keep CPU measurements honest: record model load time, peak RSS, artifact/model size, thread count, RTF and long-form behavior on ordinary consumer hardware before claiming an 8 GB laptop deployment.

No global claim against Gemini, Sarvam or all Indian-language ASR systems follows from these runs. No gated checkpoint or gated corpus terms were accepted, no paid API was called, and no changes were made to `main`.
