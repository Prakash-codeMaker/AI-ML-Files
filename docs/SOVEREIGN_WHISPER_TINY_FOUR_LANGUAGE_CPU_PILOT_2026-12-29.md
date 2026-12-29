# SOVEREIGN — Whisper-Tiny four-language CPU fine-tuning smoke test

Date: 29 December 2026

## Outcome

The first end-to-end CPU fine-tuning job completed using an openly accessible 37.8M-parameter Whisper-Tiny base model and the public FLEURS training split. It produced a checkpoint artifact and evaluated a small development sample that was excluded from SOVEREIGN's earlier exposed validation sample.

The experiment is useful as a pipeline smoke test: it proves that a small supervised update can run on CPU, save a checkpoint and improve the small DEV metrics. It is **not** a competitive recognizer. The post-finetuning macro WER is still **99.23%**, so the checkpoint must not be used for default or preview routing.

## Pinned inputs and protocol

- Base model: `openai/whisper-tiny`, pinned to revision `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`.
- Base parameter count: 37.8M.
- Base model license: Apache-2.0; preserve the upstream attribution and license notice in any redistribution.
- Dataset: `google/fleurs`, pinned to revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, CC BY 4.0.
- Training source: publisher TRAIN only, 64 examples per language (256 total).
- Development: publisher VALIDATION only, 16 previously unexposed examples per language (64 total).
- The 30-per-language validation examples used in earlier SOVEREIGN model comparisons were explicitly excluded from this DEV sample.
- Publisher TEST was not loaded or accessed.
- The Odia `<|or|>` language token is newly initialized and experimental.
- No raw audio or transcripts are uploaded in the workflow artifact; the artifact contains the checkpoint, attribution and numerical metrics.

## Training settings

| Setting | Value |
|---|---:|
| Device | CPU only |
| CPU threads | 2 |
| Optimizer updates | 80 |
| Batch size | 4 |
| Learning rate | `2e-5` |
| Mean training loss | 1.705 |
| Final training loss | 1.390 |
| Runtime | 543.63 seconds |

This is deliberately a small smoke experiment. It is not a tuned training recipe, and the result should not be extrapolated linearly to larger training runs.

## Development metrics

| Metric | Before fine-tuning | After fine-tuning | Change |
|---|---:|---:|---:|
| Macro WER | 120.90% | 99.23% | 21.67 pp lower |
| Macro CER | 140.46% | 86.42% | 54.03 pp lower |
| Micro WER | 119.92% | 98.99% | 20.93 pp lower |
| Micro CER | 140.63% | 86.61% | 54.02 pp lower |

Post-finetuning per-language DEV WER:

| Language | DEV clips | WER |
|---|---:|---:|
| Assamese | 16 | 102.24% |
| Bengali | 16 | 99.63% |
| Hindi | 16 | 95.04% |
| Odia | 16 | 100.00% |

WER close to or above 100% means this model is still making roughly one or more word errors per reference word on average under the chosen scoring setup. The numerical improvement is real within this small matched DEV sample, but the absolute error rate is far too high for practical transcription.

## Interpretation

1. **Training pipeline:** the CPU runner successfully fine-tuned, evaluated and saved an artifact. This is an engineering milestone, not a model-quality milestone.
2. **Accuracy:** post-finetuning WER remains unacceptable. Do not add this checkpoint to SOVEREIGN's user-facing routing.
3. **Tokenization and language control:** the new Odia token needs dedicated inspection. Before a longer run, audit each language/task prefix, tokenizer vocabulary coverage, target labels, decoding settings and Unicode normalization.
4. **Training scale:** 80 optimizer steps on 64 examples per language are only a smoke test. A step-count sweep may be informative only after the tokenization and decoding audit; do not simply launch a much larger job.
5. **Architecture choice:** keep Whisper-Tiny as a small baseline, but continue evaluating an encoder-oriented multilingual student (Conformer/Zipformer CTC plus RNNT/TDT heads) against the current CPU teachers. Do not assume that increasing Whisper-Tiny training alone will deliver a compact frontier model.

## Reproducibility

- [GitHub Actions training run 52530861487](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52530861487)
- [Training implementation and test PR #13](https://github.com/Prakash-codeMaker/AI-ML-Files/pull/13)
- The workflow used the pinned revisions above, two CPU threads and a deterministic data selection. It did not use gated assets, paid compute, a hosted transcription API or any Google Cloud credentials.

## Decision

Retain this checkpoint as **experimental / not routeable**. Keep its code and numerical evidence for reproducibility, but do not describe it as a competitive Indic ASR model. The next student experiment should begin with an audited tokenizer/language-conditioning path and a legally cleared, speaker-disjoint training manifest, with all final model selection performed on DEV and a sealed speaker-disjoint test kept untouched.
