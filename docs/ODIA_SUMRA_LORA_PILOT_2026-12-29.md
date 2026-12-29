# Odia matched SumRA vs LoRA training pilot — 29 December 2026

## Result classification

**Real training completed:** one-seed, 40-update CPU adaptation pilot on real Odia FLEURS audio.  
**Outcome:** no statistically supported WER or grapheme-CER improvement over the frozen base.  
**Decision:** do not promote SumRA or LoRA as an improved SOVEREIGN model based on this run.

This is a read-speech engineering pilot, not a speaker-disjoint evaluation and not a spontaneous-speech benchmark.

## Immutable inputs

| Item | Pinned value |
|---|---|
| Backbone | hf-audio/omniasr-ctc-300m-v2 |
| Model revision | fb9c4942543c9f3dbfa09df7d448618dd47cd1b5 |
| Loaded parameters | 325,982,768 |
| Dataset | google/fleurs |
| Dataset configuration | or_in (Odia) |
| Dataset revision | 70bb2e84b976b7e960aa89f1c648e09c59f894dd |
| Licence | CC-BY-4.0 |
| Runtime | GitHub standard CPU runner, torch 2.16.0+cpu |
| Accelerator | None; CUDA unavailable |

## Split and training contract

- 64 unique publisher TRAIN sentence IDs were sampled from 1,081 rows scanned (846 unique sentence IDs available).
- 24 unique publisher DEV sentence IDs were sampled from 392 rows scanned (147 unique sentence IDs available).
- 50 publisher TEST recordings were read only after both adapters had been trained and frozen.
- There was zero overlap in sentence IDs, normalized transcripts and source-audio hashes between sampled TRAIN/DEV and TEST rows.
- Both arms used the same 64 training sentence rows and order, seed 13, 40 AdamW updates, batch size 1, learning rate 1e-4, zero weight decay and gradient clipping at norm 1.
- Both arms had exactly 3,244,032 trainable parameters (132 wrapped linear modules; 0.9952% of the backbone).
- The CTC head, subsampling stack and every non-adapter parameter remained frozen.
- Test bootstrap resampling used 46 publisher sentence-ID groups from 50 recordings, 2,000 paired sentence-group bootstrap replicates.

## Test results

| Method | Micro WER | Grapheme CER | WER delta vs base | Grapheme-CER delta vs base |
|---|---:|---:|---:|---:|
| Frozen base | 54.30% | 20.68% | — | — |
| SumRA | 57.82% | 22.20% | +3.52 pp | +1.52 pp |
| LoRA | 53.58% | 20.20% | -0.73 pp | -0.48 pp |

Paired sentence-group bootstrap 95% intervals for adapted-minus-base:

| Method | WER delta 95% CI | Grapheme-CER delta 95% CI |
|---|---:|---:|
| SumRA | 0.00 to +7.26 pp | -1.11 to +3.90 pp |
| LoRA | -3.08 to +1.56 pp | -1.91 to +0.96 pp |

Both intervals cross zero or touch zero. The LoRA point estimate is slightly better than base, but the uncertainty interval includes no improvement and modest degradation. SumRA's point estimates are worse than base. There is no statistical basis to call either method a quality win.

## DEV and optimization diagnostics

| Method | DEV WER | DEV grapheme CER | Mean loss, first 5 updates | Mean loss, last 5 updates |
|---|---:|---:|---:|---:|
| SumRA | 60.35% | 20.55% | 0.8643 | 1.0223 |
| LoRA | 58.35% | 18.43% | 0.9297 | 1.1300 |

Both arms' first-five to last-five training-loss means increased rather than decreased. In the earlier failed-reload attempt, SumRA gradient norms were substantially larger than LoRA's under the same nominal learning rate and clipping threshold. That suggests an adapter-scale/optimization mismatch worth measuring, but this is only a diagnostic hypothesis; the current report does not contain complete per-step gradient histories.

Do not retune on the already-opened TEST set. A sensible follow-up is a DEV-only learning-rate and initialization-scale sensitivity analysis with equal search budget for SumRA and LoRA, followed by a new untouched speaker-grouped test source.

## Was the test sample the same as the earlier frozen-base baseline?

The pilot used the same fixed Odia sample seed formula and the same 50 publisher sentence IDs as the earlier four-language baseline. An independent local comparison confirmed:
- 50/50 publisher sentence IDs match in the same order.
- 50/50 frozen-base hypotheses match exactly.
- 50/50 normalized references match after applying the training script's NFC/casefold/punctuation-removal policy.
- The unnormalized reference strings differed in some punctuation and spacing, but normalized text was identical.

The training report itself did not include per-row source-audio hashes, so the exact audio-byte equality cannot be cryptographically re-established from the two compact reports alone. The identical sentence IDs, normalized references and deterministic base predictions strongly support that this was the same sample; it is explicitly a **paired follow-up to an already inspected TEST sample**, not a new blind final test.

## What this does and does not prove

It proves:
- A real 325.98M pretrained OmniASR CTC checkpoint can be loaded and fine-tuned on a free CPU runner.
- The real SumRA and LoRA adapter states can be trained, saved and reloaded onto the pinned base.
- A matched-parameter one-seed Odia training experiment can be run with split-overlap checks and paired sentence-group uncertainty.
- In this 40-update setting, the adapters did not show a statistically supported quality gain.

It does not prove:
- That SumRA is generally inferior to LoRA.
- That LoRA cannot improve Odia given more data, better normalization or a properly tuned optimizer.
- Speaker-independent or spontaneous-speech generalization.
- Performance improvements in Assamese, Bengali, Hindi or other languages.
- A result for the original SOVEREIGN PRISM 0.2.6 kernel.
- Any production, real-time or competitor-superiority claim.

## Artifacts and verification

- Successful training/evaluation run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52460418517
- Duplicate successful run from the immediately preceding commit: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52460369722
- Compact report and adapter-only checkpoints are available in the run artifact named sovereign-odia-matched-sumra-lora-training-pilot.
- No audio or base-model weights were uploaded in the artifact.
- Latest protocol CI (48 tests): https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52460442422

## Recommended next experiment

1. Preserve this TEST result as a completed paired follow-up; do not use it for hyperparameter selection.
2. On TRAIN/DEV only, test two or three learning-rate/initialization-scale settings for each method with identical tuning budgets.
3. Record per-step loss, pre-clip and post-clip gradient norms, clip frequency, gradient-to-parameter ratio, optimizer state norm and DEV WER/CER.
4. Choose no method unless DEV behavior is stable and multiple seeds agree.
5. Repeat the selected method on a new speaker-grouped Odia corpus or another untouched legal dataset split.
6. Only then run a three-seed comparison, and compare against a strong language-specialist checkpoint as well as the frozen OmniASR base.

The result is a useful negative/neutral scientific signal: the current low-budget, one-seed SumRA and LoRA controls do not yet solve Odia's measured recognition gap.


## Duplicate same-seed run check

A second successful workflow invocation on the same commit sequence used the same seed, data revisions, TRAIN/DEV/TEST split and 40-update budget. It is a repeatability check, **not an independent seed**.

| Method | Primary run WER / grapheme CER | Duplicate run WER / grapheme CER |
|---|---:|---:|
| Frozen base | 54.30% / 20.68% | 54.30% / 20.68% |
| SumRA | 57.82% / 22.20% | 57.62% / 21.87% |
| LoRA | 53.58% / 20.20% | 53.58% / 20.20% |

The frozen-base and LoRA metrics reproduced exactly. SumRA shifted slightly between same-seed invocations, while remaining worse than the frozen base on both metrics. This is a warning to inspect numerical determinism and SVD initialization reproducibility before scaling SumRA experiments. It does not change the main conclusion: no statistically supported adapter gain has been established.

Duplicate run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52460369722
