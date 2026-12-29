# SOVEREIGN teacher-complementarity experiment — Run 10

**Date:** 29 December 2026  
**Source:** GitHub Actions Run 10 — https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52356969182  
**Dataset:** Google FLEURS validation, revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd  
**Coverage:** 360 unique recordings, 960 per-model transcript rows.  
**Test split accessed:** No. **Speaker IDs available:** No; all cross-validation and uncertainty estimates are clip-level.

## 1. Individual teacher results

| Teacher / decoder | Clips | Micro WER | Micro CER | Median inference |
|---|---:|---:|---:|---:|
| Pravega beam + LM | 360 | 22.07% | 8.77% | 2.461 s |
| Pravega greedy | 360 | 25.45% | 9.94% | 1.784 s |
| SraVaani 1.5 INT8 | 240 | 27.16% | 18.13% | 0.949 s |

SraVaani is significantly faster on this runner, but its FLEURS error rates are higher than Pravega beam+LM. That is a dataset-specific development observation, not a general statement about SraVaani 1.5 or its publisher benchmark.

## 2. Pairwise complementarity

| Teacher pair | Matched clips | Exact transcript agreement | A wins WER | B wins WER | Ties |
|---|---:|---:|---:|---:|---:|
| Pravega beam vs greedy | 360 | 27.2% | 160 | 43 | 157 |
| Pravega beam vs SraVaani | 240 | 6.7% | 107 | 72 | 61 |
| Pravega greedy vs SraVaani | 240 | 3.3% | 75 | 106 | 59 |

For Pravega beam+LM versus SraVaani, exact whole-clip word correctness occurred on both systems for 6 clips, only Pravega for 13 clips, and only SraVaani for 10 clips. Thus SraVaani does correct some clips that Pravega does not, despite its worse aggregate CER/WER on this sample.

## 3. Oracle ceiling

Choosing the lowest-edit recognizer separately for every clip using the reference gives an oracle lower bound of **19.36% micro WER / 7.55% micro CER** across the 360 recordings.

This is reference-informed and impossible to deploy directly. It quantifies a potential complementarity ceiling; it is not a system result.

## 4. Cross-fitted transcript voting

We implemented a simple ROVER-style experiment with progressive Levenshtein alignment and weighted voting. Model weights are estimated within each language using the other four folds; held-out fold references do not affect that fold's weights.

| Method | Micro WER | Micro CER |
|---|---:|---:|
| WER-weighted word ROVER | 22.09% | 9.05% |
| CER-weighted grapheme ROVER | 22.23% | 8.77% |
| Fold-selected best single (WER objective) | 22.44% | 9.18% |
| Fold-selected best single (CER objective) | 22.32% | 9.18% |

Paired clip-bootstrap intervals for fusion minus the fold-selected single baseline:

- WER-weighted word ROVER: WER delta −0.36 percentage points; 95% CI [−1.17, +0.28].
- CER-weighted grapheme ROVER: CER delta −0.40 percentage points; 95% CI [−1.25, +0.07].

Both intervals include zero. The observed gains are therefore not statistically decisive. We do **not** promote ROVER as a default router or claim that transcript voting improves recognition.

## 5. Decision

**Complementarity exists; deployable fusion has not been demonstrated.**

Keep the existing fixed profiles. Do not spend additional time tuning a naïve text-voting router on this same validation sample.

The higher-value direction is to exploit diversity during student training:

1. Preserve token/posterior evidence from different teacher families where accessible.
2. Compare multi-teacher sequence distillation, CTC blank/nonblank distillation, and consensus pseudo-labeling with abstention.
3. Use disagreement slices to prioritize human correction and targeted data collection.
4. Distil into a compact multilingual student and compare against frozen-base, full fine-tuning and parameter-efficient baselines.
5. Evaluate on speaker-disjoint natural speech before opening any final test set.

## 6. Required next data-engineering improvement

The prior small-model CPU benchmark already writes per-clip predictions for the 120M INT8 IndicConformer candidates on Assamese, Gujarati and Urdu, but its workflow uploaded only aggregate JSON metrics. The next benchmark revision should upload those prediction JSONL files (transcripts/metrics only, no source audio) and include the Odia specialist and broad IndicConformer hypotheses. That will let the same pairing, oracle and cross-fitted analysis quantify whether the specialist teachers add value beyond Pravega.

All findings here are FLEURS validation development evidence. The benchmark contains no speaker IDs, does not cover spontaneous/noisy/code-switched speech comprehensively, and does not establish superiority over Sarvam, Gemini or any other external system.
