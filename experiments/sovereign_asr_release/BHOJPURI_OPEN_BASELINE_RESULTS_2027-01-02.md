# SOVEREIGN Bhojpuri ASR — Audited Independent Open Baseline

**Run date:** 2 January 2027  
**Audited inference rerun:** [GitHub Actions 53276397215](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53276397215) — completed successfully  
**Artifact:** [SOVEREIGN-Bhojpuri-Open-Baseline](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53276397215/artifacts/18456807240) (ID `18456807240`)  
**Runner commit:** `8cdb5582d4920c058fa17bfa2cbfe8d16644c050`

## Audited result

An int8 ONNX Bhojpuri-tuned Whisper-small checkpoint completed inference on all **49** speaker-held-out test recordings from **27 speakers**. One reference contained only the annotation `<unintelligible>`; it has no lexical ground truth. Its output is preserved and flagged in the CSV, but the row is excluded from WER/CER. Accuracy metrics therefore use 48 scorable recordings.

| Metric | Estimate | 95% speaker-cluster bootstrap CI |
|---|---:|---:|
| Micro WER | **59.78%** | 53.61–65.93% |
| Macro WER | **64.19%** | 57.92–71.12% |
| Micro CER | **36.19%** | 30.80–41.58% |
| Macro CER | **39.66%** | 33.99–45.40% |

Scored cohort: 48 utterances, 27 speakers, 1,069 reference words, 639 word edits, 3,407 reference graphemes, and 1,233 grapheme edits. The unscorable row is `bhojpuri-cca20f720a8601617ad6`; the latest inference produced one grapheme for it. That hypothesis is retained but does not enter the accuracy denominators.

A prior run of this baseline produced a different output for the same pinned checkpoint and cohort. The audited rerun above is the current reportable run; this variance is a reason to preserve raw predictions and rerun metadata rather than quote only a rounded headline score.

## Runtime

| Measure | Result |
|---|---:|
| Test recordings inferred | 49 |
| Test speakers | 27 |
| Audio processed | 420.516 seconds |
| Inference wall time | 139.06 seconds |
| Real-time factor | 0.331 |

Runtime was measured with CPU ONNX Runtime through `onnx-asr`. No GPU or paid compute was used.

## Dataset and split

Source dataset: [AI4Bharat Rural Women ASR Dataset v2](https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2), Bhojpuri subset, CC-BY-4.0.

The corrected pilot contains 500 chunk-aligned clips, 214 speakers, and approximately 1.1989 hours of audio. The deterministic speaker-disjoint partition:

| Partition | Clips | Speakers | Hours |
|---|---:|---:|---:|
| Train | 400 | 165 | 0.9653 |
| Dev | 51 | 22 | 0.1167 |
| Test | 49 | 27 | 0.1168 |

No speaker overlaps across train/dev/test. Only the 49 test recordings were decoded. Audio is not included in the result artifact.

## Model and decoding

- Model: [OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx](https://huggingface.co/OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx)
- Pinned revision: `f27c7d4a70c7faf3f161a3873b7eed1b4b3b40f0`
- Variant: int8
- Language argument: `hi`. Whisper has no dedicated Bhojpuri language token; this checkpoint documents Hindi as the nearest supported language hint.
- Runtime: `onnx-asr` with CPU ONNX Runtime.
- Inference only: no fine-tuning or weight changes.

The model card documents repetitive syllables and duplicate English-gloss errors in its sample. This is an external baseline, not a newly trained SOVEREIGN checkpoint.

## Scoring and uncertainty

Reference normalization strips angle-bracket annotation tags, applies Unicode NFC and case-folding, converts punctuation to spaces, and collapses whitespace. No transliteration or diacritic removal is applied. WER is computed over words; CER uses Unicode grapheme clusters. References that normalize to empty are retained in outputs but excluded from WER/CER.

The 95% intervals use 10,000 deterministic percentile-bootstrap resamples (seed `20270102`). Whole speakers, rather than individual utterances, are sampled with replacement; all scorable clips from a selected speaker move together.

No human reference re-annotation or adjudication was performed. The 500-clip dataset and 49-clip test set are pilot-sized, so these results are not representative population estimates.

## Interpretation

The **59.78% micro WER / 36.19% micro CER** indicate substantial remaining recognition error on this pilot. This fallback is not yet sufficiently accurate for a high-confidence Bhojpuri transcription claim. It provides an executable, reproducible evaluation baseline and error profile for further work; it does not show that SOVEREIGN outperforms Sarvam Saaras, Gemini, or Indic-Transcribe Core.

## Official Indic-Transcribe Core status

**NOT RUN.** The gated Core tokenizer and official `itdb` preflight were not executed. This independent public fallback must not be presented as an official Core result.

## Reproducibility and attribution

- Dataset: [AI4Bharat Rural Women ASR Dataset v2](https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2)
- Dataset paper: [Joshi et al. (2025)](https://arxiv.org/abs/2506.09653)
- Model: [OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx](https://huggingface.co/OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx)
- Audited inference workflow: [GitHub Actions run 53276397215](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53276397215)

The result artifact contains `summary.json`, `predictions.csv`, `per_sample_metrics.csv`, and attribution. No WAV audio is included.
