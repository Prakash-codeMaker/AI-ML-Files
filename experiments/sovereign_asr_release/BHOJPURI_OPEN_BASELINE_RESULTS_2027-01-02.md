# SOVEREIGN Bhojpuri ASR — Audited Independent Open Baseline

**Run date:** 2 January 2027  
**Original inference run:** [GitHub Actions 53275321066](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53275321066)  
**Original artifact:** `SOVEREIGN-Bhojpuri-Open-Baseline` (ID `18455759068`)  
**Audited result bundle:** `SOVEREIGN-Bhojpuri-Open-Baseline-Audited.zip`

## Audited result

An int8 ONNX Bhojpuri-tuned Whisper-small checkpoint completed inference on all 49 speaker-held-out test recordings from 27 speakers. During scoring, one reference contained only the annotation `<unintelligible>`; it has no lexical ground truth. That prediction is retained in the prediction CSV and explicitly flagged, but excluded from WER/CER. Metrics below use the 48 scorable recordings.

| Metric | Estimate | 95% speaker-cluster bootstrap CI |
|---|---:|---:|
| Micro WER | **61.09%** | 54.92–67.09% |
| Macro WER | **64.74%** | 58.72–71.29% |
| Micro CER | **36.92%** | 31.45–42.10% |
| Macro CER | **39.63%** | 34.15–45.17% |

Scored cohort: 48 utterances, 27 speakers, 1,069 reference words, 653 word edits, 3,407 reference graphemes, and 1,258 grapheme edits. The excluded row is `bhojpuri-cca20f720a8601617ad6`; the model produced 10 words / 36 graphemes for it, which remain visible in the output but do not enter accuracy denominators.

The earlier unfiltered 49-row aggregates (62.02% micro WER and 37.98% micro CER) are superseded for accuracy reporting because they counted an annotation-only empty reference as a scored transcript.

## Runtime

| Measure | Result |
|---|---:|
| Test recordings inferred | 49 |
| Test speakers | 27 |
| Audio processed | 420.516 seconds |
| Inference wall time | 106.81 seconds |
| Real-time factor | 0.254 |

Runtime was measured with CPU ONNX Runtime through `onnx-asr`. No GPU or paid compute was used.

## Dataset and split

Source dataset: [AI4Bharat Rural Women ASR Dataset v2](https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2), Bhojpuri subset, CC-BY-4.0.

The corrected pilot contains 500 chunk-aligned clips, 214 speakers, and approximately 1.1989 hours of audio. The deterministic speaker-disjoint partition:

| Partition | Clips | Speakers | Hours |
|---|---:|---:|---:|
| Train | 400 | 165 | 0.9653 |
| Dev | 51 | 22 | 0.1167 |
| Test | 49 | 27 | 0.1168 |

No speaker overlaps across train/dev/test. Only the 49 test recordings were decoded. Audio is not included in the result bundle.

## Model and decoding

- Model: [OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx](https://huggingface.co/OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx)
- Pinned revision: `f27c7d4a70c7faf3f161a3873b7eed1b4b3b40f0`
- Variant: int8
- Language argument: `hi`. Whisper has no dedicated Bhojpuri language token; this checkpoint documents Hindi as the nearest supported language hint.
- Runtime: `onnx-asr` with CPU ONNX Runtime.
- Inference only: no fine-tuning or weight changes.

The model card documents repetitive syllables and duplicate English-gloss errors in its sample. This is an external baseline, not a newly trained SOVEREIGN checkpoint.

## Scoring and uncertainty

Reference normalization strips angle-bracket annotation tags, applies Unicode NFC and case-folding, converts punctuation to spaces, and collapses whitespace. No transliteration or diacritic removal is applied. WER is computed over words; CER uses Unicode grapheme clusters.

The 95% intervals use 10,000 deterministic percentile-bootstrap resamples (seed `20270102`). Whole speakers, rather than individual utterances, are sampled with replacement; all scorable clips from a selected speaker move together. This accounts for within-speaker clustering better than an utterance-level bootstrap.

No human reference re-annotation or adjudication was performed. The 500-clip dataset and 49-clip test set are pilot-sized, so these results are not representative population estimates.

## Interpretation

The **61.09% micro WER / 36.92% micro CER** indicate substantial remaining recognition error on this pilot. This fallback is not yet sufficiently accurate for a high-confidence Bhojpuri transcription claim. It provides an executable, reproducible baseline and a concrete error profile for further work; it does not show that SOVEREIGN outperforms Sarvam Saaras, Gemini, or Indic-Transcribe Core.

## Official Indic-Transcribe Core status

**NOT RUN.** The gated Core tokenizer and official `itdb` preflight were not executed. The user's reported access request did not provide a verified tokenizer cache or a usable Core credential in the run environment. This independent baseline must not be presented as an official Core result.

## Reproducibility and attribution

- Dataset: [AI4Bharat Rural Women ASR Dataset v2](https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2)
- Dataset paper: [Joshi et al. (2025)](https://arxiv.org/abs/2506.09653)
- Model: [OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx](https://huggingface.co/OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx)
- Original inference workflow: [GitHub Actions run 53275321066](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53275321066)

The audited bundle contains `summary.json`, `predictions.csv`, `per_sample_metrics.csv`, this audit report, and attribution. No WAV audio is included.
