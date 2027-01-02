# SOVEREIGN Bhojpuri ASR — Independent Open Baseline Report

**Run date:** 2 January 2027  
**GitHub Actions run:** [53275321066](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53275321066)  
**Artifact:** `SOVEREIGN-Bhojpuri-Open-Baseline` (ID `18455759068`)

## Result

An int8 ONNX Bhojpuri-tuned Whisper-small checkpoint completed inference on the speaker-held-out Bhojpuri test set. This is **not** Indic-Transcribe Core and is not an official `itdb` result.

| Metric | Result |
|---|---:|
| Test utterances | 49 |
| Test speakers | 27 |
| Test audio | 420.516 seconds (0.11681 hours) |
| Model inference wall time | 106.81 seconds |
| Real-time factor | 0.254 |
| Micro WER | 62.02% |
| Macro WER | 65.46% |
| Micro CER | 37.98% |
| Macro CER | 40.86% |

There are 1,069 reference words and 663 word edits; 3,407 reference graphemes and 1,294 grapheme edits. Micro metrics pool total edits and reference units; macro metrics average utterance-level rates.

## Evaluation data and split

Source dataset: [AI4Bharat Rural Women ASR Dataset v2](https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2), Bhojpuri subset, CC-BY-4.0.

The corrected pilot contains 500 chunk-aligned clips, 214 speakers, and approximately 1.1989 hours of audio. The deterministic speaker-disjoint partition was rebuilt and verified in this run:

| Partition | Clips | Speakers | Hours |
|---|---:|---:|---:|
| Train | 400 | 165 | 0.9653 |
| Dev | 51 | 22 | 0.1167 |
| Test | 49 | 27 | 0.1168 |

No speaker overlaps across train/dev/test. Only the 49 test clips were sent to the decoder. The artifact includes predictions and metrics only; audio was not uploaded.

## Model and decoding

- Model: [OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx](https://huggingface.co/OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx)
- Revision: `f27c7d4a70c7faf3f161a3873b7eed1b4b3b40f0`
- Variant: `int8`
- Language argument: `hi`. Whisper has no dedicated Bhojpuri language token; the model card recommends Hindi (`hi`) as the nearest supported token.
- Runtime: `onnx-asr` with CPU ONNX Runtime.
- No fine-tuning, weight changes, or GPU use.

The model card documents repeated syllables and duplicated English glosses in its example output. Treat this checkpoint as an external baseline, not a high-accuracy reference. See the [checkpoint model card](https://huggingface.co/OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx).

## Scoring

Reference normalization:
1. Strip angle-bracket annotation tags only.
2. Apply Unicode NFC and case-fold.
3. Convert punctuation to spaces.
4. Collapse whitespace.
5. Score word edits for WER and Unicode grapheme edits for CER.

No transliteration or diacritic removal was applied. Original reference text is preserved alongside the scored form in `predictions.csv`.

## Interpretation

The observed **62.02% micro WER / 37.98% micro CER** indicates substantial remaining recognition error on this small held-out pilot. This is evidence that the external Bhojpuri Whisper-small checkpoint is not sufficiently accurate on this data slice without further work; it is not a measurement of Indic-Transcribe Core.

This is only 49 utterances from 27 speakers, so it is a pilot estimate rather than a representative population benchmark. No confidence interval or human reference re-annotation was performed. Annotation tags were not removed from the source data—only omitted for scoring.

## Official Indic-Transcribe Core status

**NOT RUN.** The Core tokenizer and official `itdb` preflight were not executed. Although the user reported submitting the Hugging Face gated-model access request, this run had no authorized Core tokenizer cache or usable Core credential. The managed Hugging Face job endpoint returned HTTP 429 during access verification. This independent public baseline must not be presented as an official Core pass.

## Reproducibility

The GitHub Actions workflow is [here](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53275321066). It pins the external model revision and stores `summary.json`, `predictions.csv`, `per_sample_metrics.csv`, and `ATTRIBUTION.txt`. Artifact retention is seven days from 2 January 2027.
