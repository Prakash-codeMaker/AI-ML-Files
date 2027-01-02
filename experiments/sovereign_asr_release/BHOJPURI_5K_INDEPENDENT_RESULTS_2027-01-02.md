# SOVEREIGN Bhojpuri — 5,000-clip speaker-independent evaluation

**Date:** 2 January 2027  
**Status:** completed successfully — inference-only external baseline  
**Workflow:** [GitHub Actions run 53279222473](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53279222473)  
**Artifact:** [SOVEREIGN-Bhojpuri-5k-Speaker-Independent-Evaluation](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53279222473/artifacts/18458464486)

## Executive result

The OpenVoiceOS Bhojpuri-tuned int8 Whisper-small ONNX checkpoint was evaluated on **507 held-out utterances from 30 speakers**, independently sampled after excluding every speaker present in the earlier 500-clip pilot. Four references normalized to no lexical content and were retained as flagged outputs but excluded from WER/CER. Accuracy results therefore use **503 scorable utterances**.

| Metric | Estimate | 95% speaker-cluster bootstrap CI |
|---|---:|---:|
| Micro WER | **56.34%** | 52.67–59.98% |
| Macro WER | 61.88% | 55.64–69.67% |
| Micro CER | **32.41%** | 29.58–35.34% |
| Macro CER | 36.86% | 31.29–45.07% |

Scored data: 9,849 reference words / 5,549 word edits and 31,358 reference graphemes / 10,162 grapheme edits. Confidence intervals use 10,000 deterministic percentile-bootstrap resamples (seed `20270102`) of complete speakers, not individual utterances.

## Cohort construction and leakage controls

Source: [AI4Bharat Rural Women ASR Dataset v2](https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2), Bhojpuri subset, CC-BY-4.0. The exporter uses the chunk-aligned `text` field, not the recording-level `verbatim` or `normalized` fields. WAV duration is checked against chunk-duration metadata.

| Dataset / split | Clips | Speakers | Hours |
|---|---:|---:|---:|
| New 5,000-clip cohort | 5,000 | 325 | 12.2993 |
| Train | 4,002 | 264 | 10.0113 |
| Dev | 491 | 31 | 1.1177 |
| Test | 507 | 30 | 1.1703 |

- Every one of the 214 speaker IDs present in the earlier pilot was excluded before the new sample was drawn.
- Verified speaker overlap with the earlier pilot: **zero**.
- The new train/dev/test split is speaker-disjoint, and all 5,000 exported sample IDs occur in exactly one partition.
- 24 source rows were rejected by the audio/text/duration/duplicate preflight; they are not part of the 5,000 accepted clips.
- Overall cohort mix: 3,707 extempore and 1,293 read clips; 5 districts represented.
- No WAV audio is included in the downloadable workflow artifact.

The split is explicitly provisional and speaker-disjoint; it is not an official AI4Bharat `itdb` attestation.

## Model and runtime

- Model: [OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx](https://huggingface.co/OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx)
- Revision: `f27c7d4a70c7faf3f161a3873b7eed1b4b3b40f0`
- Quantization: int8
- Runtime: `onnx-asr` with CPU ONNX Runtime
- Language hint: `hi`; the checkpoint's model card documents Hindi as its supported Whisper language argument for Bhojpuri.
- Audio evaluated: 1.1703 hours
- Inference time: 619.70 seconds
- Real-time factor: 0.147

No paid API or GPU was used. No fine-tuning or checkpoint update occurred.

## Scoring

WER is computed over whitespace-tokenized words; CER uses Unicode grapheme clusters. Normalization applies NFC, case-folding, punctuation-to-space and whitespace collapse, and removes angle-bracket annotation tags only. There is no transliteration, diacritic removal or ad hoc dialect spelling map.

Four annotation-only references normalized to empty. Their predictions are preserved and listed in `summary.json`, but these rows do not enter either numerator or denominator.

## Interpretation and claim limits

The new, larger independent sample measures **56.34% micro WER and 32.41% micro CER** for this particular external checkpoint and corpus slice. The earlier 49-clip pilot had 48 scorable references and different speakers; its score is not a valid paired comparison against this new cohort. The apparent numeric difference is descriptive, not evidence that the model improved.

This is a useful, more stable baseline, but a 56% WER still represents substantial recognition error. It does not establish superiority over Sarvam Saaras v4, Gemini, or Indic-Transcribe Core. The official gated Core tokenizer-aware `itdb` pipeline was not run.

## Next engineering gate

The verified 4,002-clip / 10.01-hour training partition is now available as a data foundation, but transcripts must undergo human review for markup tags, code-switches and dialect orthography before fine-tuning. A real adaptation run requires suitable NVIDIA CUDA hardware; CPU inference success is not evidence that training has occurred. Dev remains for model selection and test remains sealed for the next trained checkpoint.

## Reproducibility and attribution

- Dataset: [AI4Bharat Rural Women ASR Dataset v2](https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2), CC-BY-4.0
- Paper: [Joshi et al. (2025)](https://arxiv.org/abs/2506.09653)
- Model: [OpenVoiceOS Bhojpuri Whisper-small ONNX](https://huggingface.co/OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx)
- Workflow and artifact: [run 53279222473](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53279222473)

The artifact contains summary, per-sample metrics, predictions, the test manifest, split registry, split report, inventory and attribution. Audio is not bundled.
