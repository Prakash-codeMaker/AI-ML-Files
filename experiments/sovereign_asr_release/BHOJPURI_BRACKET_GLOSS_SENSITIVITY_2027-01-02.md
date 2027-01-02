# Bhojpuri square-bracket glossary sensitivity analysis

**Date:** 2 January 2027  
**Status:** diagnostic analysis of the existing 5k speaker-independent test predictions  
**Primary policy:** strict project normalizer; bracketed text retained  
**Model:** `OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx`, revision `f27c7d4a70c7faf3f161a3873b7eed1b4b3b40f0`

## Motivation

The current cohort's chunk-level `text` targets sometimes contain square-bracketed Latin forms, for example `कार्ड [Card]` or `फ्रीचार्ज [Freecharge]`. The public dataset card describes `text` as the text transcribed for the audio chunk, but it does not define the square-bracket convention. The paper describes two-tier annotation and Bhojpuri transcription guidelines, while the public AI4Bharat/Sruti README points to a placeholder `[Link]` for the guidelines document. Therefore, no bracketed text is silently deleted or declared non-spoken by this analysis.

## Held-out results

The test manifest contains 507 utterances, with 503 scorable references. **150 of the 503 scorable references (29.82%)** contain a Latin term inside square brackets.

| Subset / scoring policy | Utterances | Micro WER | Micro CER |
|---|---:|---:|---:|
| All scorable rows — strict primary scoring | 503 | **56.34%** | **32.41%** |
| Bracketed-Latin subset — strict scoring | 150 | 54.23% | 33.43% |
| No bracketed-Latin subset — strict scoring | 353 | 57.50% | 31.82% |
| All rows — diagnostic removing square-bracketed spans from both sides | 503 | 58.27% | 34.70% |

Strict aggregate counts: 5,549 word edits / 9,849 reference words; 10,162 grapheme edits / 31,358 reference graphemes.

Diagnostic aggregate counts: 5,484 word edits / 9,411 reference words; 10,186 grapheme edits / 29,358 reference graphemes.

## Interpretation

Removing square-bracketed spans from both references and hypotheses makes the aggregate WER and CER **worse**, not better, on this test set. That suggests the bracketed forms contribute measurable lexical signal under the current reference convention. It does not establish whether those terms are spoken, editorial glosses, or a spelling aid; only the recording and a documented language policy can settle that.

The strict score remains the primary result for continuity with the existing benchmark. The bracket-gloss-free score is a sensitivity diagnostic only and must not replace the primary result unless a Bhojpuri reviewer confirms the intended convention and the team versions the scoring policy before comparing models.

## Reproduction

Use `analyze_bhojpuri_bracket_glosses.py` with the original `predictions.csv` from workflow run 53279222473. The script outputs JSON and Markdown summaries. No transcript is edited, and no data is approved by this analysis.

## Sources and limitations

- Dataset card: https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2
- Paper: Joshi et al. (2025), https://arxiv.org/abs/2506.09653
- Public transcription-guidelines pointer: https://github.com/AI4Bharat/Sruti/blob/main/README.md

The public documentation describes verified transcripts and a two-tier annotation process, but does not expose the detailed bracket-annotation rule. This report therefore preserves the observed text and separates measurement from linguistic adjudication.
