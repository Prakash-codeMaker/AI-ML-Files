# SOVEREIGN Bhojpuri baseline — qualitative error audit

**Audit date:** 2 January 2027  
**Source run:** [GitHub Actions 53276397215](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53276397215)  
**Model:** `OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx`, int8, revision `f27c7d4a70c7faf3f161a3873b7eed1b4b3b40f0`  
**Data:** AI4Bharat Rural Women ASR v2, Bhojpuri, CC-BY-4.0.

## Quantitative starting point

The run decoded all 49 speaker-held-out clips. One reference contained only the annotation `<unintelligible>`, so 48 clips were included in accuracy scores and the one output remained flagged.

| Metric | Result |
|---|---:|
| Scored utterances | 48 |
| Speakers | 27 |
| Micro WER | 59.78% |
| Macro WER | 64.19% |
| Micro CER | 36.19% |
| Macro CER | 39.66% |
| 95% speaker-cluster CI for micro WER | 53.61–65.93% |
| 95% speaker-cluster CI for micro CER | 30.80–41.58% |

The bootstrap resampled complete speakers, not individual clips. The test slice remains small; confidence intervals are wide and must not be read as population estimates.

## Error signals seen in the saved predictions

A lightweight audit of the 48 scorable outputs found:

- **Repetition:** at least one output contains an exact repeated 2–5-word phrase n-gram. In that example, a name phrase is emitted twice where it appears once in the reference. This is consistent with the checkpoint card's warning about repetitive decoding, but one detected event does not estimate a population repetition rate.
- **Code-switch / Latin script:** 9/48 hypotheses contain Latin characters. Several are likely English loan words or code-switching (for example, “fry”, “school”, “English”, “minute”, “doctor”). The reference itself may preserve English source annotations such as `[Fry]` or `[Minute]`; these require an explicit human-reviewed scoring policy before treating every Latin fragment as an error.
- **Dialect and orthographic variants:** very short examples include forms such as `आउर` vs `अउर` or `और`. The current scorer treats these as different strings. No unverified transliteration, spelling map, or diacritic removal was applied.
- **Noise / low-information fragments:** some references include noise annotations and short fragments. The scoring normalizer strips angle-bracket tags only; it does not silently rewrite the remaining words.
- **Long extempore speech:** the most difficult examples show substitutions, dropped phrases and occasional semantic-looking completions. The hypothesis may be fluent-looking while lexically far from the reference; human review is needed before categorizing semantic hallucinations.
- **Annotation-only reference:** one `<unintelligible>` reference has no lexical content and was excluded from WER/CER, while its prediction is preserved.

These are descriptive findings from the saved small pilot, not a manually adjudicated error taxonomy.

## What to change next

1. **Tune decoding on dev only.** Compare greedy, 2-beam and 4-beam decoding on the 51 development utterances. Select a single setting by dev micro-WER (macro-WER and CER as tie-breaks), then decode the held-out test once. Do not choose beam count using test scores.
2. **Increase independent data.** Attempt a 5,000-clip export after excluding every speaker ID from the original 500-clip cohort. If the source split does not contain enough new speakers, stop rather than weakening the exclusion rule. Preserve the speaker-to-split map and report the actual size.
3. **Review text targets with Bhojpuri annotators.** Keep raw references; create an approved target field and edit trace for tags, English parentheticals, transliteration, code-switching and dialect spellings. Do not automatically strip or rewrite these.
4. **Fine-tune only after the larger split is verified.** The 400-clip original training partition is about 0.97 hours and is too small to support a strong improvement claim. Use the larger train partition for a controlled adapter run only on an available CUDA GPU. Keep dev for selection and test sealed.
5. **Re-score consistently.** Publish native-script WER/CER with the current strict normalizer, plus any separately adjudicated normalization metric. Never substitute a looser normalizer without clearly labeling it.

## Claim boundary

This checkpoint is an external Whisper-small fine-tune; SOVEREIGN has not trained new weights here. The current result is not evidence of parity or superiority over Sarvam Saaras v4, Gemini, or Indic-Transcribe Core. The official Core tokenizer-aware `itdb` pipeline remains NOT RUN.

## Reproducibility

The corresponding raw predictions and per-sample metrics are in the [audited workflow artifact](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53276397215/artifacts/18456807240). The workflow stores predictions and metrics only; no WAV files were published.
