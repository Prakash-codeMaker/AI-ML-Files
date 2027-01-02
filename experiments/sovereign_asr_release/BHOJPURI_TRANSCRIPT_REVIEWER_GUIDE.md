# Bhojpuri transcript reviewer guide

## Why this review is needed

The source is AI4Bharat Rural Women ASR Dataset v2. Its dataset card describes `text` as the transcribed text associated with the audio chunk, while `verbatim` and `normalized` describe the longer source recording. For this project, the chunk-aligned `text` field is retained as the raw source target.

The dataset documentation describes human-verified text. The accompanying paper describes Bhojpuri transcription guidelines developed with language experts, based on Hindi transcription standards, and a two-tier process: first-pass transcription followed by verification by a second annotator with experienced Bhojpuri writers. The documentation does **not** specify a universal rule for the square-bracketed English strings appearing in some `text` values.

Therefore, do not assume that bracketed English is spoken, silent, removable, or an English code-switch. Compare it with the audio and apply one consistent written-output convention.

## What each flag means

- `annotation_markup`: angle-bracket markers such as `<noise>`, `<breathing>` or `<Persistent-noise-start>`. Determine whether they describe non-speech audio and should be omitted from the lexical transcript.
- `bracketed_latin_gloss`: Latin text inside square brackets, such as `[Card]` or `[Freecharge]`. The source documentation does not explain these. Listen and determine whether the bracketed form is spoken, an editorial gloss, a spelling aid, or another annotation.
- `latin_script_or_code_switch`: Latin-script characters outside square brackets and outside angle-bracket tags. Check whether the speaker actually says an English word, spells a letter/acronym, or whether the characters are annotation noise.
- `numeric_token`: Arabic or Devanagari digits. Preserve the spoken number and apply the agreed written form; do not silently convert number words to digits or vice versa.
- `very_short_target`: a very short lexical target. Check that it is complete and aligned to the audio.
- `annotation_only_no_lexical_target`: after angle-bracket tags are removed, no lexical text remains. Listen to the audio; reject only when the clip contains no recoverable speech or cannot be transcribed reliably.

## Review procedure

1. Open the corresponding audio using the `audio_filepath` and sample ID in `review_queue.csv`. The transcript-QA artifact deliberately contains no WAV audio.
2. Listen to the complete clip; check whether the words belong to the audio chunk rather than the longer recording.
3. Preserve Bhojpuri dialect, vocabulary, grammar and word order. Do not silently convert the utterance into formal Hindi.
4. Decide how genuinely spoken English names, acronyms and code-switches are written. Apply the same convention throughout this cohort.
5. Remove non-speech tags only when the audio confirms that the tags are annotation rather than spoken content.
6. Enter an explicit decision in `review_decisions_template.csv`:
   - `APPROVE`: provide the exact final Bhojpuri transcript in `approved_text`.
   - `REJECT`: leave `approved_text` blank when the clip is untranscribable, mismatched, or otherwise unsuitable.
7. Never invent words from context. Use reviewer notes outside the required decision CSV if a second adjudication is needed.

## Decision and provenance rules

- Keep `raw_text` unchanged; only `approved_text` becomes the final training target for an approved flagged row.
- Do not create approval decisions from this automatic report alone.
- Rows that are not flagged are low-risk candidates, not individually re-listened or manually certified by this workflow.
- The train and dev partitions can be reviewed for training and checkpoint selection.
- The sealed test partition must not be read, corrected, approved or used for training or checkpoint selection. It is opened only once, after a model is frozen, for final evaluation.

## Source documentation

- Dataset card: https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2
- Paper: Joshi et al. (2025), https://arxiv.org/abs/2506.09653
- Dataset license: CC-BY-4.0; retain attribution and the paper citation.

This guide is a project QA procedure. It does not claim to reproduce an unpublished official annotation manual.

## P1 audio-review batch

The transcript-QA artifact now also contains a compact `p1_audio_review_batch/` folder with 30 WAV files selected from exact-P1 rows. Selection aims for six clips per district, a four-extempore/two-read split per district where available, one clip per speaker, and diversity across bracketed terms. Use the CSV in that folder to map each WAV to its sample ID and raw transcript. This is only a small policy-adjudication sample; do not apply a conclusion to all P1 rows until it is supported by the recordings and documented convention.
