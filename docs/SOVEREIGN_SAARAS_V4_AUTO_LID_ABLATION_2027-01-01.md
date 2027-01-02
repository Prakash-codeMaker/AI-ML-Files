# Saaras v4 automatic language-identification ablation

**Protocol date:** 1 January 2027  
**Branch:** `sovereign-tinyasr-student-distill-2026-12-30`  
**Purpose:** Isolate Saaras v4's automatic language identification path from the already-completed language-hinted comparison.

## Experimental condition

- Dataset: `google/fleurs`, pinned `validation` revision and the same 90 audio hashes from the baseline comparison.
- Languages: Assamese (30), Bengali (30), Odia (30).
- Saaras model: `saaras:v4`, REST `mode=transcribe`.
- **Automatic language detection:** omit the `language_code` multipart field entirely.
- No keyterms, no custom prompt, no post-correction.
- The SOVEREIGN baseline is rerun on the same manifest, using the known evaluation language to select its language-specific decoder.
- Use the same NFC/casefold Unicode normalizer and macro/micro WER/CER scoring.
- Pair all results by audio SHA-256 and report per-language metrics.

This is a separate ablation. Do not overwrite, combine or average it with the earlier Saaras v4 run that supplied explicit `as-IN`, `bn-IN` and `od-IN` language hints.

## Cost and authorization

The earlier manifest contains 18.243 minutes of audio. At the published ₹0.49/minute ex-GST rate, the expected Saaras API usage is approximately **₹8.94 before GST**. Actual billing may differ because of the service's billing rules, credits and taxes. The workflow requires the explicit paid-API opt-in and checks the `SARVAM_API_KEY` secret before fetching audio or calling the endpoint. Secret values are never printed.

## Privacy and reproducibility

- The pinned FLEURS manifest and exclusion ledger are unchanged.
- Publisher TEST is not accessed.
- Only aggregate metrics and audio hashes are written to the artifact.
- No raw audio, reference transcripts or per-utterance hypotheses are persisted.
- A unit test asserts that the auto-LID request contains only `model=saaras:v4` and `mode=transcribe`; `language_code` must be absent, not blank.
- The output provider key is `saaras_v4_auto_language`, with metadata `language_hint_mode=automatic`.

## Execution retry note

The first workflow attempt (#53142141654) passed the explicit paid-API and secret-presence preflight but stopped in the request-contract test because the test ran before NumPy was installed. It failed before dataset audio was downloaded or sent. The workflow was corrected to run the test after installing the pinned benchmark dependencies; the next attempt will use the identical no-language-code request condition.

## Interpretation boundary

The prior language-hinted run is the controlled known-language comparison. This no-hint run measures the Saaras default language-detection-plus-transcription path. Any accuracy change includes both language-identification and recognition effects; it must not be attributed to ASR decoding alone.

No model is promoted and no production route is changed by this experiment. The benchmark remains a 90-clip read-speech diagnostic.
