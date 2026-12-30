# SOVEREIGN — Saaras V4 matched-comparison protocol

**Date:** 30 December 2026  
**Status:** Adapter and opt-in workflow implemented; synthetic tests pending CI; no real API requests have been made.  
**Model:** `saaras:v4`  
**Runner:** `experiments/run_fleurs_validation_four_language.py`

## Purpose

Saaras V4 is a current hosted Indic ASR competitor. It belongs in our same-audio frontier comparison, but it is not an open-weight or offline SOVEREIGN base model. The comparison answers whether a locally deployable SOVEREIGN model is competitive with a current paid hosted reference; it does not change our ownership requirement.

Official references:
- REST speech-to-text: https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/rest-api
- Transcribe endpoint: https://docs.sarvam.ai/api-reference/speech-to-text/transcribe
- Language codes: https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/how-to/specify-language-codes
- Saaras V4 overview: https://docs.sarvam.ai/api/api-guides-tutorials/models/saaras
- Pricing: https://www.sarvam.ai/api-pricing

## Target languages and exact hints

| SOVEREIGN language | API language code |
|---|---|
| Assamese | `as-IN` |
| Bengali | `bn-IN` |
| Hindi | `hi-IN` |
| Odia | `od-IN` |

Saaras V4 declares 22 Indian languages plus English. These four are listed by the Saaras V4 documentation; the runner uses explicit hints rather than relying on automatic language detection.

## Fair first-pass settings

The matched FLEURS development screen:
- uses the exact same pinned 120 FLEURS VALIDATION clips and references as local candidates (30 per language, same seed/audio hashes);
- sends WAV PCM16 mono 16 kHz to the REST endpoint;
- requests model `saaras:v4`, mode `transcribe`, explicit language code;
- computes the same SOVEREIGN WER/CER normalization as local candidates;
- records request latency and aggregate metrics.

`transcribe` is selected for the primary WER/CER comparison because it produces the canonical native-script transcript expected by a clean read-speech reference. `verbatim` preserves fillers and spells out spoken numbers, and should be measured separately as a product-behaviour track. `codemix`, `translit` and `translate` also change the transcript target and must not be mixed into the primary accuracy table.

The REST endpoint accepts at most 30 seconds per clip. The runner checks every selected clip before sending the first request, then enforces the same limit in the per-clip adapter. Longer audio must use the separate Batch API protocol; don't silently split the benchmark clips.

## Explicit privacy and billing gate

Saaras is a hosted external API. Every selected audio clip is sent to Sarvam. This runner will call it only when both conditions hold:
1. the operator passes `--allow-saaras-api`;
2. `SARVAM_API_KEY` exists in the local environment or the explicitly configured GitHub Actions secret.

Ordinary CI, unit tests and default benchmarks do not import the SDK or make API requests. The GitHub Actions job starts only after the manual `run_saaras_v4_api=true` input, or the exact commit message `RUN SOVEREIGN SAARAS V4 COMPARISON`, and checks the secret before loading FLEURS audio.

Never paste the key into chat or commit it. Before enabling the paid job, the account holder must review Sarvam's current terms, data handling and billing.

## Approximate pilot cost

Current published Pay-As-You-Go speech-to-text price is **₹0.49 per audio minute**, billed per second. The existing 120-clip FLEURS set contains 23.925 audio minutes, so the indicative cost is:
- 23.925 × ₹0.49 = **₹11.72** before applicable taxes or any plan-specific pricing.

This is a current public rate estimate, not a quote or a charge already made. Actual billing depends on service plan and usage.

## Current execution status

- Adapter: implemented.
- Model key: `saaras_v4`, excluded from default local model runs.
- Dependency: `sarvamai==0.1.52`.
- Workflow: manual opt-in only.
- Live API requests: **none**.
- Accuracy metrics: **none yet**.

Do not claim SOVEREIGN beats Saaras V4 until the same-audio run has a complete artifact and a separate speaker-grouped natural-speech development comparison. The FLEURS result is only a read-speech development comparison, not conversational or noisy-speech evidence.
