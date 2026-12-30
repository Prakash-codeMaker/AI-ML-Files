# SOVEREIGN — Gemini Transcribe 1 current-generation matched comparison

**Updated:** 30 December 2026  
**Status:** Primary Google hosted-ASR comparator; adapter implemented and synthetic-tested; real API inference has not run.  
**Runner:** `experiments/run_fleurs_validation_four_language.py`  
**Model key:** `gemini_transcribe_1`  
**Model ID:** `gemini-transcribe-1`

## 1. Current competitive role

Google announced Gemini Transcribe 1 and Gemini Transcribe Live 1 on 10 December 2026. Google now positions these as its latest speech-to-text models for prerecorded/long-form and real-time streaming workflows, respectively. The older Gemini 3.5 Transcribe endpoint remains available as a separate, previous-generation comparator.

For the first matched benchmark, use the **batch** `gemini-transcribe-1` model. Keep `gemini-transcribe-live-1` for a later streaming benchmark; do not compare live partial latency with offline batch RTF.

Official references:
- https://docs.cloud.google.com/gemini/platform/models/gemini/transcribe-1
- https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-transcribe-1/
- https://cloud.google.com/model-garden/pricing

## 2. Support for SOVEREIGN's four target languages

Google's current language table explicitly lists all four languages:

| Language | BCP-47 hint | Google readiness |
|---|---|---|
| Assamese | `as-IN` | Experimental |
| Bengali (India) | `bn-IN` | Experimental |
| Hindi | `hi-IN` | Supported |
| Odia (Google labels it Oriya) | `or-IN` | Experimental |

All four are eligible for a matched comparison, but experimental readiness must be preserved in the result and must not be described as quality parity with supported languages. Language availability alone does not guarantee an accurate transcript.

The API documentation currently lists automatic language detection/code-switching for 85+ languages, word-level timestamps, optional diarization (up to eight speakers; 3+ speaker attribution is experimental), up to 1,000 custom vocabulary terms, and prerecorded audio up to eight hours. Diarization is limited to recordings up to 15 minutes.

## 3. Correct endpoint and region

- Batch model: `gemini-transcribe-1`, through `GenerateContent` or the Interactions API.
- Streaming model: `gemini-transcribe-live-1`, through the Gemini Live API.
- Current Google Cloud multi-regions: `us` and `eu`. **The current Transcribe 1 API does not support the `global` multi-region.**
- The benchmark defaults `GOOGLE_CLOUD_LOCATION` to `us` for this model and rejects unsupported locations before constructing the client.
- The previous-generation `gemini-3.5-transcribe` model has a separate `global` endpoint default. The runner builds a client per selected model generation so the two aliases do not silently share an incompatible location.

For ADC:
```bash
export GOOGLE_CLOUD_PROJECT="YOUR_GOOGLE_CLOUD_PROJECT"
export GOOGLE_CLOUD_LOCATION="us"  # or eu
gcloud auth application-default login
```

For key-based testing, set `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) in the local environment. A project-bound key and the correct Google Cloud API/service access may be required. Never put credentials in Git, CI artifacts, logs or chat.

## 4. Fair comparison settings

The runner:
- uses the same deterministic FLEURS validation clips, audio hashes and references as the local candidates;
- sends each mono 16 kHz WAV clip inline as bytes in a `GenerateContent` request (not through the Files API);
- supplies exactly one BCP-47 language hint for the known FLEURS language;
- uses `VERBATIM` mode;
- applies the same SOVEREIGN WER/CER normalization and scoring as local models;
- records provider model alias, API settings, language readiness, latency and per-language metrics;
- keeps the Google result separate from open-weight/deployability eligibility.

VERBATIM is required for the primary WER/CER comparison. Google documents that SMART mode can remove fillers, resolve spoken self-corrections, restructure formatting and normalize content. That is a useful product behavior but it changes the target text and is not a fair raw recognition comparison. A separate SMART/product-quality track can be created later.

The API alias is provider-managed and does not expose downloadable model weights or an immutable checkpoint SHA. Every result is therefore a dated API snapshot. Record the date, SDK version, endpoint, region, model alias, mode, language hint and request parameters. Repeat the same matched audio later if Google changes the hosted alias.

## 5. Price and controlled pilot size

Google's current pricing page lists estimated blended transcription pricing of about **US$0.0032 per audio minute** for Gemini Transcribe 1, based on its stated audio-token and output-token assumptions. The previously selected 120-clip FLEURS pilot contains 1,435.5 seconds (23.925 minutes). Its estimated transcription charge is therefore about **US$0.077**, before tax, currency conversion, billing discounts or actual output-token variation. This is an estimate, not a provider invoice or guarantee.

The benchmark runner requires:
- an explicitly selected `gemini_transcribe_1` model key;
- the explicit `--allow-gemini-api` flag;
- a valid API key or project + ADC.

No automated workflow should invoke this endpoint without the explicit run input and secret preflight. Do not launch a larger corpus comparison until the 120-clip result is inspected.

Example:
```bash
python experiments/run_fleurs_validation_four_language.py \
  --out-dir /tmp/sovereign-gemini-transcribe-1-fleurs \
  --models pravega_beam gemini_transcribe_1 \
  --sample-count-per-language 30 \
  --seed 20261229 \
  --threads 4 \
  --bootstrap-replicates 2000 \
  --allow-gemini-api
```

## 6. Previous run status

The earlier one-time credential-preflight attempt, GitHub Actions run [52518138479](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52518138479), stopped because Google credentials were unavailable. It stopped before FLEURS audio was loaded; no audio was sent and no API charge was incurred. It produced no quality result.

A subsequent real benchmark must be run as a new dated experiment against the current alias. The prior preflight is not a comparison and no statement that SOVEREIGN beats Gemini is currently supported.

## 7. Role in SOVEREIGN's product goal

Gemini Transcribe 1 is a **hosted quality/latency reference**, not an SOVEREIGN deployable component:
- it has no downloadable open model weights;
- it cannot be packaged as an offline CPU runtime;
- using its output as training/distillation material requires separate review of Google terms, output rights and data handling;
- its price, region and availability must be disclosed for any product comparison.

SOVEREIGN's open objective remains independent model weights, a lawful auditable training corpus, a reproducible recipe, and an offline/streaming CPU deployment profile. The purpose of the Gemini comparison is to measure the quality gap on matched audio, not to change that ownership requirement.

## 8. Related model

The previous-generation `gemini-3.5-transcribe` endpoint remains available in the runner under the separate key `gemini_35_transcribe`. Its official docs describe a different regional/length profile and it must be reported as a separate model, never combined with Transcribe 1.
