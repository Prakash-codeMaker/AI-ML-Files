# SOVEREIGN — Gemini 3.5 Transcribe legacy matched-comparison protocol

**Updated:** 30 December 2026  
**Status:** Previous-generation secondary Google comparator; adapter implemented and synthetic-tested; real API inference has not run.  
**Runner:** `experiments/run_fleurs_validation_four_language.py`  
**Model key:** `gemini_35_transcribe`  
**Model ID:** `gemini-3.5-transcribe`

## 1. Role in the current benchmark

Google launched Gemini Transcribe 1 and Gemini Transcribe Live 1 on 10 December 2026. Those are now Google's latest dedicated speech-to-text models. This document retains Gemini 3.5 Transcribe as a **previous-generation** comparator only. The primary Google comparison is documented in `docs/SOVEREIGN_GEMINI_TRANSCRIBE_1_COMPARISON_PROTOCOL_2026-12-29.md`.

Official references:
- https://docs.cloud.google.com/gemini/platform/models/gemini/3-5-transcribe
- https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-5-transcribe/

## 2. Matched comparison settings

The runner retains model key `gemini_35_transcribe` and calls the `gemini-3.5-transcribe` batch endpoint using:
- the same deterministic FLEURS validation clips/audio hashes/references as other systems;
- synchronous `GenerateContent`;
- one explicit BCP-47 language hint;
- `VERBATIM` mode;
- SOVEREIGN's shared WER/CER scorer and normalization.

SMART mode must not be mixed into the primary WER/CER table because it can clean fillers and spoken self-corrections.

The provider-managed API does not expose immutable downloadable model weights. Treat each result as a dated snapshot and record endpoint, region, SDK version, settings and timestamp.

## 3. Region and access

The older Gemini 3.5 Transcribe endpoint supports the `global` multi-region. The benchmark's per-model client defaults this endpoint to `global`; `GOOGLE_CLOUD_LOCATION` may be set to another currently documented location when supported. Do not use its location default for Gemini Transcribe 1, whose supported multi-regions are `us` and `eu`.

Access requires:
- explicit model selection `gemini_35_transcribe`;
- `--allow-gemini-api`;
- `GOOGLE_API_KEY` / `GEMINI_API_KEY`, or `GOOGLE_CLOUD_PROJECT` and ADC;
- the optional Google GenAI SDK.

This is a hosted API and may incur charges. Review current Google Cloud pricing, API terms, privacy, retention, and data handling before running. No API calls happen in ordinary CPU CI.

## 4. Estimated pilot cost

The earlier 120-clip FLEURS pilot contains 23.925 minutes of audio. Google's current pricing page lists an estimated blended price of about US$0.0051/audio-minute for Gemini 3.5 Transcribe, implying roughly **US$0.122** for that sample under Google's published assumptions. This is an estimate only, before taxes, currency conversion or actual output-token variation. Gemini Transcribe 1 is currently listed at a lower estimated blended price; see its protocol.

## 5. Current execution status

The previous one-time credential-preflight attempt [52518138479](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52518138479) stopped before FLEURS audio loading because no Google API credential/project was configured. No audio was sent and no billing was incurred. There is no Gemini 3.5 comparison result.

Do not describe this legacy endpoint as the latest Google ASR release or claim SOVEREIGN beats it until a matched run has actually produced metrics.
