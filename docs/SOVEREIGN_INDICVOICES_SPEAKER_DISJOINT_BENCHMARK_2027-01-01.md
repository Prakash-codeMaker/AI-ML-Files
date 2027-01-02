# SOVEREIGN — speaker-disjoint IndicVoices natural-speech benchmark

**Protocol date:** 1 January 2027  
**Branch:** `sovereign-tinyasr-student-distill-2026-12-30`  
**Status:** Implementation and secret-free contract tests prepared. Real gated-dataset materialization and Saaras evaluation are subject to the workflow preflight.

## Objective

Evaluate the current SOVEREIGN upstream INT4 model and Sarvam Saaras v4 on the same natural-speech clips from IndicVoices, with an explicit split-level speaker leakage audit. This is a separate natural-speech track; it must not be pooled with FLEURS read-speech scores or the earlier Humyn diagnostic.

## Dataset and split rules

- Dataset: `ai4bharat/IndicVoices`
- Immutable revision: `c96f9088f138cf89d419da7e8e643e1f05c00a87`
- License metadata: CC-BY-4.0; preserve the provider's required attribution.
- Evaluation source: publisher `valid` split only.
- Speaker leakage reference: full `train` metadata stream.
- No publisher TEST split is declared by the current dataset card; none is queried or used.

The pack builder first scans TRAIN metadata and computes a corpus-global HMAC for each source speaker ID. It then scans VALID metadata, excluding any speaker HMAC present in TRAIN. The HMAC excludes the language-config name, so an ID repeated across language configs is conservatively treated as the same speaker. Raw IDs never enter the written manifest.

## Sample contract

Default sample:
- Assamese: 32 non-overlapping speakers × 2 clips = 64 clips.
- Bengali: 32 × 2 = 64 clips.
- Odia: 32 × 2 = 64 clips.
- Total: 192 clips.

At least 20 non-overlapping speakers per language are required. If the selected count cannot be met from VALID after duration, transcript and TRAIN-overlap filters, preparation fails closed. Clip duration is restricted to 1–30 seconds to satisfy the Saaras synchronous REST limit. Selection uses deterministic HMAC rankings.

Only selected audio is materialized in a temporary private runner directory, converted to mono 16 kHz PCM16 and re-hashed. The exact manifest, local speaker HMACs, references, and audio remain private to the runner and are not uploaded as artifacts.

## Systems and scoring

- SOVEREIGN: current upstream pretrained INT4 model, native CPU C API, beam 4, two threads; receives the known evaluation language code for its language-specific model route.
- Saaras v4: REST `mode=transcribe`, **omit the `language_code` field entirely** so automatic language identification is exercised; no keyterms or custom prompts.

This is an end-to-end default-path comparison, not an equal-language-routing experiment: SOVEREIGN is given the gold language label while Saaras must identify it. Report the condition explicitly.

The same text normalization and WER/CER scoring path are used. Each system is paired by the exact audio SHA-256 values. The 5,000-replicate paired bootstrap resamples complete speaker HMAC clusters within language, not individual utterances.

## Spend limit

Saaras is priced at a published rate of ₹0.49/audio minute before GST. The workflow calculates the expected cost from the actual selected clips, then enforces a hard **₹50 ex-GST ceiling before any Saaras request**. If the estimate exceeds that ceiling, no provider audio is sent. The final billed amount and applied credits may differ from the estimate.

The workflow requires:
- `HF_TOKEN` with approved IndicVoices dataset access;
- A fresh 256-bit HMAC key generated inside the ephemeral GitHub runner for this run only (not a repository secret);
- `SARVAM_API_KEY`;
- explicit paid-API opt-in.

Secret values are not printed.

## Privacy and artifacts

The workflow uploads only:
- the aggregate preparation summary (counts, hashes and exclusion totals);
- the aggregate benchmark results (per-language and pooled metrics, confidence intervals, measured latency and estimated cost).

It does **not** upload raw audio, transcripts, hypothesis text, audio paths, raw speaker IDs, speaker HMACs, or the private manifests.

## Release and interpretation limits

- This is development-split evidence, not hidden publisher TEST evidence.
- The benchmark evaluates the three languages supported by the current SOVEREIGN INT4 pack in this protocol; it makes no four-language natural-speech claim.
- It does not measure spontaneous code-switching quality unless the dataset's sampled references and task labels are separately audited for that property.
- A speaker-disjoint result on one dataset still does not replace an independently collected, consented field evaluation with noise, telephony and regional coverage.
- No new student checkpoint is trained or promoted; no production routing is changed.

The earlier Humyn natural-speech evaluation is not a substitute: it sampled recordings from one dataset `train` split and was explicitly not speaker-disjoint.
