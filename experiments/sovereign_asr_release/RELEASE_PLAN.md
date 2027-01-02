# SOVEREIGN ASR — Public Release Plan

## Implementation status (2027-01-02)

- [x] Local Python package and command-line interface implemented on the release branch.
- [x] Nine utility tests pass in GitHub Actions.
- [x] CLI smoke test validates all 22 advertised model language codes.
- [x] Source compilation and wheel build pass.
- [ ] Model-backed one-sample CPU smoke test: running; await verified result.
- [ ] Full 200-utterance three-model benchmark: running; await predictions, metrics and paired intervals.
- [ ] Publish a tagged release or PyPI package only after model-backed inference and license/readme review.

The local package test job is separate from model inference: passing package tests does not by itself prove that checkpoint loading or transcription works on a user's machine.

**Status:** preparation / benchmark in progress  
**Release principle:** free to download and run locally; no claim of unlimited free hosted inference.  
**Current repository:** https://github.com/Prakash-codeMaker/AI-ML-Files

SOVEREIGN ASR is the working name for a reproducible, offline-first speech-to-text toolkit for Indian languages. At this stage, the repository contains benchmark work and experiment infrastructure; it is not yet a finished, independently trained ASR foundation model or a production hosted service.

## 1. What we are building

A small set of interoperable ways to run the same supported ASR model locally:

1. Python API and CLI for batch transcription.
2. Docker image and local HTTP API for application integration.
3. Colab/Kaggle notebooks for reproducible experiments.
4. JavaScript/TypeScript client for calling a user's own local server.
5. Browser and Android deployments only after model export, quantization and device testing.

The core promise is that developers can run compatible open-weight models on their own hardware without sending audio to a third-party server. A limited hosted demo may be added later, subject to compute funding, privacy controls and model-license terms.

## 2. Model strategy and licence gates

| Candidate | Current role | Coverage / facts to verify | Release gate |
|---|---|---|---|
| AI4Bharat IndicConformer 600M multilingual | Initial open baseline | Model card says 22 scheduled Indian languages, 600M parameters, CTC and RNNT; MIT license | Checkpoint access is gated behind acceptance of model terms; pin exact revision and preserve attribution |
| Whisper Base / Small | General multilingual comparison baselines | Use exact pinned revisions and language/task settings | Respect OpenAI model and package terms; describe as comparison models, not our weights |
| Bodhan AI / AI4Bharat Indic-Transcribe Core | Candidate for next model bake-off | Hugging Face card identifies 25 languages and Indic Open Model License v1.0; family blog describes a broader 27-language family | Read the full license and the NVIDIA Canary base-model terms. Public API/hosted-service use has an approval condition; do not deploy as a shared public API until counsel/maintainer confirms permission |
| Gemini Transcribe 1 | Hosted quality reference only | Google lists 93 languages and language-specific readiness; free-tier usage exists | Not an open/offline model. Free-tier content may be used to improve Google's products. Use only public benchmark audio for this comparison and disclose this clearly |

Do not mix up model availability with language readiness. Publish a per-language matrix using the provider's own labels (supported / experimental / not listed) and a separately measured local benchmark result.

Official model references:
- IndicConformer: https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual
- Indic-Transcribe Core: https://huggingface.co/bodhan-ai/indic-transcribe-core
- Indic-Transcribe overview: https://ai4bharat.iitm.ac.in/blog/bodhan-asr/
- Gemini Transcribe 1 language/model docs: https://docs.cloud.google.com/gemini/platform/models/gemini/transcribe-1
- Gemini API pricing and data-use terms: https://aistudio.google.com/docs/pricing

## 3. Benchmark discipline

### Current experiment
The active GitHub Actions run is the 200-utterance FLEURS experiment (four languages, 50 utterances per language). The earlier IndicConformer-only interim macro summary was 15.07% WER / 5.62% CER; this is provisional and must not be presented as the final three-model result. The current run must finish and upload verified predictions and metrics before any final comparison is announced.

Live run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53246132368

### Fair Gemini comparison
Use exactly the same frozen 200 source audio files and references:
- Gemini model ID: `gemini-transcribe-1`
- Request verbatim transcription, not Smart transcription (Smart mode edits for readability and is not a like-for-like ASR output).
- No custom vocabulary, prompts that leak the reference, or manual correction.
- Keep language selection, audio conversion, trim/padding and scoring normalization documented and fixed.
- Save raw response, normalized prediction, model/version, request configuration, duration, token usage and timestamp.
- Score with the same WER/CER evaluator as local models.
- Calculate paired bootstrap intervals by resampling utterances, not independent per-model intervals.
- State that 50 samples/language is a small pilot; FLEURS has no stable speaker IDs in the selected public schema, so do not describe this as speaker-cluster bootstrap.

Google's published free tier currently marks Gemini Transcribe 1 input/output as free of charge, but also marks free-tier content as used to improve its products. Benchmark only public, properly licensed audio on that tier. Never upload private or user-provided sensitive speech under this assumption. Check quotas and pricing again immediately before running.

### Broader coverage
FLEURS provides a clean, parallel benchmark but has a limited South Asian language subset. Expand it to all South Asian languages available in FLEURS and report each language separately.

For natural speech, evaluate on a properly split IndicVoices subset. The dataset project describes 12,000 hours across 22 languages and 22,563 speakers in 208 districts, with 3,200 hours transcribed in the published project summary. Respect the dataset's CC BY 4.0 terms, attribution, access conditions and speaker privacy. Use speaker-disjoint splits and keep train/dev/test partitions isolated.

Dataset references:
- FLEURS: https://huggingface.co/datasets/google/fleurs
- IndicVoices repository: https://github.com/AI4Bharat/IndicVoices
- IndicVoices dataset: https://huggingface.co/datasets/ai4bharat/IndicVoices

### Metrics to publish
For every model and language, publish:
- WER and CER with a precisely specified text-normalization policy.
- Macro (per-utterance) and micro (pooled-edit) aggregates.
- Paired 95% bootstrap confidence intervals and paired difference intervals.
- Per-utterance predictions and IDs where redistribution is permitted.
- Real-time factor, seconds of audio per second of inference, peak RAM/VRAM, model size and hardware.
- Failure cases: code-switching, numbers, names, dialects, noise, short utterances and unsupported scripts.

Do not collapse all languages into one headline score. Never claim "Gemini-level", "better than Gemini", or "all Indian languages" until the exact evaluation supports that statement.

## 4. Release interfaces

### Phase A — local developer path
- Python package: explicit language code, input-file validation, deterministic output object.
- CLI: `sovereign-asr transcribe input.wav --language hi --output transcript.json`.
- Output schema: transcript, language, model id/revision, timestamps if available, duration, runtime, warnings.
- Optional JSON/SRT/VTT export only when timestamps are actually provided by the model.
- No auto-upload; no telemetry by default.

### Phase B — portable self-hosting
- Docker image with CPU-first mode and an optional GPU extra.
- Local REST API bound to localhost by default.
- OpenAPI schema, health endpoint, bounded upload size/duration, queue backpressure and explicit model loading.
- OpenAI-style transcription compatibility as an adapter, while clearly documenting unsupported parameters.
- API keys only for a server deliberately exposed beyond localhost.

### Phase C — community access
- Colab/Kaggle notebooks that run from public model weights and datasets.
- Browser UI with local upload/recording, native-script transcript and an explicit delete control.
- WebGPU/ONNX only after conversion parity and device compatibility tests.
- Android offline package only after measuring memory, latency, thermal behavior and battery impact on representative devices.

## 5. Privacy, safety and operational defaults

- Local mode must not make network calls after weights and dependencies are downloaded, except where model loading requires explicit opt-in.
- No telemetry by default.
- Hosted demo must display retention limits, delete audio after processing, avoid public logs containing audio/transcripts and enforce rate limits.
- Never describe a hosted demo as unlimited or permanently free without secured infrastructure funding.
- Do not redistribute dataset audio or model weights unless the applicable terms permit it.
- Keep source dataset attribution and each model's separate license notice.
- Treat transcripts as potentially sensitive user data.

## 6. Launch checklist

- [ ] Current 200-row benchmark completed; 600 predictions validated; artifact excludes source audio.
- [ ] Gemini Transcribe 1 paired run completed on the same public 200 clips.
- [ ] Four-language results, paired confidence intervals and limitations published.
- [ ] Candidate Indic-Transcribe Core compared locally with licence review completed.
- [ ] 14-language FLEURS sweep planned/implemented where dataset support exists.
- [ ] Speaker-disjoint IndicVoices evaluation and data governance reviewed.
- [x] Python package, CLI and local API pass clean-environment tests (16 tests; no model weights in this test job).
- [x] CPU installation, local API and Docker Compose instructions documented; GPU-specific verification remains open.
- [ ] Model cards, data statements, attribution and license notices included.
- [x] Local API writes audio to a temporary file and deletes it after each request; public hosted demo privacy and retention tests remain open.
- [ ] Public claims reviewed against measured evidence.

## 7. Suggested public description

> SOVEREIGN ASR is an open, offline-first toolkit for experimenting with speech recognition in Indian languages. It brings reproducible evaluation, local inference and simple developer interfaces together, with transparent per-language results and explicit model/data attribution. The project is benchmark-led: model quality, language coverage and deployment requirements are reported from measured tests rather than broad marketing claims.

**Do not call this a new foundation model.** It is a reproducible evaluation and distribution project built around third-party models until original training work is completed and documented.
