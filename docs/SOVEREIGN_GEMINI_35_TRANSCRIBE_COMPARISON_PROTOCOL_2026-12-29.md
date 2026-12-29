# SOVEREIGN — Gemini 3.5 Transcribe matched-comparison protocol

**Date:** 29 December 2026  
**Status:** Adapter implemented and unit-tested; external inference not yet run.  
**Branch:** `sovereign-frontier-research-2026-12-29`

## 1. Why this is now the primary Google comparator

Google's current transcription-specific GA model is `gemini-3.5-transcribe`, released in October 2026. The synchronous prerecorded-audio endpoint uses the GenerateContent API; `gemini-3.5-transcribe-live` is the separate streaming endpoint. The batch model supports VERBATIM and SMART transcription, language hints, code-switching, custom vocabulary, optional word-level timestamps and optional speaker diarization. Prerecorded audio-file processing is limited to 15 minutes, with shorter feature-specific limits for diarization/timestamps.

For SOVEREIGN's FLEURS comparison, use only the synchronous batch endpoint. FLEURS clips are short, so the 15-minute limit is not a constraint. Do not compare the live model's incremental latency to offline batch RTF.

Official documentation:
- https://docs.cloud.google.com/gemini/platform/models/gemini/3-5-transcribe
- https://deepmind.google/models/model-cards/gemini-3-5-transcribe/

## 2. Exact pilot-language configuration

The current Google language table lists all four SOVEREIGN pilot languages:
| Language | BCP-47 code | Publisher readiness |
|---|---|---|
| Assamese | `as-IN` | Experimental |
| Bengali (India) | `bn-IN` | Experimental |
| Hindi | `hi-IN` | Supported |
| Oriya/Odia | `or-IN` | Experimental |

The table's readiness labels are preserved in the runner summary. Language-list coverage does not establish accuracy, especially for the three experimental languages.

## 3. Fair comparison settings

The runner adds model key `gemini_35_transcribe` and uses:
- Model ID: `gemini-3.5-transcribe`.
- API: Google GenAI GenerateContent API, using the Google Cloud enterprise client.
- Mode: `VERBATIM` so fillers, repetitions and false starts are not smart-cleaned before WER/CER scoring.
- One explicit BCP-47 language hint per FLEURS clip.
- The same deterministic audio selection, exact audio hashes and references as Pravega.
- No custom vocabulary, source text, diarization or word-timestamp options.
- The same SOVEREIGN NFC/case-folding and WER/CER scorer used for local checkpoints.

The provider manages the model behind the model ID; no downloadable checkpoint SHA is exposed. A result is therefore a dated snapshot with the project, region, SDK and model ID recorded, not a pinned-weight experiment.

## 4. Authentication, cost and data-transfer gate

This is a hosted Google Cloud API, not an open-weight or local CPU model. The route is excluded from default CPU CI and requires:
- an explicitly selected model key `gemini_35_transcribe`;
- `--allow-gemini-api`;
- `GOOGLE_CLOUD_PROJECT`;
- Google Cloud Application Default Credentials (ADC);
- optional `GOOGLE_CLOUD_LOCATION`, defaulting to `global`;
- the optional SDK in `experiments/requirements-gemini-api.txt`.

The adapter sends the selected public FLEURS audio bytes directly in the GenerateContent request. It does not upload each clip through the Files API. Requests use Google's documented enterprise client:
`genai.Client(enterprise=True, project=PROJECT_ID, location=LOCATION)`.

Before running, configure a Google Cloud project/API key or ADC and review current API pricing, terms, privacy, data handling and region availability. Google documents both API-key and ADC authentication for Gemini Platform; the SDK uses `genai.Client(enterprise=True, api_key=...)` for a key, or `genai.Client(enterprise=True, project=..., location=...)` for ADC. SOVEREIGN supports both paths. The endpoint may incur pay-as-you-go charges. SOVEREIGN does not create a Google Cloud project, enable billing, accept terms or manufacture credentials on the account holder's behalf.

Install the optional SDK:
```bash
pip install -r experiments/requirements-gemini-api.txt
```

Choose either supported authentication path.

**Option A — API key for testing (simplest):**
Create a Google Cloud API key for Gemini Platform, then set it locally. A standard project-bound key requires a project and the Gemini Platform user role; express-mode keys can use GenerateContent without a project.
```powershell
$env:GOOGLE_API_KEY="YOUR_GOOGLE_CLOUD_API_KEY"
# Optional when using a standard project-bound key:
$env:GOOGLE_CLOUD_PROJECT="YOUR_GOOGLE_CLOUD_PROJECT"
$env:GOOGLE_CLOUD_LOCATION="global"
```

**Option B — Application Default Credentials:**
```powershell
gcloud auth application-default login
gcloud config set project YOUR_GOOGLE_CLOUD_PROJECT
$env:GOOGLE_CLOUD_PROJECT="YOUR_GOOGLE_CLOUD_PROJECT"
$env:GOOGLE_CLOUD_LOCATION="global"
```

Never commit keys or paste them into chat. The runner accepts `GOOGLE_API_KEY` or `GEMINI_API_KEY` for key-based testing, or `GOOGLE_CLOUD_PROJECT` with configured ADC.

Run the exact matched pilot:
```bash
python experiments/run_fleurs_validation_four_language.py \
  --out-dir /tmp/sovereign-gemini-35-fleurs \
  --models pravega_beam gemini_35_transcribe \
  --sample-count-per-language 30 \
  --seed 20261229 \
  --threads 4 \
  --bootstrap-replicates 2000 \
  --allow-gemini-api
```

To compare against the earlier Gemini Transcribe 1 generation on the same recordings, use `gemini_transcribe_1` as a separate model selection. Do not merge generations into one result.

## 5. Pilot cost estimate

The pinned 120-clip FLEURS sample (30 clips in each of Assamese, Bengali, Hindi and Odia) contains **1,435.5 seconds / 23.925 minutes** of audio, measured from the already completed Pravega baseline artifact's per-clip durations. Google's current published Gemini 3.5 Transcribe blended estimate is **US$0.0051 per audio-minute**, including its typical input and output assumptions. On that exact sample, the estimated transcription charge is approximately **US$0.122 (about 12.2 cents)**. This is an estimate, not a provider quote; actual billed tokens, taxes, currency conversion, project discounts, minimum charges or pricing changes may differ. Source: https://cloud.google.com/model-garden/pricing (Gemini 3.5 Transcribe section; checked 29 December 2026).

The API benchmark is deliberately small and cost-bounded. Do not expand to the full validation corpus or add more languages until the pilot's output is inspected.

## 6. Reporting requirements

Record:
- exact FLEURS revision, validation split, deterministic clip count/seed and per-audio SHA-256;
- model ID, SDK version, Google Cloud project identifier (not credentials), region and request mode;
- published readiness per language;
- per-language WER/CER, macro and micro figures;
- paired sentence-group bootstrap intervals against Pravega;
- per-clip end-to-end API latency, clearly distinguished from local CPU inference;
- model-call failures, empty transcripts, retry count and any billing information exposed by the provider;
- timestamp of the run.

FLEURS does not expose reliable speaker IDs in the converted rows, so uncertainty is sentence-group clustered, not speaker-clustered. It is read speech, not spontaneous conversation. Thirty clips per language is a development screen, not final evidence. An independent speaker-disjoint and natural-speech test remains necessary.

## 7. Relationship to the open SOVEREIGN objective

Gemini 3.5 Transcribe is an external accuracy reference only:
- it is a hosted service, not downloadable open weights;
- it cannot be bundled into the offline CPU SOVEREIGN runtime;
- API output is not automatically eligible for SOVEREIGN training or distillation; separate terms and output-rights review is required;
- model/provider updates are not pinned by a local weight revision.

The SOVEREIGN product target remains independently released model weights, clear data/model provenance, a reproducible training recipe and a quantized offline CPU edition. The Gemini comparison measures the competitive quality gap; it does not alter the openness requirement.

## 8. Current execution status

The repository's one-time opt-in attempt was triggered by GitHub Actions run [52518138479](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52518138479). The Gemini job reached its credential preflight and stopped because neither `GOOGLE_API_KEY` nor `GEMINI_API_KEY` was configured as a repository secret, and no `GOOGLE_CLOUD_PROJECT` was available. The preflight ran before FLEURS sample loading; **no audio was sent to Google and no API charge was incurred**.

The local CPU benchmark in the same workflow is running independently. Once the repository has an API-key secret or ADC environment, the manual opt-in job is ready to execute the same 120 clips without further code changes.
