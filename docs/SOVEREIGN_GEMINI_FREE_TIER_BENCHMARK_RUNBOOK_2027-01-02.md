# SOVEREIGN — no-cost Gemini Transcribe 1 benchmark runbook

**Date:** 2 January 2027  
**Branch:** `sovereign-tinyasr-student-distill-2026-12-30`  
**Mode:** Gemini Developer API Free tier only. No Vertex AI, no paid APIs, no billing-enabled project.

## 1. Verified free-tier route

Google's official Gemini Developer API pricing table lists Gemini Transcribe 1 input and output as **Free of charge** on the Free tier. The official rate-limit page currently lists:

| Free-tier limit | Documented value |
|---|---:|
| Requests per minute | 30 |
| Input tokens per minute | 100,000 |
| Requests per day | 300 |

Sources:
- Pricing: https://ai.google.dev/gemini-api/docs/pricing#gemini-transcribe-1
- Rate limits: https://ai.google.dev/gemini-api/docs/rate-limits#gemini-transcribe-1
- Transcription API: https://ai.google.dev/gemini-api/docs/transcribe
- Files API deletion and 48-hour expiry: https://ai.google.dev/gemini-api/docs/files#delete-uploaded

The current experiment sends 90 short public FLEURS validation clips. That is below the published Free-tier daily request quota. The runner waits at least 2.1 seconds between transcription requests, below the 30 RPM limit. Actual project limits can vary and rate limits are not guaranteed.

## 2. Important privacy condition

Google's Free-tier pricing table states that Free-tier content may be used to improve its products. Therefore this workflow is intentionally restricted to the **public FLEURS validation audio** already used in the repository's matched benchmark. Do not use this route for private voice recordings, customer data, personal information or confidential audio.

The runner uses the Gemini Files API and deletes each uploaded sample immediately after the corresponding inference request (best effort). Google also documents automatic deletion of uploaded Files API content after 48 hours.

## 3. Keep the project genuinely free

Create a separate project in Google AI Studio with **no billing account attached**, then create a Gemini API key for that project:

1. Open https://aistudio.google.com/apikey.
2. Use a project that is on the Free tier and has no billing account attached. Do not attach a card or billing account for this benchmark.
3. Create an API key. Do not paste it in chat, source code, an issue or a pull request.
4. In GitHub, open repository **Settings → Secrets and variables → Actions → New repository secret**.
5. Add the secret name `GEMINI_API_KEY` and paste the API key into the secret value field.

A key alone does not prove its project is on the Free tier. The benchmark workflow requires a manual checkbox confirming that the key belongs to a Free-tier project with no billing account attached. If you cannot verify that project status, leave Gemini disabled.

## 4. Run the workflow

Open:

https://github.com/Prakash-codeMaker/AI-ML-Files/actions/workflows/sovereign-indic-competitive-benchmark.yml

Choose **Run workflow** on branch `sovereign-tinyasr-student-distill-2026-12-30`, then select:
- `run_gemini = true`
- `confirm_gemini_free_tier_no_billing = true`

Keep these false:
- `run_sarvam`
- `run_sarvam_auto_language`
- `allow_paid_apis`

The runner uses `GEMINI_API_KEY` with the Gemini Developer API v1beta Interactions API and pins `google-genai==3.12.0`, which includes the documented Interactions API SDK. It does not use Vertex AI or GCP service-account credentials. It sends the explicit per-language BCP-47 hint and uses VERBATIM transcription without custom vocabulary.

The workflow aborts before any Gemini request if the checkbox is not confirmed or the secret is absent. The runner separately checks the confirmation flag before creating a Gemini client. No key value is written to logs or benchmark artifacts.

## 5. What will be reported

The comparison uses the same pinned 90 FLEURS clips as SOVEREIGN and the previous Saaras run:
- 30 Assamese, 30 Bengali and 30 Odia clips.
- Same audio SHA-256 values, Unicode normalizer, WER/CER scorer and paired stratified bootstrap.
- Per-language and macro/micro WER/CER, latency and 95% paired intervals.
- Provider metadata identifies the actual free-tier Gemini Developer API route.
- Public aggregate metrics and audio hashes only; no raw transcript or per-clip hypotheses in artifacts.

The run cannot prove a broad natural-speech win: FLEURS is read speech. A separate speaker-disjoint natural-speech evaluation remains necessary.

## 6. Current no-cost results

The completed free local-only benchmark workflow [#53247737630](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53247737630) compared SOVEREIGN with Hima-ASR Q4 on the same 90 clips:

| System | Macro WER | Macro CER | Mean latency / clip |
|---|---:|---:|---:|
| SOVEREIGN INT4 | 18.826% | 4.640% | 0.390 s |
| Hima-ASR Q4 | 18.048% | 4.514% | 1.425 s |

The paired WER interval for Hima minus SOVEREIGN was approximately [-2.548, +0.958] percentage points and crossed zero. This is not a statistically conclusive accuracy win. Hima ran about 3.65 times slower in this run.

Gemini, SraVaani and Saaras were skipped in that run. No paid provider was called. The optional IndicConformer-120M local comparator is being prepared as another no-cost inference-only experiment; its weight redistribution terms remain unresolved, so its weights or outputs must not be used for training or bundled into the SOVEREIGN release.

## 7. Safety invariant

The only permitted Gemini route in this workflow is the Gemini Developer API Free tier with a confirmed no-billing project. Do not add a Vertex AI fallback, do not add service-account credentials, do not enable paid APIs, and do not reuse a billing-enabled API key. If free-tier availability or quota is exhausted, record the provider as unavailable and stop; do not switch to a paid route.
