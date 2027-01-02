# SOVEREIGN Paid ASR Provider Benchmark Setup

**Date:** 2 January 2027  
**Scope:** Explicit, cost-capped comparisons against Gemini Transcribe 1 and Sarvam Saaras V4 using public FLEURS validation audio only.

## What the workflow now does

The competitive workflow stages 30 public FLEURS validation clips each from Assamese, Bengali, Hindi and Odia (120 clips total). It checks the exclusion ledger and never accesses the publisher TEST split. All providers receive the same local files and language hints where supported.

Provider routes are kept separate:

- SOVEREIGN TinyASR INT4: local CPU, no API cost.
- Hima-ASR Q4: local CPU, no API cost.
- IndicConformer-120M: local CPU, no API cost.
- SraVaani 1.5: gated Hugging Face weights; requires accepted model access and the HF_TOKEN secret.
- Saaras V4: paid Sarvam API; requires SARVAM_API_KEY and the explicit paid-API workflow input.
- Gemini Transcribe 1 Free tier: AI Studio API key; only public audio. Google states Free-tier content may be used to improve its products.
- Gemini Transcribe 1 Paid Developer API: same AI Studio API-key route with billing enabled; paid-tier content is not used to improve Google's products. Requires explicit `allow_paid_apis` opt-in and the per-run USD estimate cap.
- Gemini Transcribe 1 Cloud: alternate paid Google Cloud route with Workload Identity Federation; no permanent JSON service-account key.

## Configure repository secrets

In GitHub repository Settings → Secrets and variables → Actions → Secrets, add only the credentials you have accepted terms for:

- SARVAM_API_KEY: Sarvam API key for Saaras V4.
- HF_TOKEN: Hugging Face read token after accepting SraVaani model access (also required by the existing gated IndicVoices evaluation workflow).
- GEMINI_API_KEY: AI Studio API key for either the Free route or Paid Developer API route. The workflow option and repository billing tier must match: Free requires explicit no-billing confirmation; Paid requires explicit paid opt-in. Do not paste the key into chat.

Do not paste any key into a chat, commit, issue, workflow file or benchmark artifact.

## Configure Google Cloud Workload Identity Federation

The paid Gemini Cloud route uses the repository's GitHub OIDC identity and a Google service account. Configure Google Cloud once:

1. Create or choose a Google Cloud project with billing enabled and Gemini Transcribe 1 access.
2. Create a Workload Identity Pool and a GitHub OIDC provider trusting https://token.actions.githubusercontent.com.
3. Restrict the provider attribute condition to this repository and the research branch (or a dedicated protected GitHub environment). Do not trust every repository under an organization.
4. Create a dedicated service account for the benchmark only.
5. Allow the GitHub principal set for this repository to impersonate the service account with roles/iam.workloadIdentityUser.
6. Grant that service account only the model invocation permissions needed for Gemini Transcribe 1.
7. Confirm the project billing budget and Cloud quota are configured independently of this workflow's estimate cap.

Add these GitHub Actions repository Variables in Settings → Secrets and variables → Actions → Variables:

- GCP_PROJECT_ID: project ID, not project number.
- GCP_GEMINI_LOCATION: us or eu only.
- GCP_WORKLOAD_IDENTITY_PROVIDER: full provider resource name, e.g. projects/123456789/locations/global/workloadIdentityPools/github/providers/sovereign-repo.
- GCP_SERVICE_ACCOUNT_EMAIL: dedicated service-account email.

Google's current Gemini Transcribe 1 documentation lists us and eu multi-regions. It does not document an India multi-region for this model. Do not send sensitive/private Indian recordings until data-transfer, retention, contract and customer-consent requirements have been reviewed. This initial benchmark sends only public FLEURS audio.

## Cost guardrails

The workflow inputs default to:

- Gemini Transcribe 1 Developer API or Cloud: maximum estimated US$5 per run.
- Saaras V4: maximum estimated ₹500 per run, excluding GST.

The script calculates total audio duration before contacting a paid provider and rejects a run when the estimate plus 15% headroom would exceed its configured cap. Google's current Gemini Transcribe 1 pricing is approximately US$0.0032 per audio minute (input plus text output); the benchmark uses US$0.0032/min and 15% headroom. Saaras is ₹0.49 per audio minute (ex GST).

These are application-level preflight controls, not hard provider billing caps. Configure Google Cloud budget alerts and Sarvam account limits separately. The script does not retry provider requests automatically and writes only aggregate metrics plus audio hashes.

## Dispatch sequence

1. First run without paid APIs to confirm the four-language local comparison.
2. For the Gemini paid-key pilot, dispatch with run_gemini_developer_paid=true, allow_paid_apis=true and max_gemini_cost_usd=5. This route needs GEMINI_API_KEY but not Google Cloud Workload Identity Federation. The alternate Cloud route remains run_gemini_enterprise=true and requires the WIF variables above. Only enable Saaras when SARVAM_API_KEY is installed and its paid option is explicitly selected.
3. Review the run summary and actual Cloud/Sarvam billing telemetry before increasing any cap.
4. Keep Gemini Free-tier and Gemini Cloud results separate; never combine them into one provider label.
5. Do not use FLEURS DEV results for a public leadership claim. Advance to Vistaar and speaker-disjoint IndicVoices / private human-gold gates.

## Interpretation warning

FLEURS is read speech. This controlled 120-clip development comparison is for debugging coverage and establishing an initial matched provider baseline. It is not a final Indian-language leaderboard and does not establish performance on dialects, noisy conversational speech, telephony, code-switching or low-resource districts.


## Latest paid pilot actually executed

On 2 January 2027, workflow run [#53307600790](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53307600790) completed the public 120-clip FLEURS DEV Saaras V4 comparison. The artifact estimates API usage at **₹11.84 ex GST** for 24.165 audio minutes (₹0.49/audio minute); the workflow estimate cap was ₹500 ex GST with 15% headroom. This is an estimate from the report, not a provider invoice. Check Sarvam billing for the exact charge.

The same run deliberately skipped Gemini: the required `GCP_PROJECT_ID`, `GCP_WORKLOAD_IDENTITY_PROVIDER` and `GCP_SERVICE_ACCOUNT_EMAIL` repository variables are not configured. No Gemini audio was sent. Complete the Workload Identity Federation setup above before attempting that route.


## Paid Gemini Developer API route

The current workflow also supports Gemini Transcribe 1 on the **paid Google AI Studio / Gemini Developer API tier** using the same `GEMINI_API_KEY`. Google documents the API-key + Files API + Interactions API request flow and states that Paid-tier content is not used to improve its products. The workflow still sends only public FLEURS audio. It checks the secret before staging audio, then the benchmark computes the expected cost from total audio minutes and enforces the configured USD cap plus 15% headroom before the first upload. The default cap is US$5 per run. See the [official Developer API pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-transcribe-1) and [transcription API request example](https://ai.google.dev/gemini-api/docs/transcribe).

