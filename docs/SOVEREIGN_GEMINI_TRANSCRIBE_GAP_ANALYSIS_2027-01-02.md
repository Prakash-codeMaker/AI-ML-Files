# SOVEREIGN vs Gemini Transcribe — reverse-engineered gap and global release plan

**Research date:** 2 January 2027  
**Repository:** `Prakash-codeMaker/AI-ML-Files`  
**Branch:** `sovereign-tinyasr-student-distill-2026-12-30`  
**Status:** Research and release plan. A matched Saaras V4 FLEURS DEV run completed with an estimated ₹11.84 ex-GST provider usage; no same-audio Gemini Transcribe 1 result exists, no model has been promoted, and no production routing has changed.

## Free-only execution update — 2 January 2027

Google's current Gemini Developer API pricing page confirms **Gemini Transcribe 1 has a Free tier**: input and output are free of charge, with documented limits of 30 requests/minute, 100,000 input tokens/minute and 300 requests/day. Free-tier content may be used by Google to improve its products. See the official [pricing table](https://ai.google.dev/gemini-api/docs/pricing#gemini-transcribe-1) and [rate-limit table](https://ai.google.dev/gemini-api/docs/rate-limits#gemini-transcribe-1).

The benchmark now supports **three separate Gemini Transcribe 1 routes**:
- Developer API Free tier: `GEMINI_API_KEY` plus a manual no-billing confirmation; Free-tier content may be used by Google to improve its products.
- Developer API Paid tier: the same `GEMINI_API_KEY` request path with billing enabled; Paid-tier content is not used to improve Google's products. This is now the simpler paid-key route and does not require Cloud WIF.
- Google Cloud Paid: separate ADC / Workload Identity Federation route; it remains available if the project prefers Cloud controls.
All routes use the documented Files API + Interactions API transcription flow, VERBATIM mode and explicit language hints for the matched FLEURS slice. The request pacing is conservative (at least 2.1 seconds between calls); each uploaded audio file is deleted immediately after inference on a best-effort basis. Only public FLEURS audio is sent. The Paid Developer API and Cloud routes both enforce a US$5 default estimated run cap plus 15% headroom before the first provider request.

This does **not** prove that an API key is Free-tier; a key linked to a billed project could incur charges. Use a dedicated AI Studio project without a billing account. The workflow fails closed unless the Free-tier confirmation is checked and the `GEMINI_API_KEY` secret exists. Never paste a key into chat or commit it.

## 1. Resolve the competitor name

The exact product string "Gemini SSP 40" does not match a current Google speech-transcription model name that we could verify. This analysis treats the target as Google's dedicated **Gemini Transcribe 1** (`gemini-transcribe-1`) and its live counterpart **Gemini Transcribe Live 1** (`gemini-transcribe-live-1`). These launched in December 2026 and are listed as General Availability. The prior generation is Gemini 3.5 Transcribe; it is a different model and must not be substituted in a Transcribe 1 comparison.

Official product references:
- Gemini Transcribe 1 documentation: https://docs.cloud.google.com/gemini/platform/models/gemini/transcribe-1/
- Gemini Transcribe 1 model card: https://deepmind.google/models/model-cards/gemini-transcribe-1/
- Google's December 2026 model evaluation: https://storage.googleapis.com/deepmind-media/gemini/gemini_transcribe_1_model_evaluation.pdf

If "SSP 40" refers to a different model or internal benchmark label, the exact name/version should be added before treating this analysis as a direct competitor study.

## 2. Executive verdict: are we close?

**We have not yet demonstrated that SOVEREIGN is close to, equal to, or better than Gemini Transcribe 1 in transcription accuracy. There is no completed same-audio SOVEREIGN-versus-Gemini Transcribe 1 run.**

The evidence supports a narrower, useful product direction:

- SOVEREIGN has a functioning offline CPU runtime for seven Indian languages, with Linux x86_64 and Windows x64 preview bundles, CLI and a Python transcription function, plus a localhost HTTP API.
- Four of those seven languages have project-specific read-speech accuracy measurements; Gujarati, Marathi and Punjabi currently have native runtime smoke tests only.
- In the directly matched 90-clip FLEURS comparison against Sarvam Saaras v4, SOVEREIGN was about 4.15x faster per clip on that hosted CPU runner, but Saaras had better WER and CER in all three evaluated languages.
- The current natural-speech pilot is a warning: on 80 Bengali/Odia Indic DiarBench clips, SOVEREIGN's macro WER was 45.467%. That pilot is exploratory and not a broad population estimate, but it rules out claiming conversational or call-centre readiness.
- No SOVEREIGN-trained compact student has passed the native-runtime promotion gate. The deployable baseline is upstream TinyASR INT4 wrapped by SOVEREIGN, not a newly trained SOVEREIGN model.

**The present competitive win is local/offline deployment and measured CPU speed—not accuracy leadership.** We should try to win a precise deployment segment (offline, privacy-sensitive, low-connectivity, low-cost CPU, or a language/domain where a later model genuinely wins), not claim to beat Gemini globally.

## 3. What Gemini Transcribe 1 can do

Google documents more than 85 languages, automatic language identification, code-switching, word-level timestamps, speaker diarization, custom vocabulary (up to 1,000 terms), long-form transcription up to eight hours, and a separate low-latency streaming model. The batch model supports diarization for up to eight speakers on recordings under 15 minutes. Google documents Zero Data Retention via certain stateless Interactions API settings; users must still check applicable Google Cloud/API terms and deployment region.

### Language support among the seven SOVEREIGN languages

| Language | SOVEREIGN runtime | SOVEREIGN accuracy evidence | Gemini Transcribe 1 readiness |
|---|---|---|---|
| Assamese | Native smoke passed | Small FLEURS benchmark | Experimental |
| Bengali | Native smoke passed | Small FLEURS + Saaras matched comparison | Experimental |
| Gujarati | Native smoke passed | No project-specific accuracy benchmark | Experimental |
| Hindi | Native smoke passed | Small FLEURS benchmark | Supported |
| Marathi | Native smoke passed | No project-specific accuracy benchmark | Experimental |
| Odia | Native smoke passed | Small FLEURS + Saaras matched comparison | Experimental |
| Punjabi | Native smoke passed | No project-specific accuracy benchmark | Experimental |

This table is not a quality ranking. Google's "Experimental" readiness label is not evidence that a language performs poorly; similarly, SOVEREIGN's runtime smoke test only proves the model loads and executes, not that its transcripts are accurate. Google recommends supplying language hints when the language is known.

## 4. Numeric evidence — keep unlike tests separate

### A. SOVEREIGN vs Saaras v4: actual same-audio test

The completed project run used the same 90 FLEURS validation clips (30 each Assamese, Bengali and Odia), pinned audio hashes, matching normalization and paired bootstrap analysis. Publisher TEST data was not accessed.

| Metric | SOVEREIGN upstream INT4 | Saaras v4 |
|---|---:|---:|
| Macro WER | 18.826% | **15.223%** |
| Macro CER | 4.640% | **3.492%** |
| Mean latency per clip | **0.492 s** | 2.042 s |
| Mean real-time factor | **0.0404** | 0.1679 |

Saaras minus SOVEREIGN macro WER was -3.573 percentage points (95% paired interval [-5.116, -1.889]); CER was -1.139 points (95% interval [-1.868, -0.470]). Both intervals exclude zero on this sample. Saaras had lower WER and CER in each of the three evaluated languages. SOVEREIGN was approximately 4.15x faster per clip in that runner. This is a narrow read-speech result, not a general population ranking.

Detailed report and artifact:
- https://github.com/Prakash-codeMaker/AI-ML-Files/blob/sovereign-tinyasr-student-distill-2026-12-30/docs/SOVEREIGN_SAARAS_V4_MATCHED_BENCHMARK_2027-01-01.md
- Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53138254700

### B. SOVEREIGN vs Gemini Transcribe 1: no same-audio result yet

The initial benchmark workflow skipped Gemini because Google Cloud service-account/project credentials were absent and paid-provider opt-in was false. No Gemini audio was sent in that run. The current branch now uses the separate Gemini Developer API Free tier route described above; a direct result still does not exist until a Free-tier API key is placed in the private `GEMINI_API_KEY` Actions secret and the workflow is dispatched with the no-billing confirmation.

Google's own December 2026 FLEURS table reports these Gemini Transcribe 1 batch values:
- Bengali (India): 12.71
- Hindi: 6.09
- Marathi: 11.98

These are Google's reported FLEURS results (WER for these alphabetic-script rows). They are reference points, **not direct comparisons** to SOVEREIGN: the public table does not establish that Google's exact audio rows, split, sample selection, text normalization and decoding protocol match the project's pinned manifest. SOVEREIGN's separate 90-clip FLEURS sample reports Bengali WER 15.660%, which is directionally behind 12.71 but cannot be called a measured 2.95-point head-to-head deficit. We do not have corresponding apples-to-apples published Google figures for Assamese, Gujarati, Odia or Punjabi in that table. The SOVEREIGN Marathi accuracy baseline is not yet benchmarked.

Google's global claims (for example, Artificial Analysis WER and a 25-language FLEURS summary) must not be compared numerically with our small Indic-only FLEURS sample. Dataset, language mixture and scoring differ.

### C. Gemini 3.5 Transcribe is not Transcribe 1

Project Vaani's December 2026 evaluation reports a simple equal-language average across 18 languages and nine test sets: SraVaani 1.5 20.1%, Saaras v4 20.9%, and Gemini 3.5 Transcribe 35.7%. That is useful context for the previous Gemini transcription generation, but it is not a Gemini Transcribe 1 result and is not a SOVEREIGN comparison. Do not relabel it as such.

Project Vaani also reports 67 language/dialect coverage including all 22 Scheduled Indian Languages and code-switching support for SraVaani 1.5. This is a strong open-source peer and a relevant target to study; it is not proof that SraVaani beats Gemini Transcribe 1 on our evaluation set.

## No-cost local competitor results — 2 January 2027

The branch completed an additional **free CPU-only** diagnostic against two open/on-device model options. Same 90 FLEURS validation clips (30 each Assamese, Bengali and Odia), exact manifest SHA-256 `f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d`, common WER/CER normalization and paired 2,000-resample bootstrap:

| System | Macro WER | Macro CER | Mean latency/clip |
|---|---:|---:|---:|
| SOVEREIGN upstream TinyASR INT4 | 18.826% | 4.640% | **0.476 s** |
| Hima-ASR Q4 ONNX | **18.154%** | 4.638% | 1.687 s |
| IndicConformer-120M CTC ONNX | 18.714% | 4.815% | 0.585 s |

Neither candidate's paired 95% interval for WER or CER excludes zero. Hima's WER delta versus SOVEREIGN was -0.681 percentage points (95% CI [-2.542, +1.289]); IndicConformer's was -0.096 points (95% CI [-1.868, +1.732]). No statistically reliable aggregate improvement is established. SOVEREIGN was the fastest of the three in this CI runner, but this is not a consumer-device performance guarantee.

Hima's Odia WER (18.214% versus SOVEREIGN 22.067%) is a research lead only. Do not promote it without a larger speaker-disjoint Odia evaluation. IndicConformer license provenance remains unresolved (Hub metadata MIT vs earlier CC-BY-4.0 note); it was inference-only and is not a training/distribution source.

Full report: [SOVEREIGN free CPU ASR benchmark](SOVEREIGN_FREE_CPU_ASR_BENCHMARK_2027-01-02.md). Workflow: [#53249924669](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53249924669).

Gemini Transcribe 1 Free tier and Saaras were skipped. **No Gemini call and no paid provider request occurred.** The direct Gemini comparison remains blocked on a private `GEMINI_API_KEY` from a project with no billing account attached, plus explicit manual no-billing confirmation.

## 5. Gap analysis — what currently prevents a credible Gemini win?

### Accuracy and language evidence
1. No direct Gemini Transcribe 1 paired run exists.
2. Gujarati, Marathi and Punjabi have no project-specific accuracy benchmarks.
3. Read-speech evidence is small. The 80-clip natural-speech pilot is substantially worse and warns against extrapolating FLEURS results to conversation.
4. Odia is a visible quality weakness in the current baseline and should be investigated using new speaker-disjoint DEV data, not repeated tuning on the existing FLEURS slice.
5. Adapted student candidates have not earned promotion. Do not call the 64-update experiments a trained production-quality model.

### Product capability gap
Gemini Transcribe 1 provides automatic language detection, code-switching, streaming via Live 1, long-form processing, word timestamps, speaker diarization and custom vocabulary. SOVEREIGN 0.1 currently requires an explicit language code and does not provide those qualified capabilities. It has a narrower proposition: offline local execution with no hosted transcription API dependency.

### Deployment proof gap
The preview bundles target Linux x86_64 and Windows x64. We have not qualified macOS, ARM64, Android/iOS, browser/WASM, a PyPI wheel, streaming or on-device smartphone performance. Package size alone is not enough: publish measured resident memory, cold-start, p50/p95 latency and energy on named hardware before advertising an edge advantage.

### Data and governance gap
The mixed root repository intentionally has no blanket project-wide LICENSE. The SOVEREIGN runtime bundle now has a scoped Apache-2.0 grant in `LICENSE-SOVEREIGN`, limited to the enumerated original runtime package files. TinyASR runtime/weights retain Apache-2.0; the embedded Silero VAD has a separate MIT notice; the TinyASR model card's YODAS v3 CC BY 3.0 attribution is preserved. Do not interpret the scoped file as licensing the whole repository or third-party components.

## 6. The exact experiment that will answer “can we beat Gemini?”

Run a new, pre-registered benchmark in two stages. Use only the Gemini Developer API Free tier through an AI Studio project with no billing account attached; send only public FLEURS validation audio. The Free tier is not suitable for private or confidential audio because Google states Free-tier content may be used to improve its products.

### Stage 1 — low-cost matched FLEURS reproduction
- Use the exact pinned 90-clip manifest already used in the Saaras comparison, retaining identical audio bytes and audio hashes.
- Run SOVEREIGN and Gemini Transcribe 1 on the same WAVs.
- Primary condition: known language hints for both systems; Gemini VERBATIM transcription; no custom vocabulary or cleanup.
- Secondary condition: Gemini without language hints to measure auto-language-identification end-to-end, separately labelled. Do not compare this with SOVEREIGN's gold-language condition as if the information provided were equal.
- Score using the same Unicode NFC/casefold normalizer, report WER and CER by language, macro and micro, plus paired language-stratified bootstrap intervals (2,000+ replicates).
- Capture per-file latency, time-to-first-result, API/network time and model inference time separately where observable.
- Report exact provider/model ID, date, API region, parameters, billing estimate, final billing and failures. Do not persist raw hypotheses or transcripts in public artifacts; aggregate metrics and audio hashes only.

This experiment can add a first direct result for Assamese/Bengali/Odia. The existing 120-clip four-language evaluation can be reused only if the exact manifest and scoring contract are retained, with a separate new artifact.

### Budget preflight now implemented (2 January 2027)

The benchmark CLI and manual GitHub Actions workflow now use Gemini Developer API Free tier only. When `run_gemini=true`, the runner requires `--gemini-free-tier-confirmed`, and the workflow requires the `confirm_gemini_free_tier_no_billing=true` input plus a private `GEMINI_API_KEY` secret. Paid Vertex AI credentials, GCP project IDs and service-account JSON are not used.

Google lists Gemini Transcribe 1 as Free of charge on the Developer API Free tier, subject to the published request/token quotas and project eligibility. The project must have no billing account attached. This is not a guarantee that any arbitrary key is free: keys associated with billing-enabled projects must not be used. No Gemini request has been made by this change.

### Stage 2 — real-world speaker-disjoint qualification
- Build a private, consented evaluation set across all seven languages with regional speakers and multiple recording conditions.
- Stratify natural speech, read speech, 8 kHz telephone, background noise, code-switching, short replies, long recordings and overlapping speakers.
- Use speaker/recording-cluster bootstrap intervals, not utterance-only resampling.
- Score WER/CER and human-reviewed critical entity accuracy: people, place names, amounts, dates, IDs, phone numbers, bank references and proper nouns.
- Include faithful/verbatim and cleaned/SMART output modes as distinct tests.
- Do not use this held-out set for training, pseudo-label thresholds, keyterm selection or decoder tuning.

### Promotion gate
A SOVEREIGN model can be described as outperforming Gemini only for a named language, dataset, condition and hardware when the paired speaker-cluster 95% WER interval is below zero, CER and critical entity accuracy do not materially regress, there is no unexplained language regression, and latency/memory/package metrics are measured on named devices. A universal superiority claim needs independent replication across multiple datasets and conditions.

## 7. How to present SOVEREIGN worldwide — ship by user type

The best release is not one giant download. Provide several entry points from the same pinned, tested engine:

| Audience | Best format | What it should do | Status |
|---|---|---|---|
| Non-technical user | Web demo / hosted Space | Upload audio, choose language, see transcript and delete/session policy | Next; not shipped |
| Windows user | ZIP + one-click PowerShell/GUI launcher | Offline file transcription | Preview bundle exists |
| Linux / server operator | ZIP + CLI + Docker | Offline transcription or local REST service | ZIP/CLI ready; Docker CI being fixed |
| Python developer | Python SDK / eventually PyPI wheel | `transcribe_file()`, batch processing and local REST client | Function exists; wheel not shipped |
| Application developer | HTTP REST API + OpenAPI docs | Upload audio, choose explicit language, return text/metadata | Local API implementation exists |
| Researcher | Colab/Kaggle notebooks + reproducible manifests | Reproduce benchmarks, inspect error profiles, compare models | Research workflows exist; public tutorials next |
| Mobile/edge developer | Android ARM64 / iOS Core ML or ONNX package | Local transcription on phones and embedded devices | Research roadmap; not supported in 0.1 |
| Browser developer | WebAssembly/Web Worker package | Local client-side audio without uploading recordings | Future architecture work; not supported in 0.1 |

### Recommended public entry points
1. GitHub repository: source, issues, versioned releases, checksums, security policy and contributing guide.
2. Hugging Face: model card, model provenance, pinned weight revision, language scorecards and (later) a Gradio Space with explicit consent and upload-retention notice.
3. Python package: stable versioned API, typed return schema, examples and semantic versioning.
4. Docker Hub/GHCR: multi-arch image only when each target architecture passes native CI and runtime smoke.
5. Colab/Kaggle: no-code evaluation notebook, clear CPU limitations, and no hidden credentials.
6. A simple landing page: “Choose your path” cards for Windows, Linux, Python, API, Docker, Research and Mobile roadmap.

### Every release should include
- A one-page language matrix showing runtime availability separately from accuracy evidence.
- A benchmark card per language and condition, including dataset version, sample size, WER/CER, confidence intervals, latency, hardware and known limitations.
- A transparent model card naming upstream TinyASR, architecture, separate model packs, exact weight/runtime commits and data attribution.
- SHA-256 checksums, release tags, container digest, build provenance, dependency/SBOM record, security reporting path and versioned changelog.
- A privacy statement: offline CLI makes no inference API call; hosted demos and user-operated HTTP deployments have their own data flow.
- A clear warning that the 0.1 preview is not fully accurate for all seven languages and does not represent all 22 Scheduled Languages.

## 8. Recommended positioning and launch sequence

### Positioning we can defend today
> **SOVEREIGN is a local-first, CPU speech-recognition toolkit exposing seven Scheduled Indian Languages through offline Linux and Windows runtimes. Four languages have small project-specific accuracy evaluations; the other three have runtime smoke tests only. It is designed for developers who need local inference and control over where audio is processed.**

Do not say “beats Gemini”, “best Indian ASR”, “all 22 languages”, “seven languages fully benchmarked”, “conversation-ready”, or “trained by SOVEREIGN” in the 0.1 announcement.

### Phased global launch
- **0.1 preview:** pass fresh Linux/Windows/Docker CI after scoped-license hardening, complete independent clean-machine tests, publish immutable tagged archives, checksums, model card and benchmark report.
- **0.2 developer usability:** Python wheel, stable REST schema, Colab notebook, sample audio (appropriately licensed), Hugging Face demo, installation troubleshooting and language-specific scorecards.
- **0.3 broader hardware:** macOS, ARM64 Linux, Android and WebAssembly only after native build/inference tests and memory/latency measurement.
- **0.4 quality competition:** complete direct Gemini Transcribe 1 benchmark, a speaker-disjoint seven-language natural-speech set, Odia/Hindi improvement work and a domain pilot (finance, civic services, education or customer support).

## 9. Current release integrity — do not hide this

- PR #18 remains a draft, unmerged pull request. Main branch and protected production routes have not been changed.
- The prior Docker build issue was corrected and passed the earlier CI run. A new hardening change now adds scoped code and Silero VAD license files plus a VAD checksum check; the updated Docker build must pass CI again before it is called verified.
- The Gemini comparison path now uses Developer API Free tier only. It still requires a private `GEMINI_API_KEY` secret from a project with no billing account attached and a workflow confirmation. Google says Free-tier content may be used to improve its products; only public FLEURS audio is in scope.
- A scoped Apache-2.0 runtime license has been added; the whole mixed repository remains intentionally unlicensed by a root-level blanket grant.
- Linux/Windows preview artifacts are temporary Actions artifacts, not durable GitHub Releases.
- The first paid Developer API attempt (workflow [#53316951286](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53316951286)) stopped at preflight because the repository `GEMINI_API_KEY` secret was absent. No audio was staged or sent, and no Gemini usage was incurred.
- The paid Gemini Developer API route is configured to use the same AI Studio API key flow, with a US$5 estimated cost cap plus 15% headroom enforced before upload. It does not require Cloud WIF. Add the key privately at GitHub repository Settings → Secrets and variables → Actions → Secrets, with name `GEMINI_API_KEY`; never paste it in chat.
- The separate paid Google Cloud route still requires `GCP_PROJECT_ID`, `GCP_WORKLOAD_IDENTITY_PROVIDER` and `GCP_SERVICE_ACCOUNT_EMAIL`. The no-billing Free-tier route remains separate and requires both the key and explicit no-billing confirmation.

**Decision:** do not launch a “Gemini competitor” accuracy campaign or claim that SOVEREIGN beats Gemini until a same-audio matched result exists. The API route is ready for the public FLEURS comparison once the private key is configured.


## Current measured position after the 120-clip Saaras run

The 2 January matched FLEURS DEV comparison used the same 120 public clips across Assamese, Bengali, Hindi and Odia:

- SOVEREIGN upstream TinyASR INT4: **16.080% macro WER**, **4.391% macro CER**.
- Sarvam Saaras V4: **12.954% macro WER**, **3.032% macro CER**.
- Saaras' paired macro-WER advantage: **3.131 percentage points**, 95% utterance-bootstrap interval **[−4.340, −1.869] pp** (Saaras minus SOVEREIGN).
- Mean clip latency: SOVEREIGN **0.550 s**, Saaras **2.071 s**; this was a local CPU versus hosted API comparison and is not a same-hardware speed test.
- Estimated Saaras usage: **₹11.84 ex GST**; actual invoice-level billing was not available in the benchmark artifact.

The run is public FLEURS read speech and is not speaker-disjoint. It does not establish the best system for conversational or noisy Indian speech.

Gemini Transcribe 1 remains unmeasured on this exact audio. Google's published global WER is not an apples-to-apples comparison. The repository's paid Cloud workflow has a US$5 estimated cap and checks the required Workload Identity Federation variables before sending audio; the separate Free-tier route requires a manually verified no-billing project and must not be used for private recordings.


## Paid Gemini Developer API now available without Cloud WIF

Google's current official Developer API documentation shows an API key can authenticate Interactions API requests, billing can be enabled from AI Studio, and Gemini Transcribe 1 has a Paid tier. Google reports an effective blended price of approximately **US$0.0032 per audio minute**; Paid-tier content is not used to improve Google's products. The benchmark now has a separate `run_gemini_developer_paid` option using the repository's `GEMINI_API_KEY` secret, the explicit paid-API marker/input and a US$5 estimate cap with 15% headroom. No Cloud project ID, Workload Identity Provider or service-account email is needed for this route. Only public FLEURS validation audio is sent, and the paid call is skipped safely when the secret is absent.

Sources: [Gemini Developer API setup](https://ai.google.dev/gemini-api/docs/get-started), [Gemini Transcribe 1 pricing](https://ai.google.dev/gemini-api/docs/pricing#gemini-transcribe-1), [audio transcription request guide](https://ai.google.dev/gemini-api/docs/transcribe).
