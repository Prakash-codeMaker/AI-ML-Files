# SOVEREIGN 0.1 — global preview launch kit

**Prepared:** 2 January 2027  
**Target branch:** `sovereign-tinyasr-student-distill-2026-12-30`  
**Purpose:** Review-ready positioning and launch material. A SOVEREIGN-specific Apache-2.0 license has been added with an explicit scope; this document does not authorize a public release, PR merge, checkpoint promotion or production routing change.

---

## 1. Launch decision

SOVEREIGN can be presented as an **early local-first Indic speech-recognition toolkit**, not as an accuracy leader or a Gemini replacement.

The strongest defensible story today is:

- Seven Scheduled Indian Languages are exposed through an offline CPU runtime.
- Linux x86_64 and Windows x64 preview bundles have passed native build and all-seven-language smoke tests in CI.
- The current deployable recognizer is pinned upstream TinyASR INT4 wrapped by SOVEREIGN; it is not a SOVEREIGN-trained model.
- The 90-clip free CPU comparison found SOVEREIGN fastest in the tested GitHub runner, while no challenger showed a statistically reliable aggregate WER/CER improvement.
- Quality evidence is small and uneven. Three exposed languages have runtime smoke tests but no project-specific accuracy benchmark.
- Direct Gemini Transcribe 1 comparison is still unrun.

**Release gate:** `LICENSE-SOVEREIGN` now licenses only the enumerated original runtime package files under Apache-2.0; it does not license the whole mixed repository. Separate TinyASR Apache-2.0 and Silero VAD MIT notices are now included in both bundles and the Docker image. Fresh hardening builds and package installs now pass: Linux + Docker [#53253768935](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53253768935), including the clean Linux ZIP job; Windows [#53253774435](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53253774435), including the clean Windows ZIP job. Both clean-runner jobs install the actual extracted ZIP, exercise all seven CLI routes, and test the local API upload path. Independent physical consumer-machine installs and a durable versioned release are still pending. This remains a launch-preparation kit, not a green light to announce a distributable release.

## Physical-device check included in the ZIPs

Both platform bundles now include a local diagnostic:
- Windows: double-click `VERIFY_INSTALL.bat`.
- Linux: run `./VERIFY_INSTALL.sh`.

Provide a 10–60 second speech recording and its known language code. The checker verifies package/model hashes and performs one local CPU transcription. Its JSON report includes system and timing information but excludes the transcript and full audio path. Inference remains local; the audio is not uploaded.

The diagnostic passed on both extracted ZIPs in fresh hosted runners: Windows job `164921380657` ([workflow #53254939178](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53254939178)) and Linux job `164922014540` ([workflow #53255021923](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53255021923)). CI used a generated tone to test installation plumbing, not speech quality. A real recording on a physical target machine is still required for device-specific validation.

## 2. Public positioning

### Recommended one-line description

> SOVEREIGN is a local-first CPU speech-recognition toolkit exposing seven Scheduled Indian Languages through offline Linux and Windows runtimes.

### Short description

SOVEREIGN is an early-stage speech-recognition toolkit for developers exploring local inference across seven Indian languages: Assamese, Bengali, Gujarati, Hindi, Marathi, Odia and Punjabi. Its preview runtime runs locally on CPU, with Linux x86_64 and Windows x64 bundles and a localhost API option. The project publishes its evaluation limits and model provenance: current quality results cover only a subset of the exposed languages, and the deployable baseline is upstream TinyASR INT4 rather than a newly trained SOVEREIGN model.

### Audience-specific message

| Audience | Message | Do not imply |
|---|---|---|
| Privacy- and offline-oriented developers | Run transcription locally without sending audio to a hosted transcription API during local inference. | That every deployment interface is automatically private; operators control their own API hosting and logs. |
| Indian-language developers | Experiment with seven exposed language codes using one local runtime interface. | That all seven have equivalent accuracy or that all 22 Scheduled Languages are supported. |
| Edge/CPU engineers | Compare local CPU inference and inspect reproducible benchmark methods. | Guaranteed performance on every laptop, phone or embedded device. |
| Researchers | Reproduce the FLEURS diagnostic and inspect per-language limitations. | That the current small read-speech sample represents conversational speech or all speakers. |
| Application developers | Integrate through the local Python function or localhost HTTP API. | A stable, semver-governed SDK or PyPI package; neither is shipped in 0.1. |

## 3. Language coverage matrix

Runtime availability and accuracy evidence must always be shown separately.

| Language | Code | Runtime smoke test | Project-specific accuracy evidence |
|---|---|---:|---|
| Assamese | `as` | Passed | Small FLEURS evaluation |
| Bengali | `bn` | Passed | Small FLEURS and matched comparator evaluations |
| Gujarati | `gu` | Passed | Not yet benchmarked |
| Hindi | `hi` | Passed | Small FLEURS evaluation |
| Marathi | `mr` | Passed | Not yet benchmarked |
| Odia | `or` | Passed | Small FLEURS and matched comparator evaluations |
| Punjabi | `pa` | Passed | Not yet benchmarked |

The preview exposes 7 of the 22 languages in the Eighth Schedule. Do not describe it as supporting “all Indian languages.”

## 4. Evidence card

### Free CPU diagnostic — 2 January 2027

Matched Google FLEURS validation sample: 90 clips, 30 each Assamese, Bengali and Odia. All systems used the same audio hashes and scoring implementation. Lower WER/CER is better.

| System | Macro WER | Macro CER | Mean latency / clip |
|---|---:|---:|---:|
| SOVEREIGN upstream TinyASR INT4 | 18.826% | 4.640% | **0.476 s** |
| Hima-ASR Q4 ONNX | **18.154%** | 4.638% | 1.687 s |
| IndicConformer-120M CTC ONNX | 18.714% | 4.815% | 0.585 s |

Neither challenger established a statistically reliable aggregate accuracy improvement over SOVEREIGN. The paired 95% confidence intervals for both WER and CER crossed zero. SOVEREIGN was fastest in this GitHub-hosted CPU runner; do not convert these timings into a general laptop or mobile performance promise.

Hima's Odia result is a research lead, not a routing decision. IndicConformer's model-license provenance remains unresolved and it was used inference-only.

**Reproducibility:** manifest SHA-256 `f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d`; 2,000 paired bootstrap resamples stratified by language and sampled by utterance. This is not speaker-disjoint.

### Important quality limitation

A separate 80-clip natural-speech pilot covering Bengali and Odia measured 45.467% macro WER and 34.088% macro CER for the SOVEREIGN INT4 baseline. It is exploratory, but it is a strong warning not to market the preview as conversation-ready, call-centre-ready or robust to noisy telephony.

### Gemini comparison status

There is no same-audio SOVEREIGN-versus-Gemini Transcribe 1 result. Google's published numbers are reference context only, not a head-to-head comparison. The branch contains a Free-tier-only workflow path, but it has not been executed because a private Gemini API key from a project with no billing account is not configured. No Gemini request or paid provider request was made.

## 5. Approved and prohibited claims

### Claims supported by current evidence

- “Local-first” and “offline CPU inference” for the local CLI/runtime path.
- “Seven Indian-language runtime codes are exposed.”
- “Linux x86_64 and Windows x64 preview bundles passed CI build and smoke tests.”
- “Current baseline uses pinned upstream TinyASR INT4.”
- “Small FLEURS accuracy measurements exist for Assamese, Bengali, Hindi and Odia.”
- “Gujarati, Marathi and Punjabi passed runtime smoke tests but still need project-specific accuracy evaluation.”
- “The tested CPU runner showed lower per-clip latency for SOVEREIGN than the two local comparator configurations in the reported run.”

### Claims to avoid

- “Beats Gemini,” “Gemini-level accuracy,” “best Indian ASR,” or “state of the art.”
- “Supports all Indian languages” or “all seven languages accuracy-validated.”
- “Conversation-ready,” “call-centre-ready,” “telephony-grade,” or “noise robust.”
- “SOVEREIGN-trained model” or “20 MiB production model.”
- “Works on mobile,” “ARM64,” “macOS,” “browser,” or “streaming” for the 0.1 preview.
- “The entire AI-ML-Files repository is Apache-2.0” or any statement that the scoped SOVEREIGN license overrides third-party model/source licenses.
- Any general device-speed claim based solely on GitHub-hosted CI timings.

## 6. Draft public announcement

Use this only after the independent physical-device, durable-artifact and release gates are closed; the fresh hosted-runner ZIP installation gates now pass.

> **Introducing SOVEREIGN 0.1 preview — local-first speech recognition for seven Indian languages.**
>
> We are building a CPU-friendly toolkit for developers who want to experiment with speech recognition while keeping inference local. The preview exposes Assamese, Bengali, Gujarati, Hindi, Marathi, Odia and Punjabi through Linux and Windows runtimes.
>
> The current engine is a pinned upstream TinyASR INT4 model integrated into the SOVEREIGN runtime. We are publishing benchmark methods and limitations alongside the code: accuracy evidence is still small, three exposed languages need dedicated evaluation, and conversational robustness is not established.
>
> This is an early developer preview—not a claim of beating hosted models. Our next milestones are stronger speaker-disjoint evaluation, a reproducible developer experience, and a carefully controlled same-audio comparison with Gemini Transcribe 1.
>
> We welcome reproducibility reports, language-specific evaluation help and engineering feedback.

## 7. Draft social posts

### X post

SOVEREIGN is an early local-first Indic ASR toolkit: 7 exposed languages, offline CPU inference, and Linux/Windows preview builds.

We’re publishing the limits too: 4 languages have small accuracy evaluations; 3 still need benchmarks. No “beats Gemini” claims.

### LinkedIn post

I’ve been working on SOVEREIGN, an early local-first speech-recognition toolkit for seven Indian languages.

The current preview focuses on practical local CPU execution across Linux and Windows. The important part of this milestone is not a broad accuracy claim: we have started publishing matched evaluations, confidence intervals, model provenance and known failure modes.

The current runtime wraps a pinned upstream TinyASR INT4 model; it is not yet a newly trained SOVEREIGN model. Our next work is language-specific evaluation, natural-speech robustness and an apples-to-apples comparison against current hosted transcription systems.

I’m especially interested in feedback from Indic-language researchers and developers working on offline or privacy-sensitive applications.

## 8. Launch checklist

### Must close before a public distributable 0.1 release

- [x] Add a project-scoped Apache-2.0 license for the enumerated original runtime bundle files; keep the mixed repository and third-party sources outside its scope.
- [ ] Reconcile and ship all third-party model/runtime notices and attribution.
- [x] Re-run Linux, Windows and Docker CI after license/provenance hardening (runs #53252777798 and #53252777735; green on feature commit `8f8ea1e3bf42bb66b513deefd22bb52b4d78e075`).
- [ ] Test clean installs on independent Linux and Windows machines.
- [ ] Publish durable GitHub Release assets with SHA-256 checksums; do not rely on expiring Actions artifacts.
- [ ] Publish a model card and per-language benchmark card with dataset/split, manifest, scoring, confidence intervals, hardware and known limitations.
- [ ] Add changelog, support/issue path, security reporting instructions and build provenance.
- [x] Verify extracted ZIPs and the bundled diagnostic on fresh Linux/Windows hosted runners.
- [ ] Run the bundled diagnostic with representative speech on independent physical consumer machines.

### Next evidence milestones

1. Benchmark Gujarati, Marathi and Punjabi with authorized data.
2. Build a speaker-disjoint natural-speech test across all seven languages.
3. Review critical entities: names, places, amounts, dates, IDs and phone numbers.
4. Measure resident memory, cold start, p50/p95 latency and energy on named consumer hardware.
5. Complete the matched Gemini Transcribe 1 Free-tier experiment only after confirming the project has no billing account; public FLEURS audio only.
6. Investigate Hima's Odia result on a larger held-out set without tuning on the test split.
7. Resolve IndicConformer license provenance before any use beyond inference-only comparison.

## 9. Distribution status for the preview

| Route | Current state | Public wording |
|---|---|---|
| Linux x86_64 ZIP | Build + Docker passed; clean ZIP install, seven CLI routes, API upload and bundled device diagnostic passed on a fresh Ubuntu runner | “Linux x86_64 preview bundle” |
| Windows x64 ZIP | Build passed; clean ZIP install, seven CLI routes, API upload and bundled device diagnostic passed on a fresh Windows runner | “Windows x64 preview bundle” |
| Python integration | Function exists; no stable PyPI wheel | “Python function available in source bundle” |
| Local HTTP API | Localhost API implementation exists and CI smoke-tested | “Local HTTP API preview” |
| Docker | Hardened image build and HTTP smoke checks passed on GitHub CI; independent clean-host verification remains | “Experimental Docker path” |
| macOS / ARM64 / mobile / browser | Not qualified | Do not advertise as supported |
| Web demo / hosted Space | Not shipped | Roadmap only |

## 10. References in this repository

- [Free CPU benchmark report](SOVEREIGN_FREE_CPU_ASR_BENCHMARK_2027-01-02.md)
- [Gemini Transcribe gap analysis and experiment plan](SOVEREIGN_GEMINI_TRANSCRIBE_GAP_ANALYSIS_2027-01-02.md)
- [Open-source release readiness](SOVEREIGN_OPEN_SOURCE_RELEASE_READINESS_2027-01-01.md)
- Benchmark workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53249924669
- Linux bundle workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53247806407
- Windows bundle workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53247806391

---

**Maintainer decision required:** confirm that the named copyright holder is authorized to license every file in the enumerated scope and review the scoped Apache-2.0 grant. Representative-speech testing on physical consumer hardware, a durable public release, and authorization for PR landing remain outstanding. This kit does not publish new external model assets, merge PR #18 or alter protected runtime routes.
