# SOVEREIGN open-source release readiness — 1 January 2027

## Verification update — 2 January 2027

The original preview packaging runs passed in the hosted CI environments:
- Linux workflow [#53247806407](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53247806407) passed native compilation, model checksum checks, all-seven-language inference smoke tests, archive creation, artifact upload, Docker image build, HTTP server startup, `/healthz`, and seven-language `/v1/languages` response check.
- Windows workflow [#53247806391](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53247806391) passed native compilation, DLL linking, model/licence staging, all-seven-language inference smoke tests and archive creation.
- Their Actions artifacts (Linux `18445408095`; Windows `18444683605`) are temporary 30-day build outputs, not durable GitHub Releases.

A second hardening pass is now verified on feature-branch commit `8f8ea1e3bf42bb66b513deefd22bb52b4d78e075`:
- Added a **SOVEREIGN-only Apache-2.0 license scope** in `LICENSE-SOVEREIGN`. It covers only the explicitly enumerated runtime package files, including the C bridge and Python binding; it does not license the entire mixed `AI-ML-Files` repository.
- Added the separate Silero VAD MIT license text and provenance note. The embedded VAD asset is pinned by compressed and decompressed SHA-256 because the pinned TinyASR model card does not identify the exact Silero VAD model source revision.
- Updated Linux, Windows and Docker packaging to include the SOVEREIGN license, TinyASR Apache notices, model card attribution and Silero MIT notice.
- Pinned the CI Rust toolchain to 1.101.0, made checkout use the triggering commit SHA, added per-bundle build metadata and model checksums, and added portable Linux/Windows ZIP checksum sidecars.
- Added six no-model HTTP API contract tests for language metadata, input validation and temporary-upload deletion.

Fresh hardening CI and package-install validation:
- Linux + Docker: [workflow #53253768935](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53253768935) — **success**. Source commit: `b1caf67c919e7c4735801ef6a2043f07fed5e53b`. It passed API contract tests, native compile, asset checksum verification, seven-language runtime smoke, archive creation, Docker build, `/healthz`, and seven-language `/v1/languages` checks. Artifact: `18447857638`.
- Linux clean install: same workflow, job `164917934561` — **success** on a separate fresh Ubuntu runner. The job downloaded the actual ZIP artifact, verified the outer ZIP checksum, extracted it, installed the packaged requirements, ran CLI smoke inference for all seven language codes, started the localhost API, and tested health, language metadata and audio-upload transcription.
- Windows x64: [workflow #53253774435](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53253774435) — **success**. Source commit: `5666ba9aa7156336caad0f33a5f35bca67163162`. It passed API contract tests, native static library/DLL build, asset checksum verification, seven-language runtime smoke and archive creation. Artifact: `18447708027`.
- Windows clean install: same workflow, job `164917445112` — **success** on a separate fresh Windows runner. The job verified the ZIP sidecar checksum, extracted the archive, installed dependencies, ran all seven CLI routes, started the localhost API, and tested health, language metadata and audio-upload transcription.

Both latest archives were downloaded and inspected again after the clean-install tests. They contain the scoped SOVEREIGN license, TinyASR runtime and weights license texts, model-card attribution, Silero MIT notice and provenance, build metadata, and a three-asset SHA256SUMS manifest. Model hashes and outer archive hashes verified. GitHub Actions artifacts have 30-day retention.

**Boundary:** these are clean installs on fresh hosted runner VMs, not tests on independent physical consumer laptops/desktops. The Linux ZIP was also extracted and exercised in the current local Linux container, but that environment is not a substitute for a user device. No durable release tag or GitHub Release has been created.

## Physical-device diagnostic — 2 January 2027

A user-runnable diagnostic is now included in both distribution bundles:
- Windows: `VERIFY_INSTALL.bat` launches `verify_install.py`.
- Linux: `VERIFY_INSTALL.sh` launches the same Python diagnostic.

The diagnostic verifies required bundle files and all three model/VAD hashes, checks x86_64/Python/FFmpeg, runs one real local transcription, and writes a JSON report containing hardware/runtime metadata, audio duration, model hashes and latency. It does not print or save the transcript, and it does not upload audio or call a hosted inference endpoint. The Windows launcher installs the small NumPy runtime dependency from the bundle's requirements file before starting.

The same diagnostic ran successfully from the extracted ZIP in fresh hosted runners:
- Windows clean-install job `164921380657`, in [workflow #53254939178](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53254939178).
- Linux clean-install job `164922014540`, in [workflow #53255021923](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53255021923). Docker checks also passed in this Linux workflow.

The CI diagnostic input is a generated one-second tone used only to verify the installation/runtime path. It is **not** a speech accuracy or recognition-quality sample. A real 10–60 second speech recording in the intended language must still be tested on the user's physical computer to measure that device's speed and confirm audio compatibility.

## Release decision

Prepare a transparent 0.1 preview around the pinned upstream TinyASR INT4 runtime. The scratch-trained SOVEREIGN Micro student has not passed native-runtime quality gates and must not be presented as the released model.

## Language scope

Seven Scheduled Indian Languages are exposed from two pinned upstream packs:

| Language | Code | Pack |
|---|---|---|
| Assamese | as | gu-bn-pa-si-or-as |
| Bengali | bn | gu-bn-pa-si-or-as |
| Gujarati | gu | gu-bn-pa-si-or-as |
| Hindi | hi | hi-mr-ur |
| Marathi | mr | hi-mr-ur |
| Odia | or | gu-bn-pa-si-or-as |
| Punjabi | pa | gu-bn-pa-si-or-as |

The Eighth Schedule has 22 languages; this preview is 7/22, not all Indian languages. Kannada, Kashmiri, Konkani, Malayalam, Manipuri, Nepali, Sanskrit, Sindhi, Tamil, Telugu, Urdu, Bodo, Dogri, Maithili and Santhali are not included in this pinned SOVEREIGN bundle.

## Distribution interfaces

1. **Linux x86_64 ZIP:** offline CLI, native shared library, model packs, VAD, checksums, build metadata and notices.
2. **Windows x64 ZIP:** same interface with a separately built native DLL.
3. **Python function:** `transcribe_file(...)` for in-process use after extracting the platform bundle.
4. **HTTP API:** FastAPI health, language-list and multipart transcription endpoints; localhost is the default bind and uploads have a bounded size.
5. **Docker:** Linux API container; native source and model revisions are pinned, and all model asset hashes are checked during image build.

Not in 0.1: macOS, ARM64, Android/iOS, first-party WASM/browser package, PyPI wheel, WebSocket streaming, automatic language identification, diarization or speaker embeddings.

## Claims and evidence

- The deployable baseline is upstream TinyASR INT4, not a SOVEREIGN-trained model.
- Current real-audio benchmark evidence covers Assamese, Bengali, Hindi and Odia on small FLEURS validation samples. Gujarati, Marathi and Punjabi are exposed based on upstream pack mappings and native runtime smoke tests; they have not received project-specific language-level accuracy benchmarks.
- The 120-clip four-language comparison measured 17.53% macro WER / 5.98% macro CER and 0.534 seconds mean CPU latency per clip. This is limited read-speech evidence, not a universal quality guarantee.
- A separate 90-clip Assamese/Bengali/Odia native-runtime run measured 18.83% macro WER / 4.64% macro CER; do not combine its manifest or metrics with the 120-clip comparison.
- A separate 80-clip natural-speech pilot (Bengali/Odia) measured 45.467% macro WER / 34.088% macro CER for the SOVEREIGN INT4 baseline. This is exploratory and provider-split-specific, but it is a warning that read-speech FLEURS results must not be presented as call-centre or conversational readiness.
- The free 90-clip CPU competitor benchmark [#53249924669](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53249924669) compared SOVEREIGN with Hima-ASR Q4 and IndicConformer-120M on the same Assamese/Bengali/Odia manifest. No challenger showed a statistically reliable macro WER/CER improvement; SOVEREIGN was fastest in that CI runner. See [full report](SOVEREIGN_FREE_CPU_ASR_BENCHMARK_2027-01-02.md). Gemini and paid Saaras were skipped; no provider spend occurred.
- Accents, noise, telephony, code-switching, streaming, diarization and population representativeness remain unproven.
- Experimental adapted checkpoints are excluded. Include upstream license texts and model-card attribution in every distribution.

## Code licensing status and scope

The SOVEREIGN runtime bundle now has an Apache-2.0 license file named `LICENSE-SOVEREIGN`. It is intentionally scoped to the original runtime files listed inside that notice. It is **not** a generic root `LICENSE` for the entire mixed `AI-ML-Files` repository, which also contains coursework, notebooks, other experiments and third-party material.

The preview bundle retains distinct upstream notices:
- TinyASR runtime source and TinyASR model weights: Apache-2.0.
- YODAS v3 training-data attribution: CC BY 3.0, as stated by the TinyASR model card.
- Embedded Silero VAD: MIT; the separate Silero MIT text is staged in the bundle.
- IndicConformer/Hima comparison assets are not part of the 0.1 runtime bundle. Their own provenance/license limitations remain applicable to research-only experiments.

This resolves the **declared code-license scope for the enumerated SOVEREIGN runtime bundle**, not every file in the repository and not any third-party component. The package-specific license and notices must be present in the final archives and Docker image; the new build workflows check that packaging path.

## Release gates

- [x] Hardened Linux x86_64 build and Docker HTTP smoke pass (run #53253768935).
- [x] Hardened Windows x64 build and native smoke pass (run #53253774435).
- [x] Actual Linux ZIP passes fresh-runner install, all-seven-language CLI and HTTP upload tests (job `164917934561`).
- [x] Actual Windows ZIP passes fresh-runner install, all-seven-language CLI and HTTP upload tests (job `164917445112`).
- [ ] Independent physical consumer Linux/Windows machine testing (hosted CI VMs do not satisfy this).
- [x] Original SOVEREIGN runtime files have an explicit scoped Apache-2.0 license notice.
- [x] TinyASR runtime/model and Silero VAD license texts/attributions are identified and added to the packaging workflow.
- [x] Runtime API contract tests are added for the HTTP surface, validation and temporary-upload cleanup.
- [x] Model asset checksums and build metadata are generated inside platform bundles.
- [x] Test the actual extracted Linux and Windows ZIP packages on fresh GitHub-hosted runner VMs (CLI all seven languages + localhost API upload).
- [ ] Test installation on independent physical consumer Linux and Windows machines.
- [ ] Publish SHA-256 checksums, container digest, provenance, SBOM/dependency inventory, security reporting path and versioned changelog.
- [ ] Create a durable GitHub Release only after review/authorized landing and exact-tag CI. Existing GitHub Actions artifacts are temporary 30-day build outputs, not durable public release assets.

## Sequence

**0.1 preview:** CLI, Python function, localhost HTTP API, Docker, seven explicit language codes and honest limitations.

**0.2:** language-specific benchmarks for Gujarati/Marathi/Punjabi; add macOS/ARM64 only after native CI; build and test a formal SDK wheel.

**0.3+:** investigate remaining Scheduled Languages with authorized data and compatible model families. Evaluate automatic language ID as a separate measured component. Keep protected production routing unchanged until native decoder, quality, latency and license gates pass.
