# SOVEREIGN open-source release readiness — 1 January 2027

## Release decision

## Verification update — 2 January 2027

The Linux and Windows x86_64 distribution workflows both passed on the corrected packaging commit:
- Linux workflow [#53247806407](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53247806407) passed native compilation, model checksum checks, all-seven-language inference smoke tests, archive creation, artifact upload, Docker image build, HTTP server startup, `/healthz`, and seven-language `/v1/languages` response check.
- Windows workflow [#53247806391](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53247806391) passed native compilation, DLL linking, model/licence staging, all-seven-language inference smoke tests and archive creation.
- Current workflow artifacts: Linux `18445408095`; Windows `18444683605`. These are temporary Actions artifacts (30-day retention), not a durable GitHub Release.

This closes the technical Linux Docker and Windows/Linux bundle smoke-test gates for the tested CI environment. It does **not** close the separate code-licensing gate: the SOVEREIGN wrapper still requires an explicit root `LICENSE` before public redistribution as open source. Clean-machine testing across independent hardware remains recommended.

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

1. **Linux x86_64 ZIP:** offline CLI, native shared library, model packs, VAD, checksums and notices.
2. **Windows x64 ZIP:** same interface with a separately built native DLL.
3. **Python function:** `transcribe_file(...)` for in-process use after extracting the platform bundle.
4. **HTTP API:** FastAPI health, language-list and multipart transcription endpoints; localhost is the default bind and uploads have a bounded size.
5. **Docker:** Linux API container; native source and model revisions are pinned, and model hashes are checked during image build.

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

## Code licensing gate

This repository branch currently has no root `LICENSE` file. The upstream TinyASR runtime and weights declare Apache-2.0, but that does **not** automatically license the SOVEREIGN wrapper, API server, scripts or documentation. Before calling the wrapper open source or inviting redistribution, the maintainer must choose and add a license for the original SOVEREIGN code. Apache-2.0 is a reasonable permissive option to review because it is compatible in spirit with the upstream distribution, but this document does not apply that license on the maintainer's behalf.

## Release gates

- Linux and Windows workflows pass on the exact release commit, including native loader/inference smoke checks for every exposed language.
- Re-run the four-language quality benchmark and publish aggregate-only metrics with language-level breakdown.
- Add a separate Gujarati/Marathi/Punjabi benchmark using authorized, speaker-disjoint data before describing their accuracy as validated.
- Build and smoke-test Docker in CI (**passed 2 Jan 2027**); still test clean installation on fresh independent Linux and Windows machines.
- Publish SHA-256 checksums, container digest, provenance, security policy and a support path.
- Create a durable GitHub Release only after review/authorized landing and exact-tag CI. Existing GitHub Actions artifacts are temporary 30-day build outputs, not durable public release assets.

## Sequence

**0.1 preview:** CLI, Python function, localhost HTTP API, Docker, seven explicit language codes and honest limitations.

**0.2:** language-specific benchmarks for Gujarati/Marathi/Punjabi; add macOS/ARM64 only after native CI; build and test a formal SDK wheel.

**0.3+:** investigate remaining Scheduled Languages with authorized data and compatible model families. Evaluate automatic language ID as a separate measured component. Keep protected production routing unchanged until native decoder, quality, latency and license gates pass.
