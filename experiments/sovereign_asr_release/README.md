# SOVEREIGN ASR preview

SOVEREIGN ASR is an early, reproducible, offline-first toolkit for Indian-language speech recognition. The first usable interface is a local Python package and CLI around the existing AI4Bharat IndicConformer 600M checkpoint.

**This is not a newly trained model and is not yet a production hosted API.** Model accuracy is being measured separately; do not interpret the current pilot as proof of Gemini-level performance or broad real-world coverage.

## Try the local CLI

Clone this experimental release branch:

```bash
git clone --branch sovereign-asr-public-release-2027-01-02 https://github.com/Prakash-codeMaker/AI-ML-Files.git
cd AI-ML-Files/experiments/sovereign_asr_release/python
python -m venv .venv
```

Activate the environment:

- macOS/Linux: `source .venv/bin/activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`

Install:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[asr]"
```

Transcribe a short Hindi WAV file:

```bash
sovereign-asr path/to/audio.wav --language hi
```

Save JSON output:

```bash
sovereign-asr path/to/audio.wav --language hi --format json --output transcript.json
```

The first run downloads the model and code to the local Hugging Face cache. Subsequent inference runs locally. To prevent network access after caching, add `--offline`. The 600M-parameter model needs meaningful memory; CPU inference may be slow.

Supported language codes: Assamese `as`, Bengali `bn`, Bodo `brx`, Dogri `doi`, Gujarati `gu`, Hindi `hi`, Kannada `kn`, Konkani `kok`, Kashmiri `ks`, Maithili `mai`, Malayalam `ml`, Manipuri `mni`, Marathi `mr`, Nepali `ne`, Odia `or`, Punjabi `pa`, Sanskrit `sa`, Santali `sat`, Sindhi `sd`, Tamil `ta`, Telugu `te`, Urdu `ur`.

Read the [CLI installation guide](python/README.md), [model/code security notice](python/README.md#model-code-security), and [third-party notices](python/NOTICE.md) before use. In particular, the model loader uses Transformers `trust_remote_code=True`; it executes the pinned model repository's Python code locally. Review and trust the code before running it.

## Browser and local API

Install the API and model extras:

```bash
python -m pip install -e ".[api,asr]"
sovereign-asr-serve --host 127.0.0.1 --port 8000 --device cpu
```

Open `http://127.0.0.1:8000` in your browser, choose one of the model's language codes and upload a short WAV/FLAC/OGG recording. The API deletes its temporary audio file after the request. Its upload limit is 25 MiB.

Or run the Docker image from the Python directory:

```bash
docker compose up --build
```

The Compose port mapping binds to `127.0.0.1` only. The first inference downloads the model to a persistent Docker volume; subsequent requests run locally. Do not expose this server to a network without authentication, TLS, rate limits and an explicit privacy review.

## Project components

- [Local Python package, CLI, browser and API](python/README.md)
- [CPU-first Dockerfile](python/Dockerfile)
- [Local Docker Compose service](python/docker-compose.yml)
- [Model-backed one-sample CPU smoke workflow](../../.github/workflows/sovereign-asr-model-smoke.yml)
- [Gemini Transcribe 1 paired evaluation runner](gemini_transcribe_eval.py)
- [Gemini runner instructions](GEMINI_RUNNER.md)
- [Benchmark methodology and release plan](RELEASE_PLAN.md)
- [Live three-model benchmark run](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53246132368)

## What "free" means here

The package is free to inspect, install and run locally subject to the model/data licences and the user's own hardware/electricity costs. It does not bill per minute and does not send audio to a hosted transcription endpoint. A future hosted demo would have to be quota-limited and funded; unlimited free hosted inference is not promised.

The Gemini comparison runner is separate and opt-in. Google's Gemini API Free Tier data-use terms are not equivalent to offline/private inference. Use only public benchmark audio that may be uploaded under its licence and Google's current terms.

## Current validation state

- Package and API tests: 16 passing in GitHub Actions, including the browser root, API routes, upload-size guard and temporary-audio cleanup.
- CLI language listing: 22 codes verified.
- Python source compilation, 22-language CLI smoke test and wheel build: passing.
- Docker image build + container health/browser/API smoke test: added to CI; initial run caught and fixed a build-context path error, corrected run is queued.
- Real model-backed CLI inference: passed on an actual Hindi FLEURS recording using a free CPU runner (112 transcript characters; 6.03 seconds model inference in that CI measurement). A rerun against the currently pinned dependency set is in progress.
- Full three-model benchmark: separate 200-utterance job still in progress at last verification.

## Saaras v4 challenge: stronger open model and Bhojpuri track

The separate [Saaras challenge branch](https://github.com/Prakash-codeMaker/AI-ML-Files/tree/sovereign-asr-saaras-challenge-2027-01-02) keeps the original release branch unchanged and adds:

- [Indic-Transcribe Core paired evaluator](indic_transcribe_core_eval.py) for the same frozen FLEURS cohort (Assamese, Bengali, Gujarati, Hindi). It verifies every source audio hash, appends predictions without altering the original predictions, and requires explicit acknowledgements before loading the gated checkpoint and its custom code.
- [Core evaluation instructions](INDIC_TRANSCRIBE_CORE_EVAL.md), including the model's own reported comparison caveat: Saaras V3 figures are not Saaras V4 measurements.
- [Rural Women Bhojpuri streaming exporter](prepare_rural_bhojpuri.py) and [itdb recipe](recipes/rural_women_bhojpuri_core.yaml). The exporter preserves speaker IDs and original transcript provenance, saves WAVs locally and produces a QA manifest for AI4Bharat's official fine-tuning toolkit.
- [Bhojpuri data preparation guide](BHOJPURI_DATA_PREPARATION.md) and [speaker-aware adaptation plan](BHOJPURI_DOMAIN_PLAN.md).
- [Saaras v4 opt-in comparison runner](saaras_v4_eval.py), with a zero-call budget preflight and an explicit paid-usage acknowledgement.

**Validation status:** CPU-only syntax and unit checks for both local runners pass in GitHub Actions. The existing frozen FLEURS cohort has 200/200 source audio SHA-256 checks passing locally. No Core checkpoint inference or fine-tuning has run yet: the model is gated and this working environment has no CUDA GPU. No Sarvam or GPU API calls were made.

### Corrected Bhojpuri data pilot (2027-01-02)

The first pilot used recording-level `verbatim` text against chunk-level audio and is **invalid for ASR training**. Do not use its old archive. The corrected exporter now uses the dataset's chunk-aligned `text` field and checks the decoded WAV duration against `audio_chunk_duration`.

The corrected free public-runner export contains 500 chunk/audio pairs, 214 speakers, five districts and 1.1989 audio hours. All 500 WAVs, IDs and duration metadata checks passed; one row was rejected. A reproducible **provisional** speaker-disjoint split contains train 400 / dev 51 / test 49 (zero speaker overlap; every sample appears exactly once). The corrected artifact and split manifests are available in the conversation's deliverables. See the [corrected pilot results](BHOJPURI_PILOT_RESULTS_2027-01-02.md), [data preparation guide](BHOJPURI_DATA_PREPARATION.md), [corrected export workflow](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53256895622), and [CPU unit-test run](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53257063676).

This is alignment and metadata preflight plus an independent provisional split, **not** an official AI4Bharat `itdb` PASS attestation. The upstream runner verifies the gated Core tokenizer before any stage; no Core inference or fine-tuning has run and no new weights were trained.

### Scaled independent Bhojpuri evaluation and decoding experiment (2027-01-02)

A new 5,000-clip cohort was exported after excluding all 214 speakers from the earlier pilot. The resulting provisional split contains 4,002 train / 491 dev / 507 test clips across 325 previously unseen speakers, with zero speaker overlap against the original pilot. The OpenVoiceOS int8 ONNX Whisper-small baseline completed inference on the 507-clip test partition (503 scorable references): **56.34% micro WER** (95% whole-speaker bootstrap CI 52.67–59.98%) and **32.41% micro CER** (29.58–35.34%). This is a larger independent measurement, not proof of an improvement over the earlier pilot or over Saaras v4. See [5k independent results](BHOJPURI_5K_INDEPENDENT_RESULTS_2027-01-02.md) and [successful workflow/artifact](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53279222473).

A separate Transformers/PyTorch sweep on the different `Aditya109/whisper-small-bhojpuri-merged` checkpoint selected four-beam decoding on dev data only, then evaluated the held-out speakers once (59.87% micro WER; 95% whole-speaker CI 54.40–65.72%). Because this is a different checkpoint from the OpenVoiceOS ONNX model, it is not a controlled beam-only comparison. See [decoder sweep report](BHOJPURI_DECODER_SWEEP_RESULTS_2027-01-02.md) and [workflow/artifact](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53279226265).

**Current limit:** no SOVEREIGN Bhojpuri weights have been fine-tuned. The verified new train partition contains about 10.01 hours; human review of markup, mixed-script text and dialect orthography plus CUDA training and another sealed test evaluation are still required. The official gated Indic-Transcribe Core `itdb` process remains NOT RUN.

### Bhojpuri transcript QA and GPU-only adaptation handoff

- [Conservative train/dev transcript auditor](audit_bhojpuri_transcripts.py) preserves raw references, withholds markup/mixed-script/numeric/ambiguous targets, and accepts only explicit human APPROVE/REJECT decisions.
- [Transcript review and LoRA handoff](BHOJPURI_LORA_TRAINING_HANDOFF.md) documents the 5k cohort, decision CSV format, licensing and training gates.
- [GPU-only LoRA trainer](finetune_bhojpuri_lora.py) uses the pinned Aditya109 Whisper-small Bhojpuri checkpoint and accepts only train/dev manifests. It refuses CPU-only execution and requires at least 16 GiB GPU VRAM.
- [Self-hosted training workflow](../../.github/workflows/bhojpuri-lora-finetune-self-hosted.yml) is manual-only, has an explicit confirmation input, and targets a self-hosted NVIDIA GPU runner. No paid GPU job is launched by the repository.
- [Separate paired test evaluator](evaluate_bhojpuri_lora_adapter.py) and [post-training evaluation workflow](../../.github/workflows/bhojpuri-lora-posttrain-test-eval.yml) compare the exact frozen base checkpoint and the adapter on the sealed test speakers only after training.

**Status:** transcript-audit implementation and unit tests are in place. The data audit is still running; no adapter has been trained. The current environment has no active Hugging Face compute job, and the GPU workflows are not started. The test set has not been opened by transcript QA or fine-tuning.

- [Bhojpuri transcript reviewer guide](BHOJPURI_TRANSCRIPT_REVIEWER_GUIDE.md) explains how to adjudicate angle-bracket tags, bracketed Latin glosses, spoken code-switches, numbers and short targets without changing transcripts automatically.
- [Bracket-gloss scoring sensitivity analysis](analyze_bhojpuri_bracket_glosses.py) keeps strict WER/CER as primary and computes an explicitly diagnostic alternative that removes bracketed spans from both references and hypotheses; it does not rewrite transcripts.
- [Held-out bracket-gloss sensitivity report](BHOJPURI_BRACKET_GLOSS_SENSITIVITY_2027-01-02.md) records strict versus bracket-gloss-free diagnostic WER/CER and explains why the strict score remains primary.
- [Refined transcript-QA results](BHOJPURI_TRANSCRIPT_QA_RESULTS_2027-01-02.md) documents the exact train/dev low-risk and review counts, corrected classification and remaining gates.
- [P1 review analysis](BHOJPURI_P1_REVIEW_ANALYSIS_2027-01-02.md) summarizes 1,025 P1 rows, term frequencies and exploratory review buckets.
- [P1 audio batch exporter](prepare_bhojpuri_p1_audio_review.py) selects a 30-clip district/speaker-diverse audio sample for human adjudication; no transcripts are approved automatically.


### SraVaani 1.5 — leading open-weight comparator (Dec 2026)

Project Vaani's current flagship, SraVaani 1.5, supports 67 Indian languages and dialects including all 22 scheduled languages. Its official December 2026 same-protocol comparison reports 20.1% average WER across 18 widely spoken languages, against 20.9% for Saaras V4 and 22.4% for Bodhan AI Core; differences under one point are considered within noise. The model's own Bhojpuri score is 32.20% on its Vaani test set, not the same dataset as the SOVEREIGN result.

A [manual-only, CPU local benchmark](../../.github/workflows/sra-vaani-15-bhojpuri-benchmark.yml) and [evaluation guide](SRAVAANI_15_BHOJPURI_EVAL.md) now compare it against the existing Whisper-small result on exactly the same 507 held-out Bhojpuri clips, with paired speaker-cluster confidence intervals. The workflow requires that the operator first accepts the gated Hugging Face model condition, reviews the model's custom inference code, and stores an HF token as a protected GitHub Actions secret. It never starts automatically, uploads audio to a hosted ASR API, or rents a GPU.

See the [updated pan-Indian model landscape and public-readiness assessment](PAN_INDIAN_ASR_MODEL_LANDSCAPE_AND_PUBLIC_READINESS_2027-01-02.md). The same-audio SraVaani evaluation has not yet run; no performance result is claimed until its artifact exists.


### Four-language SraVaani 1.5 comparison

A second same-audio benchmark track now targets the frozen 200-utterance FLEURS cohort: 50 each in Assamese, Bengali, Gujarati and Hindi. This cohort already contains IndicConformer-600M, Whisper-small and Whisper-base predictions. The new workflow reconstructs the same FLEURS prompt/audio selection, verifies every transcript and audio SHA-256 hash, runs SraVaani 1.5 locally on CPU, and computes paired per-language metrics and stratified utterance-bootstrap intervals.

- [Four-language benchmark workflow](../../.github/workflows/sra-vaani-15-fleurs-benchmark.yml)
- [Four-language benchmark guide](SRAVAANI_15_FLEURS_EVAL.md)
- [FLEURS frozen baseline run and artifact](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53246132368)

Existing baseline results on this 200-row cohort (50 per language): IndicConformer-600M equal-language average of per-language micro-WER is 15.13%; Whisper-small is 116.50%; Whisper-base is 151.93%. These are the existing SOVEREIGN measurements, not SraVaani 1.5 results. FLEURS has no reliable speaker IDs, so the new paired intervals use utterance bootstrap. Do not combine these scores with the separate Bhojpuri Rural Women test result.

The FLEURS workflow is gated by the same SraVaani 1.5 Hugging Face access condition and protected `HF_TOKEN` secret described in [the Bhojpuri evaluation guide](SRAVAANI_15_BHOJPURI_EVAL.md). Neither workflow has downloaded the gated SraVaani weights or produced a SraVaani score yet.
