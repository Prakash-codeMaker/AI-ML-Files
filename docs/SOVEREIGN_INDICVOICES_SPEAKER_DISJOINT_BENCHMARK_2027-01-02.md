# SOVEREIGN — four-language speaker-disjoint IndicVoices benchmark

**Protocol date:** 2 January 2027  
**Branch:** sovereign-tinyasr-student-distill-2026-12-30  
**Implementation status:** committed and covered by passing synthetic contract tests  
**Inference status:** not run yet; gated dataset/model access and the GitHub Actions HF_TOKEN secret are required. No benchmark result is claimed in this protocol.

**Contract-test evidence:** [GitHub Actions run 53284701032](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53284701032) completed successfully. Python compilation, speaker-HMAC/paired-bootstrap tests, Saaras auto-language request tests, and Indic DiarBench selection/bootstrap tests passed. This does not execute model inference or establish ASR accuracy.

**Latest regression checks:** [GitHub Actions run 53297295530](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53297295530) also passed after fixing four-language manifest hashing and corpus-global speaker exclusion across all four TRAIN configurations. The tests verify code contracts only; no audio/model inference ran.

## Objective

Compare the current SOVEREIGN upstream TinyASR INT4 runtime against two strong Indian-language ASR systems on identical natural-speech audio:

1. SraVaani 1.5, official model inference on CPU.
2. IndicConformer-600M, official publisher AutoModel inference with CTC decoding on CPU.

This is a matched, speaker-disjoint four-language evaluation. It is not model training, a reproduction of the AACL paper's publisher TEST split, a field study, or permission to promote a checkpoint.

## Dataset and split integrity

- Dataset: ai4bharat/IndicVoices
- Immutable dataset revision: c96f9088f138cf89d419da7e8e643e1f05c00a87
- Dataset license: CC-BY-4.0; retain attribution.
- Evaluation source: publisher VALID split only.
- Leakage guard: complete TRAIN speaker-metadata scan across all four configurations.
- Publisher TEST is never accessed.

The preparation script creates a corpus-global HMAC for each TRAIN speaker ID, then selects only VALID speakers whose HMAC is absent from TRAIN. The HMAC is not language-scoped, so a source speaker ID reused across language configurations is conservatively treated as the same person. Raw speaker IDs remain in process memory only. The HMAC key is generated ephemerally per run and is not a repository secret.

The workflow materializes only selected VALID audio. Audio is converted to mono 16 kHz PCM16 WAV and SHA-256 hashed. References, audio, speaker IDs, HMACs and private manifests stay on the ephemeral runner; they are not uploaded as artifacts.

## Sample contract

Default sample is 64 eligible speakers per language × 2 clips per speaker:

| Language | Speakers | Clips per speaker | Clips |
|---|---:|---:|---:|
| Assamese | 64 | 2 | 128 |
| Bengali | 64 | 2 | 128 |
| Hindi | 64 | 2 | 128 |
| Odia | 64 | 2 | 128 |
| **Total** | **256** | **2** | **512** |

The workflow accepts 20–100 speakers per language and fixes the sample at exactly two clips per selected speaker. At the default it evaluates 512 clips across 256 speakers. It fails closed if any language cannot supply enough valid, non-overlapping speakers or if any selected clip is empty, invalid, outside the duration contract (1–30 seconds), duplicated by hash, or inconsistent with the pinned dataset revision.

This 512-clip VALID sample is different from the AACL-IJCNLP paper's public four-language TEST sample (4,041 utterances). The paper's metrics are reference evidence only; their audio is not substituted for the raw IndicVoices recordings in this experiment.

## Model systems

### 1. SOVEREIGN upstream TinyASR INT4 — reference system

- Pinned TinyASR runtime commit: c2e03f26442ab2e4b9e14c3919a85eede2f86d84.
- Pinned TinyASR model snapshot: 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239.
- Native C API, beam 4, two CPU threads.
- Known language code supplied, consistent with the explicit language-routed current runtime.
- The experiment loads two separate quantized packs and never assumes Hindi is in the Assamese/Bengali/Odia pack.

| Pack | Used languages | File SHA-256 |
|---|---|---|
| gu-bn-pa-si-or-as.tzf.gz | Assamese, Bengali, Odia | 5199fb8981ed019731d7baa1b078043607814b9c10ee76f0ef741a4583d9c83d |
| hi-mr-ur.tzf.gz | Hindi | e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed |
| silero_vad.onnx.gz | Shared VAD | 4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13 |

Each downloaded archive is SHA-256 checked and gzip-tested before being used. The benchmark adapter groups languages by pack, loads the relevant pack, verifies its exposed language list, and measures inference latency separately from pack load time.

The currently deployable model remains the upstream TinyASR integration; this comparison does not create a new SOVEREIGN-trained model.

### 2. SraVaani 1.5 — broad multilingual local CPU teacher

- Model: ARTPARK-IISc/SraVaani-1.5.
- Local CPU inference; two Torch threads.
- Official model.transcribe interface with the known language label.
- Model revision is resolved to an immutable Hugging Face Hub commit SHA at runtime and recorded in the aggregate result.
- Requires accepted access to the gated model repository through HF_TOKEN.
- No hosted transcription API is used.

SraVaani is included as a strong broad-coverage local candidate. Published model-card and Project Vaani results are context, not a replacement for this same-audio comparison.

### 3. IndicConformer-600M — official four-language CTC reference

- Model: ai4bharat/indic-conformer-600m-multilingual.
- Official Transformers AutoModel path with trust_remote_code enabled.
- Inference call: model(waveform, language_code, "ctc"), with mono 16 kHz audio and explicit ISO language code.
- CPU inference; two Torch threads.
- Model revision is resolved to an immutable Hugging Face Hub commit SHA at runtime and recorded in the aggregate result.
- Requires accepted access to the gated model repository through HF_TOKEN.

The official model card describes a multilingual 600M Conformer with hybrid CTC/RNNT components and 22 scheduled Indian languages. This benchmark uses its supported CTC path for a consistent, explicit-language transcription comparison. The CPU run is compute-intensive; the workflow timeout is six hours and inference results will include model load time and clip latency. This benchmark does not assert that 600M is edge-deployable.

### Published IndicConformer reference — not a matched result

The AACL-IJCNLP 2026 reproduction repository reports IndicConformer-600M on a separate speaker-disjoint, four-language IndicVoices TEST set with 4,041 utterances. Its overall/micro WER is 20.02% (reported 95% interval 19.33–20.80%). Its language-specific corpus WERs are 13.92% Assamese, 11.64% Bengali, 19.70% Hindi and 21.59% Odia; the unweighted four-language macro average is 16.71%.

Those are useful published reference numbers but are not a head-to-head score against SOVEREIGN. The AACL test split, aggregation, preprocessing and possible checkpoint pretraining overlap are not the same as this 512-clip IndicVoices VALID evaluation. Never combine the published 20.02% micro WER and 16.71% macro WER as if they were one metric.

## Scoring and statistical analysis

- All systems process exactly the same selected audio hashes.
- Common Unicode normalization and WER/CER code from experiments/benchmark_indic_competitors.py.
- Report per-language and macro/micro WER/CER.
- Report model load time, mean per-clip latency and real-time factor.
- Use 5,000 paired bootstrap replicates; resample complete speaker-HMAC clusters within each language, not individual clips.
- Confidence interval deltas are baseline minus candidate; positive values favour the named candidate.
- For SOVEREIGN, SraVaani and IndicConformer, all systems receive the known language label. Language identification is not evaluated by this protocol.
- No audio or transcript/hypothesis data is emitted as a build artifact.

A model may be interesting on the macro average but still fail badly in one language. Per-language results and uncertainty are primary; a single pooled point estimate is not a promotion rule.

## Paid-provider isolation

Saaras v4 is a separate, optional paid comparison and remains disabled by default. Its enablement requires both run_sarvam=true and allow_paid_apis=true, plus a SARVAM_API_KEY repository secret. The workflow estimates the cost from the selected audio duration and enforces a hard ₹50 ex-GST ceiling. This implementation does not enable Saaras. No paid API requests are made by the default run.

Hima-ASR is not added to this four-language teacher bake-off because its current public ONNX package includes Gemma-derived decoder terms that require a separate derivative/redistribution review. Bodhan Indic-Transcribe Core/Flex are also not included in this CPU run because their separate model-license obligations and runtime constraints must be reviewed first.

## Privacy, provenance and operational controls

- Only aggregate preparation summaries, hashes, model metadata and aggregate metric JSON are uploaded.
- No audio, transcripts, hypotheses, local paths, raw speaker IDs, HMACs or private manifests are uploaded.
- The publisher TEST split is not accessed.
- No model training, checkpoint promotion or production routing change is performed.
- The benchmark workflow is pinned to the existing research branch; no main-branch change or merge is part of this work.
- The default workflow disables paid Saaras.
- The job runs on a hosted CPU runner with a 360-minute timeout. The 600M model's memory and latency profile will be reported rather than hidden.

## Reproduction and access

Files:
- Preparation: experiments/prepare_indicvoices_speaker_disjoint_eval.py
- Evaluation: experiments/run_indicvoices_speaker_disjoint_benchmark.py
- Model adapters/scoring: experiments/benchmark_indic_competitors.py
- Contract tests: experiments/test_indicvoices_speaker_disjoint_benchmark.py
- CI contract workflow: .github/workflows/sovereign-indicvoices-speaker-disjoint-ci.yml
- Benchmark workflow: .github/workflows/sovereign-indicvoices-speaker-disjoint-benchmark.yml

Before the real benchmark can run, the account holder must:

1. Accept access conditions for [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices), [SraVaani 1.5](https://huggingface.co/ARTPARK-IISc/SraVaani-1.5), and [IndicConformer-600M](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual) in the Hugging Face account.
2. Create a read token and add it as a GitHub Actions repository secret named HF_TOKEN. Do not paste the token into chat.
3. Open the [speaker-disjoint benchmark workflow](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/workflows/sovereign-indicvoices-speaker-disjoint-benchmark.yml), select the research branch and run with:
   - run_benchmark = true
   - run_sravaani = true
   - run_indicconformer_600m = true
   - run_sarvam = false
   - allow_paid_apis = false
   - speakers_per_language = 64
   - clips_per_speaker = 2

The workflow preflights gated repository access before touching dataset audio. It fails closed if the HF_TOKEN is missing or if any requested gated model cannot be read. The prior attempt (run 53274178268) failed before dataset access because the GitHub Actions HF_TOKEN secret was empty; no IndicVoices audio was accessed and no paid-provider request was sent.

## Promotion rule

This is speaker-disjoint development-split evidence from one corpus, not a hidden-test result or independent field study. No model or student checkpoint is promotion-eligible from this run alone. A future promotion requires reproducible improvement across languages with speaker-cluster confidence intervals, a fresh independent test corpus, robust regional/noisy/telephony evaluation, acceptable latency and memory on actual target devices, and verified license/provenance.


**Execution dispatch:** the four-language workflow is being triggered from this isolated branch with both local teachers enabled and all paid API switches disabled. The result will be classified as either a gated-access preflight stop or a real benchmark run; no accuracy result is assumed in advance.
