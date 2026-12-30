# SOVEREIGN — TinyASR Indic challenger and adaptation plan

Date: 30 December 2026 (Asia/Kolkata)

## Decision

Add Telegram TinyASR as a **small, offline CPU challenger**, not as a replacement for the IndicConformer 600M foundation path. Run it on identical FLEURS validation audio against SOVEREIGN's Pravega beam baseline first. Only consider adaptation if the matched metrics and latency justify it.

## What the upstream sources actually establish

- **Model-weight licensing is unresolved.** Current Hugging Face Hub metadata says Apache-2.0, but the README at the exact pinned model revision `fd84d0d9d53869464859e521b7e783ddae89f056` still declares GPL-3.0-or-later and asks app distributors to publish source. The upstream Rust runtime repository separately changed its library licence to Apache-2.0 in commit `ded454fb883c967cbb970a866170ada4b7f85fc9`; that library change does not independently settle the model-weight licence. SOVEREIGN therefore uses the weights only for isolated research and will not package or distribute them in a closed-source product pending publisher clarification. The runtime source is pinned at `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
- The model card describes 30–38 MiB compressed runtime packs and about 100 MiB RAM use. It lists 74 language tags while its description refers to 75 languages/script variants. There are 38 ASR packs; this is not one universal 34 MiB file for all languages.
- SOVEREIGN FLEURS14 has a 12-language overlap: Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu and Urdu. Sanskrit and Sindhi do not have TinyASR packs in this inventory.
- The model-card FLEURS numbers for the four initial SOVEREIGN comparison languages are publisher-reported WER/CER: Assamese 19.5/5.4, Bengali 14.4/4.6, Hindi 10.4/3.9 and Odia 19.7/4.7. The displayed comparison columns are ML Kit, Apple Speech and Apple Dictation; they do **not** establish the tweet's Whisper Large v3 claim. SOVEREIGN must reproduce its own same-audio comparison before drawing conclusions.
- The upstream fine-tuning guide supports original float32 and dequantized float32 initialization, exact tokenizer reuse, checkpoint averaging, quantization-aware training (QAT) and runtime export. Fine-tuning is documented for Linux with NVIDIA CUDA, matching PyTorch/torchaudio/k2 and upstream icefall. It recommends inspecting a `--dry-run` before training and using general-domain replay when adapting to a narrow domain.

## Four-language CPU benchmark integration

Branch: `sovereign-tinyasr-eval-2026-12-30`

The integration adds:
- `experiments/tinyasr_runtime.py`: immutable model/library revisions, language-to-pack routing, download cache, compressed archive SHA-256 verification against the upstream manifest, atomic decompression and separate recording of the decompressed runtime hash.
- `experiments/tinyasr_runner/`: a small Rust worker which loads each pack once, then handles multiple utterances and language codes over a local binary pipe.
- `experiments/run_fleurs_validation_four_language.py`: optional `tinyasr_int4` backend in the existing matched benchmark.
- `experiments/test_tinyasr_runtime.py` and added integration tests for language mapping, pack reuse, checksum verification and paired scoring.
- `.github/workflows/sovereign-tinyasr-fleurs-cpu.yml`: GitHub-hosted CPU workflow; no GPU or hosted inference API is requested.

For the four current benchmark languages, the worker loads three runtime packs:
| FLEURS language | TinyASR language code | Pack |
|---|---|---|
| Assamese | `as` | `gu-bn-pa-si-or-as.tzf.gz` |
| Bengali | `bn` | `bn.tzf.gz` |
| Hindi | `hi` | `hi-mr-ur.tzf.gz` |
| Odia | `or` | `gu-bn-pa-si-or-as.tzf.gz` |

The benchmark runs TinyASR's full-context second pass at beam width 4, with CPU threads set explicitly. It scores the **same selected audio hashes and references** as Pravega beam, and reports per-language WER/CER, RTF/latency and paired sentence-group bootstrap intervals. It uses the FLEURS `validation` split only. FLEURS rows in this converted dataset do not supply reliable speaker IDs, so its uncertainty unit is the sentence group and the run is **not described as speaker-disjoint**. It never loads publisher TEST.

## First matched CPU result — 30 December 2026

The corrected GitHub Actions run completed successfully:
- Run: [52680943257](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52680943257)
- 120 matched clips total: 30 clips per language, deterministic seed `20261229`.
- Dataset: `google/fleurs` at `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, `validation` split only.
- Hardware path: GitHub-hosted CPU, 4 threads; TinyASR full-context second pass, beam 4.
- Both systems were scored on the same selected clip IDs, audio hashes and references.
- Paired sentence-group bootstrap: 2,000 replicates, seed `20262220`. Publisher TEST was not accessed.

| Language | Pravega WER | TinyASR WER | WER change | Pravega CER | TinyASR CER | CER change |
|---|---:|---:|---:|---:|---:|---:|
| Assamese | 21.79% | 16.85% | −4.95 pp | 7.62% | 4.14% | −3.49 pp |
| Bengali | 21.50% | 16.04% | −5.45 pp | 5.38% | 3.95% | −1.43 pp |
| Hindi | 15.93% | 14.67% | −1.26 pp | 7.40% | 9.92% | +2.52 pp (worse) |
| Odia | 23.79% | 21.00% | −2.79 pp | 6.83% | 5.20% | −1.62 pp |
| **Macro average** | **20.75%** | **17.14%** | **−3.61 pp** | **6.81%** | **5.80%** | **−1.00 pp** |

The paired sentence-group bootstrap 95% CI for aggregate macro WER improvement was **1.29 to 5.53 percentage points**. Per-language intervals were Assamese 0.33–9.64 pp, Bengali 3.30–7.60 pp, Hindi −5.23–5.96 pp and Odia −1.13–6.55 pp. Thus the aggregate signal is encouraging, but the Hindi and Odia per-language intervals do not establish an individual win.

Mean latency was **0.340 s/clip** for TinyASR and **2.460 s/clip** for Pravega beam (about **7.2× faster** in this run). Mean real-time factor was 0.0281 versus 0.2070. These are CPU measurement results for this specific implementation and sample, not device-wide guarantees.

**Interpretation:** TinyASR is now a strong lightweight Indic challenger and deserves a larger, fixed-sample replication. It is not yet selected as the universal foundation. Hindi CER regression, small sample size, absence of speaker IDs, read-speech-only coverage and unresolved model-weight licensing remain material constraints. Do not fine-tune or promote based only on this run. First repeat at the maximum 100 clips per language, preserve the same baseline and scoring protocol, then evaluate conversational/noisy audio and all languages sharing each model pack.

The downloadable aggregate-only result artifact is attached to the workflow run. The detailed local copy used for this report is `sovereign_tinyasr_fleurs_metrics_2026-12-30.json`.

## Larger matched CPU replication — 30 December 2026

The 100-clip-per-language replication completed successfully:
- Run: [52685386968](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52685386968)
- **400 matched clips total:** 100 per language, same FLEURS validation revision and deterministic selection seed `20261229`.
- CPU / 4 threads; TinyASR full-context second pass, beam 4; Pravega beam baseline.
- 2,000 paired sentence-group bootstrap replicates, seed `20262220`.
- Publisher TEST was not loaded. No speaker IDs are available in this converted FLEURS view.

| Language | Pravega WER | TinyASR WER | WER gain | Pravega CER | TinyASR CER | CER gain |
|---|---:|---:|---:|---:|---:|---:|
| Assamese | 23.02% | **18.82%** | **4.21 pp** | 6.83% | **5.14%** | **1.69 pp** |
| Bengali | 18.77% | **16.01%** | **2.76 pp** | 5.75% | **5.27%** | **0.48 pp** |
| Hindi | 16.64% | **13.06%** | **3.59 pp** | 7.70% | **7.15%** | **0.56 pp** |
| Odia | 21.76% | **19.64%** | **2.12 pp** | 5.74% | **4.86%** | **0.88 pp** |
| **Macro average** | **20.05%** | **16.88%** | **3.17 pp** | **6.50%** | **5.60%** | **0.90 pp** |

Micro WER was **19.84% → 16.65%** (3.19 pp gain). The overall paired macro-WER improvement was **3.17 pp**, with a sentence-group bootstrap 95% CI of **1.94–4.35 pp**. All four per-language WER intervals were above zero: Assamese **2.05–6.67 pp**, Bengali **0.63–4.75 pp**, Hindi **0.71–6.23 pp**, and Odia **0.07–4.17 pp**. The Odia lower bound is close to zero, so its language-specific advantage is less decisive than the aggregate result.

Mean latency was **0.338 s/clip** for TinyASR and **2.392 s/clip** for Pravega beam (about **7.08× faster** in this run). Mean real-time factor was **0.0281 vs 0.2026**.

**Replication decision:** The aggregate accuracy and speed advantage survived an increase from 30 to 100 clips per language. Unlike the 30-clip pilot, Hindi CER also improved in this larger sample (7.70% → 7.15%). This is a stronger development result and supports carrying TinyASR forward as a lightweight Indic ASR candidate. It does **not** establish conversational/noisy-speech performance, speaker-independent generalization, or deployment readiness. FLEURS is read speech and sentence-group IDs are not speakers.

**Next research gate:** Run a separate speaker-aware, conversational/noisy-speech evaluation before training. In parallel, resolve the upstream model-weight licence disagreement before distributing model weights or using them in a closed-source product. Do not treat the larger FLEURS result as permission to bundle the model.

## Fresh 400-clip FLEURS CPU rerun — completed

The later branch rerun reproduced the exact 400-clip FLEURS validation accuracy results:
- Workflow: [52694119882](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52694119882); aggregate artifact [18217731787](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52694119882/artifacts/18217731787).
- Dataset: `google/fleurs`, pinned validation revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`; 100 clips per language (400 matched total).
- Macro WER: 20.0497% → 16.8800%, gain **3.1697 pp**; paired sentence-group bootstrap 95% CI **1.9423–4.3477 pp**.
- Micro WER: 19.8425% → 16.6538%; macro CER: 6.5046% → 5.6038%.
- This rerun's mean inference latency was 1.2598 s/clip (Pravega) vs 0.3468 s/clip (TinyASR), a **3.63×** speed ratio. The earlier 400-clip run reported a different timing ratio; keep the run-specific timings separate rather than treating latency as a fixed property.

Accuracy is unchanged from the earlier 400-clip replication. FLEURS has no reliable speaker IDs in the converted rows; the confidence interval is sentence-group clustered, not speaker clustered. This remains read-speech development evidence, not a speaker-disjoint result.

## Independent external Assamese test — completed (mixed result)

A separate test-only comparison against **MWirelabs/NortheastBench-Speech** completed successfully:
- Latest rerun: [workflow 52694119916](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52694119916); aggregate artifact [18218576295](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52694119916/artifacts/18218576295). Earlier run [52690795074](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52690795074) produced the same accuracy counts.
- Pinned revision: `8cd644834210fe0ee822a284e7dfe6f81ac9b0f8`; Assamese `test` config, **1,000 utterances**, all sourced from Vaani; CC BY 4.0.
- CPU / 4 threads; Pravega full-context beam versus TinyASR full-context second pass, beam 4; matched audio and references. Audio/hypotheses were not uploaded.
 
| Metric | Pravega beam | TinyASR INT4 | TinyASR change |
|---|---:|---:|---:|
| Micro WER | 23.99% | **23.03%** | **0.96 pp better** |
| Micro CER | **7.26%** | 7.45% | 0.19 pp worse |
| Mean latency / utterance (latest rerun) | 1.075 s | **0.219 s** | **4.92× faster** |
| Mean RTF | 0.2561 | **0.0521** | **4.92× faster** |

The 1,000-utterance test contains 9,166 WER units and 48,328 CER units. Pravega produced 2,199 WER errors and 3,510 CER errors; TinyASR produced 2,111 WER errors and 3,601 CER errors. No confidence interval was calculated.

**Interpretation:** This is a modest Assamese WER improvement with a small CER regression, not a clean win across accuracy metrics. It supports TinyASR's CPU speed advantage, but does not establish a major accuracy improvement.

The dataset card says the Vaani native test split is used, but exposed test rows have no speaker IDs; speaker-disjoint evaluation is **not independently verifiable**. This is Assamese-only, not conversational turn-taking or noisy-field validation. Do not pool it with FLEURS, Common Voice or eQOURSE because source, text style and normalization differ. No fine-tuning or optimizer updates were performed.

## Common Voice 19 speaker-aware read-speech test — completed

The public `fsicoli/common_voice_19_0` mirror of Mozilla Common Voice 19.0 was preflighted and evaluated using pinned test-only data:
- Dataset revision: `590c8abec6cf7c8d06e650f1438e60332a796e11`; declared license CC0-1.0; unofficial Hugging Face mirror.
- The mirror's legacy dataset loader has a stale feature schema, so the runner reads pinned `test.tsv` files and their matching test TAR archives directly. Every selected TSV row was checked against its test audio archive member.
- Preflight: [52695175925](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52695175925).
- Completed inference: [52695525412](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52695525412); aggregate artifact [18218320937](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52695525412/artifacts/18218320937).
- Deterministic selection: 30 speaker clusters per language, at most two clips per selected speaker; 120 speakers total and **193 matched clips** (some selected speakers had only one eligible clip). Pravega full-context beam vs TinyASR INT4 full-context second pass, beam 4; CPU / 4 threads.
- Paired speaker-cluster bootstrap: 2,000 replicates, seed 20262221. Exact same audio was used for both systems (audio hashes match).

| Metric | Pravega beam | TinyASR INT4 | TinyASR improvement |
|---|---:|---:|---:|
| Micro WER | 22.89% | **16.79%** | **6.10 pp** |
| Macro WER (equal language weighting) | 23.74% | **16.86%** | **6.88 pp** |
| Micro CER | 7.20% | **5.00%** | **2.19 pp** |
| Macro CER | 7.27% | **4.92%** | **2.34 pp** |
| Mean latency / clip | 0.675 s | **0.163 s** | **4.13× faster** |

The macro WER gain's speaker-cluster bootstrap 95% CI is **4.08–10.20 pp**, supporting a positive average effect across these sampled speakers. Per-language results:

| Language | Clips / speakers | Pravega WER | TinyASR WER | WER gain | Speaker-bootstrap 95% CI |
|---|---:|---:|---:|---:|---:|
| Assamese | 56 / 30 | 18.37% | **17.23%** | +1.13 pp | −2.69 to +5.10 pp |
| Bengali | 34 / 30 | 22.51% | **9.32%** | +13.18 pp | +7.75 to +18.50 pp |
| Hindi | 55 / 30 | 18.58% | **15.04%** | +3.54 pp | −0.86 to +8.06 pp |
| Odia | 48 / 30 | 35.51% | **25.86%** | +9.66 pp | +2.49 to +19.71 pp |

**Interpretation:** This is the strongest speaker-aware read-speech signal so far. The aggregate gain is positive, and the language-level point estimate improves in all four languages. However, the Assamese and Hindi intervals include zero, while the Bengali and Odia intervals are clearly positive. The sample is deliberately small and balanced, not the full test split.

Important boundaries:
- Common Voice is prompted/read speech, not spontaneous conversation, turn-taking, or noisy-field speech.
- The repo is an unofficial mirror; provenance/split mapping should be reviewed before formal external claims.
- Speaker-cluster bootstrap measures variation across selected test speakers; it does **not** prove that these speakers were absent from model training data. Training-data overlap is unknown.
- Do not pool Common Voice with FLEURS, NortheastBench or eQOURSE.
- TinyASR remains research-only until its model-weight licence conflict is resolved. This evaluation performed no training, fine-tuning, or optimizer updates.

## Expanded Common Voice speaker sample — retry blocked before inference

The 30-speaker pilot is complete, but the planned expansion to up to 100 speakers per language **has not produced a score**:
- Attempt: [workflow #52714301871](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52714301871).
- Rust worker build passed; the unit-test import failed before inference because the selector's default argument still referenced the removed `SPEAKERS_PER_LANGUAGE` constant.
- The default was corrected to a fixed 30 for the standalone selection helper in commit `0e5562aa52def826558c687ff162064a23eed00d`. The 100-speaker target is still selected explicitly by the benchmark runner.
- The latest workflow file and runner include the fix, but no rerun has been confirmed. The failed attempt's benchmark step was skipped; it must not be represented as an inference run.

The 193-clip/120-speaker pilot remains the only completed Common Voice result. Keep the proposed expanded sample separate and do not infer its performance from the pilot.

## Indic DiarBench locked conversational comparison — TinyASR added, preflight pending

The repository's existing locked Indic DiarBench protocol is now extended to include TinyASR as a fourth, explicitly pinned CPU candidate:
- Dataset remains `sarvamai/indic-diarbench`, pinned to `2edac741ebf5aa3b669dfef9a584ddb344d210e4`, CC BY 4.0. The duplicate unpinned/latest-revision row-reading preflight has been removed.
- Existing metadata/Parquet-footer preflight passed [#52566974313](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52566974313), reading zero test rows, zero transcript values and zero audio payloads.
- Existing synthetic evaluator CI passed [#52575114432](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52575114432) for the earlier three-model set.
- Existing CPU model-cache preflight [#52575295100](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52575295100) also applies only to that earlier set. Its manifest is intentionally invalid for the updated four-model matrix.
- Frozen model pins in the evaluator now include Pravega beam+LM; IndicConformer-600M INT8 CTC and RNNT; and TinyASR INT4 at model revision `fd84d0d9d53869464859e521b7e783ddae89f056`, Rust runtime revision `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
- Rust worker build/tests and Python evaluator contract tests are now included in both synthetic model-preflight and locked-evaluation workflows. TinyASR is smoke-tested on synthetic silence for all four languages and uses the same pinned runtime adapter as the FLEURS/other research runs.
- **Fresh four-model synthetic model-cache preflight is pending.** The commit-gated workflow requires the exact commit message `RUN SOVEREIGN DIARBENCH MODEL CACHE PREFLIGHT`; it does not load DiarBench rows, audio or transcripts.

The locked evaluator still enforces the existing protocol: 150 ms context on each side, Track A non-overlapping turns and Track B overlapping turns separately, matched crop hashes, Unicode grapheme CER, complete `recording_id` bootstrap clusters, CPU-only inference and aggregate-only artifacts. The one-time publisher TEST workflow still requires a deliberate `RUN_ONCE` input. **It has not been started, and no DiarBench accuracy result exists for TinyASR.**

The model-weight licence discrepancy remains unresolved (pinned README GPL-3.0-or-later versus current Hub metadata Apache-2.0). TinyASR is research-only and must not be bundled or redistributed in a closed-source product. No fine-tuning, optimizer updates, route/default changes or test-set-based model selection are permitted.

## Fine-tuning path if the benchmark earns it

Upstream checkpoints are much larger than the compressed runtime packs. The relevant checkpoint manifest entries are:

| Pack | Architecture / origin | Float checkpoint | Checkpoint SHA-256 |
|---|---|---|---|
| `bn.tzf.gz` | Zapformer, original | `checkpoints/float32/bn/model.safetensors` | `0bc3b27c2f12d1b26f531ca44088178f670cf1c9633b68bd3c06b2628a11d454` |
| `gu-bn-pa-si-or-as.tzf.gz` | Zapformer, original | `checkpoints/float32/gu-bn-pa-si-or-as/model.safetensors` | `0e2d6a68ca6d34952ba386274ded85308a6514c9a0b5f9b2a12678d54898fbc6` |
| `hi-mr-ur.tzf.gz` | Zipformer, dequantized | `checkpoints/float32/hi-mr-ur/model.dequantized.safetensors` | `2f3c4b5885386a377d421587c90b092e04ffafe73b671742b04de5ee9bc6c2ef` |

Recommended sequence:

1. Start with the four-language CPU result. Do not fine-tune merely because the package is small.
2. Before modifying shared packs, build a complete regression set for every language in that pack. The Assamese/Odia pack also contains Gujarati, Bengali, Punjabi and Sinhala. The Hindi pack also contains Marathi and Urdu. A Hindi-only or Assamese/Odia-only update could silently damage the other languages.
3. Prepare mono 16 kHz audio and JSONL rows with `audio`, `text`, and `id`. Preserve the checkpoint's exact tokenizer, token IDs and language ordering. Keep publisher DEV out of training and checkpoint selection.
4. Use the upstream recipes and the pack's own original/dequantized checkpoint only after the model licence is resolved. Dequantized initialization requires `--partial-init`; inspect the missing/loaded tensor report. Run `train/finetune.sh --dry-run` first.
5. Add general-domain replay to avoid overfitting to a narrow domain. Start with the guide's conservative `--max-duration 600`, then adjust only after a successful step.
6. Average the last 3–5 cooldown checkpoints, run the prescribed QAT path, and export a new runtime pack. Keep the original pack untouched.
7. Evaluate the updated pack against the same DEV clips and the full shared-pack regression set. Promote only after reproducible improvements and broader speaker-safe conversational evaluation.

## Exploratory conversational smoke test — 30 December 2026

The pinned eQOURSE conversational corpus smoke run completed successfully:
- Run: [52689268436](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52689268436)
- Dataset: `eQOURSE/multilingual-speech`, revision `68de945ebf85bf150419a895a3ee9653d9372020`, CC BY 4.0.
- Exactly **41 valid utterance segments** from four target-language recordings (Assamese 9, Bengali 11, Hindi 12, Odia 9). One Hindi segment with an invalid/missing end timestamp was excluded.
- Each language has one recording and two speaker IDs. The recordings are described as clean or minimal-background-noise and the metadata identifies telephony simulations (medical helpline, retail pharmacy, rural banking support; Hindi collection method is blank).
- Audio was checksum-verified, resampled to mono 16 kHz and cropped by its annotated start/end offsets. Both systems used identical crops and references.
- Pravega full-context beam and TinyASR full-context pass (beam 4), CPU / 4 threads. Audio and hypotheses were not uploaded.

| Language | Clips | Pravega WER | TinyASR WER | WER gain | Pravega CER | TinyASR CER | CER gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Assamese | 9 | 41.80% | **31.15%** | +10.66 pp | 22.57% | **19.88%** | +2.69 pp |
| Bengali | 11 | 87.39% | **70.59%** | +16.81 pp | 83.11% | **57.63%** | +25.48 pp |
| Hindi | 12 | 76.04% | **59.38%** | +16.67 pp | 75.22% | **42.44%** | +32.78 pp |
| Odia | 9 | **48.53%** | 51.47% | −2.94 pp (regression) | **27.02%** | 37.88% | −10.86 pp (regression) |
| **Macro by language** | **41** | **63.44%** | **53.15%** | **+10.30 pp** | **51.98%** | **39.46%** | **+12.52 pp** |

Micro WER was **64.50% → 53.78%** (gain **10.72 pp**); micro CER was **52.25% → 39.57%** (gain **12.68 pp**). Mean inference latency was **1.423 s/segment** for Pravega and **0.188 s/segment** for TinyASR (about **7.57× faster** in this small run). Mean RTF was 0.2334 vs 0.0323.

**Interpretation:** This tiny simulated-conversation smoke supports the FLEURS result in Assamese, Bengali and Hindi, but it exposes an Odia regression. Its absolute error rates are high for both models, and the tiny corpus consists of one clean simulated recording and two speakers per language. There are too few speakers/recordings to calculate a meaningful speaker-cluster confidence interval or claim held-out-speaker generalization. Do not treat this as real-world noisy-speech validation.

**Decision:** Continue TinyASR as a strong lightweight Indic candidate, but keep Odia under a specific regression flag. Next, obtain larger speaker-diverse extempore/conversational data and a genuine noisy-speech test. IndicVoices is a promising larger candidate (read/extempore/conversational speech and many speakers) but is gated; the account holder must personally accept its dataset access conditions before it is used. No fine-tuning was started.

## Integrity and licence follow-up

The first live CPU run passed the Rust build and 42 tests, then stopped at the first ASR pack because the implementation compared the manifest's archive SHA-256 with the decompressed `.tzf` bytes. The manifest value was correct: Hugging Face's pinned file page shows archive SHA-256 `5199fb8981ed019731d7baa1b078043607814b9c10ee76f0ef741a4583d9c83d`, exactly matching the manifest's `runtime_sha256`. SOVEREIGN now checks the downloaded `.tzf.gz` archive against that value **before** decompression, records the decompressed runtime hash separately, and also pins the Silero VAD gzip SHA-256 (`4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13`).

The model card and Hub metadata disagree on the model-weight licence. This is a separate issue from the Rust library's Apache-2.0 change. Keep the model research-only until Telegram or the model publisher resolves the discrepancy in the actual model card/licence files.

## Current training and compute status

- The separate SOVEREIGN CPU experiments have already shown that 500 CTC-head updates on the 600M model changed greedy WER only from 25.8647% to 25.8172% on their sample. That was a very small gain, not a deployment-quality result.
- Whisper-Tiny's expanded CPU pilot showed a clear training signal (four-language macro WER 122.38% to 91.20%), but absolute error remained too high.
- The TinyASR integration is an **inference/evaluation preparation**. No TinyASR fine-tuning run has been started and no TinyASR optimizer update is claimed.
- The new workflow uses GitHub-hosted CPU only. It does not invoke Lightning, Hugging Face Jobs, Gemini, or any paid service.

## Primary sources

- [TinyASR model card and benchmark table](https://huggingface.co/TelegramMessenger/TinyASR)
- [TinyASR fine-tuning guide](https://huggingface.co/TelegramMessenger/TinyASR/blob/main/train/README.md)
- [TinyASR float32 checkpoint manifest and runtime hashes](https://huggingface.co/TelegramMessenger/TinyASR/blob/main/checkpoints/manifest.json)
- [Pinned model README showing its GPL-3.0-or-later declaration](https://huggingface.co/TelegramMessenger/TinyASR/blob/fd84d0d9d53869464859e521b7e783ddae89f056/README.md)
- [Pinned shared Indic pack archive metadata and SHA-256](https://huggingface.co/TelegramMessenger/TinyASR/blob/fd84d0d9d53869464859e521b7e783ddae89f056/models/gu-bn-pa-si-or-as.tzf.gz)
- [Pinned VAD archive SHA-256](https://huggingface.co/TelegramMessenger/TinyASR/blob/fd84d0d9d53869464859e521b7e783ddae89f056/models/silero_vad.onnx.gz)
- [TinyASR Rust runtime source](https://github.com/dkaraush/tinyasr)
- [Runtime licence change commit](https://github.com/dkaraush/tinyasr/commit/ded454fb883c967cbb970a866170ada4b7f85fc9)
