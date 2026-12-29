# SOVEREIGN public CPU real-speech pilot

This is an isolated experimental folder. It does not modify the repository's existing notebook or default branch.

## Experiment
- Dataset: Google FLEURS **validation** split, pinned revision. A seeded uniform reservoir sample is drawn from the entire validation split per language (not simply the first rows); the seed and eligible population counts are recorded.
- Languages: Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu and Urdu.
- Pravega v1: public 297.6M-parameter Zipformer2/RNN-T, both greedy and official 4-hypothesis beam search with per-language 5-gram LM + LODR, full-context CPU decoding, on the exact same recordings. Beam-LM assets are pinned to the model revision and SHA-256 recorded.
- SraVaani 1.5: public third-party Sherpa-ONNX INT8 conversion, eight declared languages. Four model files are SHA-256 checked before inference.
- Outputs: per-clip predictions, WER/CER, per-language and paired bootstrap intervals, median latency/RTF, SraVaani token-confidence diagnostics, separate WER- and CER-oriented out-of-fold routing experiments, and speaker metadata when available.
- Compute: standard GitHub-hosted CPU runner only. No GPU, API key, secret or paid endpoint. Original source audio is not uploaded as an artifact.
- A 90-clip CTranslate2 Whisper Tiny INT8 experiment completed for Assamese, Gujarati and Urdu. It was about 1.53× faster but micro-WER/CER were 125.01%/125.84%, compared with Pravega's 23.02%/8.60%; therefore Tiny was rejected. A 145 MB Whisper Base INT8 checkpoint is being tested on the same recordings. Neither Whisper candidate declares Odia support.
- A separate Odia-specialist option has been identified: a 197 MB ONNX IndicConformer CTC model with dynamic INT8 quantization. The publisher reports 19.7% WER / 5.5% CER and 364 ms per clip on 8 CPU threads using 30 FLEURS dev recordings; SOVEREIGN is now benchmarking it on a seeded full-validation sample against Pravega before any routing change.

## Measured decoder trade-off

On 360 exact waveform-hash matched recordings, Pravega beam+LM compared with Pravega greedy produced micro-WER 20.21% versus 24.11% and micro-CER 8.42% versus 9.82%. Paired clip-bootstrap 95% CIs for beam minus greedy were [-4.65, -3.20] WER points and [-1.66, -1.13] CER points. Median latency rose from 1.61 s to 2.28 s. On 240 shared-language recordings, SraVaani INT8 was faster than Pravega beam+LM (0.927 s versus 2.371 s median latency) but had worse micro-WER (24.84% versus 20.19%) and CER (16.33% versus 8.85%). These are development results from the earlier fixed 30-clip sample, not independent final scores. The beam+LM validation score is also not independent because its fusion weights were tuned on validation.

## New official Indic frontier evidence (December 2026)

Project Vaani/IISc's official SraVaani 1.5 evaluation reports a 20.1% equally weighted average WER across 18 Indian languages, compared with 35.7% for Gemini 3.5 Transcribe across the same nine public/research test sets. Its per-language published results are lower than Gemini's for Assamese (13.70% vs 20.90%), Bengali (14.49% vs 17.09%), Hindi (11.73% vs 12.14%) and Odia (22.33% vs 28.74%). These are publisher-reported multi-dataset figures, not this pilot's results. Differences below one point are within the publisher's noise note. Source: https://vaani.iisc.ac.in/models/sravaani-1.5.

SraVaani 1.5 is an approximately 458M-parameter MIT model with CPU/mobile deployment claims, FP16 TorchScript (~940 MB) and official INT8 ONNX (~590 MB) releases. The official Hugging Face repository requires the account holder to review/accept its information-sharing access condition; the official ONNX Drive distribution is also access-controlled. This project has not downloaded the official weights.

**Do not conflate the official checkpoint with the third-party INT8 conversion tested in this pilot.** Our 30-clip FLEURS validation screen of the third-party Sherpa conversion scored 23.83% Bengali and 16.88% Hindi WER versus Pravega's 21.50% and 15.93%. That is a small validation comparison of a different artifact/split, not a refutation of the publisher's official results. A separate 100-clip-per-language matched CPU replication is now running as GitHub Actions [run 1](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52519216815); it compares Pravega beam+LM and the same third-party INT8 conversion on identical audio. Official SraVaani model weights remain a separate follow-up candidate.

## Expanded third-party SraVaani INT8 replication

A 100-clip-per-language matched FLEURS validation replication compared Pravega beam+LM with the public third-party SraVaani Sherpa-ONNX INT8 conversion on identical Bengali/Hindi audio hashes. The shared macro WER was 17.71% for Pravega and 21.59% for SraVaani; paired sentence-group bootstrap favoured Pravega by 3.88 percentage points (95% CI 1.93 to 6.03 points in Pravega's favour). SraVaani was faster but had substantially worse CER. This conversion is not recommended for accuracy routing. It is not the official gated SraVaani checkpoint. See [100-clip replication](docs/SOVEREIGN_SRAVAANI_INT8_100_CLIP_REPLICATION_2026-12-29.md).

## Natural conversational speech pilot

A first eQOURSE natural-speech screen compared Pravega, both IndicConformer heads and a SraVaani Q8 GGUF conversion on 41 segments. IndicConformer CTC led the aggregate point estimates (55.80% macro WER / 40.52% macro CER) and had mean RTF 0.154; Pravega beam+LM was 63.44% / 51.98% and mean RTF 0.253. This is preliminary: there was only one source recording per language, and the collection declares no train/dev/test split. No speaker-generalisation or confidence-interval claim is made. See [natural conversational pilot report](docs/SOVEREIGN_NATURAL_CONVERSATIONAL_SPEECH_PILOT_2026-12-29.md).

## Optional 120M CPU candidate

A separate public CTC ONNX export of AI4Bharat IndicConformer has approximately 120M parameters per language, covers 12 Indic languages and uses one ~470 MB ONNX file per language. SOVEREIGN has an optional CPU-only CLI backend with lazy one-language-at-a-time loading. It is pinned to revision `16f1697d0631c9bb88e371fca24577efe0aa8617`, declared CC BY 4.0, and requires attribution.

Run (after installing the optional requirements):

```powershell
python -m pip install -r sovereign_fast/requirements-indicconformer-120m.txt
python sovereign_fast/transcribe.py recording.wav --language Hindi --mode indicconformer-120m
```

Its matched 120-clip FLEURS comparison is currently running; accuracy, speed and peak-memory results are pending. Full details: [120M CPU candidate](docs/SOVEREIGN_INDICCONFORMER_120M_CPU_CANDIDATE_2026-12-29.md).

## Multi-speaker code-mixed IndicContextEval result

A speaker-balanced CPU evaluation covered 30 Bengali speakers, 30 Hindi speakers and 19 Odia speakers (228 segments). IndicConformer RNNT achieved 17.06% native-script macro WER versus Pravega beam+LM at 18.30%; its paired speaker-cluster 95% improvement interval was +0.42 to +2.08 WER points. The improvement was positive for Bengali and Hindi; Odia did not improve. CTC reached 17.78% macro WER but its aggregate interval crossed zero. The SraVaani Q8 GGUF conversion reached 24.02% and was significantly worse.

The opt-in `indiccontext-preview` CLI mode now routes Bengali/Hindi to RNNT and uses Pravega beam for Odia/Assamese. This preview is not the default route and does not claim Assamese evidence from IndicContextEval. See [full speaker-clustered results](docs/SOVEREIGN_INDICCONTEXTEVAL_SPEAKER_CLUSTERED_RESULTS_2026-12-29.md).

## Four-language INT8 CPU challenger — IndicConformer-600M

A public INT8 ONNX export of IndicConformer-600M was evaluated on the same 120 FLEURS validation clips as Pravega (30 each Assamese/Bengali/Hindi/Odia). The encoder is dynamic INT8; decoder heads remain FP32. Results:

| Model/head | Four-language macro WER | Macro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|
| Pravega beam+LM | 20.75% | 6.81% | 0.232 | 2.66 s |
| IndicConformer CTC | 19.53% | 6.78% | 0.081 | 0.93 s |
| IndicConformer RNNT | 18.54% | 6.87% | 0.121 | 1.37 s |

The CTC and RNNT point estimates improve macro WER by 1.22 pp and 2.21 pp respectively, but paired sentence-group bootstrap intervals both cross zero: [-0.99, +3.16] pp and [-0.25, +4.33] pp. CTC is the fastest and slightly lowers CER, but it regresses on Odia; RNNT is a better Odia point estimate with slightly higher macro CER. These are promising CPU candidates, not proven winners. Full details: [IndicConformer INT8 CPU benchmark](docs/SOVEREIGN_INDICCONFORMER_INT8_CPU_RESULTS_2026-12-29.md).

## Compact 540 MB CPU candidate — SraVaani 1.5 GGUF Q8_0

A public community GGUF Q8_0 conversion of SraVaani 1.5 was tested on the same 120 FLEURS validation clips as Pravega. It ran with `transcribe-cpp` 0.6.0, explicitly CPU-only, four threads.

| Model | Macro WER | Macro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|
| Pravega beam+LM | 20.75% | 6.81% | 0.2420 | 2.78 s |
| SraVaani 1.5 GGUF Q8_0 (~540 MB) | 20.72% | 10.76% | 0.1131 | 1.28 s |

The WER point estimate is effectively tied (paired 95% sentence-group CI for improvement: [-1.64,+1.83] pp), but GGUF is ~2.14× faster by mean RTF and ~2.18× faster by median latency. Its CER is materially worse in every tested language, so keep it as a compact latency-first option, not an accuracy default. It is a community conversion, distinct from the gated official checkpoint and the Sherpa INT8 export. Full report: [SraVaani GGUF Q8 CPU results](docs/SOVEREIGN_SRAVAANI15_GGUF_Q8_CPU_RESULTS_2026-12-29.md).

## New evidence: natural speech and 100-clip Sherpa replication

The 100-clip-per-language FLEURS replication found that the third-party SraVaani Sherpa INT8 conversion is about 2.13× faster than Pravega, but **3.88 WER points worse** on the matched Bengali/Hindi overlap (95% sentence-group CI for Pravega minus SraVaani: [-6.03,-1.93]). It should remain a latency baseline, not an accuracy teacher. This result applies only to the third-party Sherpa INT8 conversion, not official SraVaani 1.5 weights or the Q8_0 GGUF conversion. [Full replication report](docs/SOVEREIGN_SRAVAANI15_SHERPA_INT8_100_CLIP_REPLICATION_2026-12-29.md).

A separate 41-segment natural conversational pilot (one source recording per language) found IndicConformer CTC at 55.80% macro WER / 40.52% CER versus Pravega at 63.44% / 51.98%. This is descriptive only: no independent speaker/recording split exists, and the sample is too small to represent real-world Indic conversational speech. Latin-script-containing segments remain difficult for all models. [Full natural-speech report](docs/SOVEREIGN_NATURAL_INDIC_CONVERSATIONAL_PILOT_2026-12-29.md).

## Experimental 120M per-language CPU candidate

An additional lightweight candidate is now implemented in the CPU CLI: public CC BY 4.0 per-language IndicConformer-120M CTC ONNX exports for 12 Indic languages, including Assamese, Bengali, Hindi and Odia. It loads one language's approximately 470–493 MB ONNX file and vocabulary at a time, uses the model card's NeMo-compatible preprocessing, and forces ONNX Runtime CPUExecutionProvider. It is float32, not quantized.

Install and run:

```powershell
python -m pip install -r sovereign_fast/requirements-base.txt
python -m pip install -r sovereign_fast/requirements-indicconformer-120m.txt
python sovereign_fast/transcribe.py recording.wav --language Assamese --mode indicconformer-120m
```

The mode is opt-in and is not yet accuracy- or memory-benchmarked against the 600M CTC/RNNT export. The matched FLEURS CPU workflow is configured separately; promotion depends on measured WER/CER, cold-start, RSS/peak memory and RTF. Preserve the upstream AI4Bharat attribution required by CC BY 4.0.


## Speaker-clustered natural speech: IndicContextEval

The clean, successful rerun evaluated 228 segments from 79 speakers across Bengali, Hindi and Odia. IndicConformer INT8 RNNT achieved **17.22% macro native WER**, versus 18.30% for Pravega beam+LM. Its paired speaker-cluster bootstrap improvement is +1.10 pp (95% CI +0.25 to +1.92 pp). The gain is supported in Bengali and Hindi; Odia did not improve, and Assamese is not in this dataset. IndicConformer CTC had the best CER and fastest latency, but its macro-WER interval crosses zero. SraVaani Q8_0 was faster than Pravega but materially worse in native WER/CER. See the [clean speaker-clustered report](docs/SOVEREIGN_INDICCONTEXTEVAL_SPEAKER_CLUSTERED_RESULTS_2026-12-29.md) and [successful rerun 52551984895](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52551984895).

The CPU CLI now exposes an explicit, experimental `indiccontext-preview` mode: RNNT for Bengali/Hindi and Pravega beam fallback for Assamese/Odia. It does **not** change the default route. The parser, tests and CLI workflow are aligned; the model-free CLI checks passed in [Actions run 52553595932](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52553595932).


## Locked external four-language conversational test: Indic DiarBench

The next external gate is the public CC BY 4.0 [Indic DiarBench dataset](https://huggingface.co/datasets/sarvamai/indic-diarbench), pinned to revision `2edac741ebf5aa3b669dfef9a584ddb344d210e4`. It has a test-only split, human-corrected speaker-attributed turns and source recording IDs. The target languages comprise about 27.9 hours across Assamese, Bengali, Hindi and Odia. The metadata-only preflight **passed** in [Actions run 52566974313](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52566974313). All 22 configs declare a `test` split; Parquet footers verify 27 Assamese, 104 Bengali, 94 Hindi and 48 Odia test clips (273 total), without reading rows or audio/transcript values. The frozen evaluator and synthetic tests are implemented. It separates Track A (non-overlapping turns, primary WER/CER) from Track B (overlap stress test), uses 150 ms context padding, and resamples full recording groups for paired intervals. Its first local matrix is Pravega beam and a third-party IndicConformer-600M INT8 ONNX CTC/RNNT export—not the official NeMo checkpoint or a complete publisher-comparator matrix. Synthetic-only CI **passed** in [run 52575114432](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52575114432) with 20 tests, including Unicode grapheme-CER coverage. The CPU-only synthetic-silence model-cache preflight **passed** in [run 52575295100](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52575295100), artifact `18168230772`. It used PyTorch `2.6.0+cpu`; all active ONNX sessions used only `CPUExecutionProvider`; peak RSS was 2.81 GB. IndicConformer load was 8.98 s; one-second silence inference means were 0.212 s CTC, 0.219 s RNNT and 0.414 s Pravega beam. These are synthetic readiness timings, not speech-accuracy figures. The manifest confirms zero dataset rows/audio/transcripts accessed. Audio crops are spooled temporarily to disk and loaded one at a time to bound memory. The separate model-cache preflight is complete; **ASR inference has not run**. The publisher TEST rows remain unopened; the one-shot evaluation still requires explicit `RUN_ONCE` authorization. The locked workflow is manual-only and requires `RUN_ONCE`; publisher TEST rows remain unopened. See the [locked evaluation protocol](docs/SOVEREIGN_INDIC_DIARBENCH_LOCKED_TEST_PROTOCOL_2026-12-29.md) and [22-language test plan](docs/SOVEREIGN_INDIC_DIARBENCH_LOCKED_TEST_PLAN_2026-12-29.md).

## First four-language CPU student training pilot

The first Whisper-Tiny CPU fine-tuning smoke test reduced macro WER from 120.90% to 99.23% and macro CER from 140.46% to 86.42% on 64 previously unexposed DEV clips. That is a useful training-pipeline milestone, but the final WER remains unusable for practical transcription. The checkpoint stays **experimental and not routeable**. See the [full Whisper-Tiny pilot report](docs/SOVEREIGN_WHISPER_TINY_FOUR_LANGUAGE_CPU_PILOT_2026-12-29.md) and [training run 52530861487](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52530861487).

## Important limits
This is a development validation experiment, not a final leaderboard. FLEURS test remains untouched. Pravega's model card states its beam-LM fusion weights were tuned on the FLEURS validation set; therefore beam+LM results on this split are development evidence, not an independent final estimate. A frozen evaluation on untouched test data is still required.
Bootstrap intervals resample speaker clusters within language when the pinned data supplies speaker IDs, and otherwise resample clips. Router cross-validation holds speakers out between folds when IDs are available, with an explicit clip-level fallback otherwise.
Pravega is language-conditioned; SraVaani performs automatic language detection and supports eight languages in this public INT8 conversion. Official SraVaani 1.5 publisher results report 20.1% average WER across 18 Indic languages versus 35.7% for Gemini 3.5 on nine shared test sets, but those are not SOVEREIGN-reproduced results and the official weights remain gated. Use Pravega greedy for heavily code-mixed speech until a matched code-switch benchmark supports another choice. Do not claim superiority over Sarvam or Gemini based solely on this pilot.

## Attributions and licences
- FLEURS: CC-BY-4.0.
- Pravega weights and language models: CC-BY-4.0; inference code: Apache-2.0.
- SraVaani source model and the third-party Sherpa-ONNX conversion: MIT as declared by the model publisher.
- No model weights or source audio are committed to this repository.

The workflow produces a seven-day Actions artifact containing metrics, predictions, OOF router assignments and an execution report.

## End-user CPU CLI

For local WAV/FLAC transcription with explicit latency/fidelity choices, see [the SOVEREIGN Fast CLI](sovereign_fast/README.md). Its default `fast` mode uses SraVaani INT8 on the eight supported languages and Pravega greedy on the remaining four; `balanced` uses Pravega greedy and `accuracy` uses Pravega beam+LM. The CLI loads one model once for multiple files and reports inference latency separately from model initialization.

The observed speed/accuracy trade-off is documented in the CLI guide. The fast mode is a deliberate latency-first option, not a claim of superior CER. The WER-only learned router remains experimental because its initial out-of-fold result improved WER but worsened CER.

For the separate four-language IndicConformer CPU path, install the optional ONNX/TorchScript dependencies and select a head explicitly:

```powershell
python -m pip install -r sovereign_fast/requirements-base.txt
python -m pip install -r sovereign_fast/requirements-indicconformer.txt
python sovereign_fast/transcribe.py recording.wav --language Assamese --mode indicconformer-ctc
python sovereign_fast/transcribe.py recording.wav --language Odia --mode indicconformer-rnnt
```

This optional model is pinned to `yashwork-byte/indic-conformer-600m-int8-onnx` revision `9c590ef62f537c30de47df62e525539938549f13`; only the encoder is INT8, with FP32 decoder heads. It runs on CPU only and requires four supported languages: Assamese, Bengali, Hindi and Odia. The default CLI router is unchanged. Full measurements, confidence intervals and limitations are in [the IndicConformer CPU report](docs/SOVEREIGN_INDICCONFORMER_INT8_CPU_RESULTS_2026-12-29.md).
