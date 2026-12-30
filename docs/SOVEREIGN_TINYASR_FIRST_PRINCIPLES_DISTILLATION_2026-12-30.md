# SOVEREIGN Micro — first-principles TinyASR distillation design

Date: 30 December 2026

## Objective

Build a single, offline, four-language Indic ASR pack for Assamese, Bengali, Hindi and Odia. The first research target is **one INT4 deployment pack at or below 20 MiB**, with WER/CER no worse than the best current teacher on speaker-disjoint natural speech. The size target and quality gate are hypotheses, not claimed results.

The end goal is not to copy Telegram's binaries. It is to reproduce the useful engineering ideas, use the published trainable checkpoints and recipes lawfully, and create a SOVEREIGN-owned student adapted to our data and evaluation protocol.

## What the upstream release actually provides

Pinned upstream model snapshot used for this design:

- Repository: `TelegramMessenger/TinyASR`
- Snapshot: `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`
- Runtime source: `dkaraush/tinyasr`, commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`
- Licence metadata on the current model card: Apache-2.0
- Model family: quantized INT4 Zipformer / Zapformer, with published float32 checkpoints, tokenizer files, configuration, training code, QAT and exporters.

The published Indian-language packs are not one 34 MiB file for all four languages:

| Pack | Languages in pack | Published compressed size |
|---|---|---:|
| `gu-bn-pa-si-or-as.tzf.gz` | Gujarati, Bengali, Punjabi, Sinhala, Odia, Assamese | 38.3 MB |
| `hi-mr-ur.tzf.gz` | Hindi, Marathi, Urdu | 31.8 MB |

Using both upstream packs for the four target languages means downloading about 70.1 MB, before the shared VAD. This is still small, but it makes a unified student worthwhile.

The upstream checkpoint manifest says the first pack has an original Zapformer float32 checkpoint at `checkpoints/float32/gu-bn-pa-si-or-as/model.safetensors` (278,794,068 bytes). The Hindi pack's checkpoint is marked dequantized Zipformer at `checkpoints/float32/hi-mr-ur/model.dequantized.safetensors` (245,883,824 bytes). These are different architectures. We must not pretend that the Hindi weights can be copied into the Zapformer checkpoint.

The current Zapformer C6 recipe uses:
- Causal Zapformer v10 encoder.
- TDT/transducer objective, without CTC or attention decoder by default.
- Four encoder stages: 3/4/12/4 blocks.
- Encoder dimensions: 256/384/512/384.
- Feed-forward dimensions: 1024/1536/1536/1536.
- Four attention heads per stage and 16 kHz mono input.
- A separate 1024-token SentencePiece block per language, with language decoder support.

The official training notes describe CUDA, PyTorch/torchaudio/k2 and icefall requirements, plus checkpoint averaging, a short INT4 group-64 QAT phase and a TZF exporter. The inference C API returns transcript word events and timestamps, not teacher probability distributions. Therefore the first distillation path will be sequence-level pseudo-label distillation; true logit-KL distillation needs an instrumented float32 teacher in the training stack.

## Existing SOVEREIGN adaptation control

A separate CPU-only pilot on the official IndicConformer 600M checkpoint completed on 30 December 2026: [workflow run 52677736017](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52677736017).

It updated only the final Conformer encoder block plus the CTC head for 100 optimizer steps. The other 23 encoder blocks, the RNNT path and the remaining model parameters were frozen. It used 896 TRAIN and 448 DEV clips from the pinned 14-language FLEURS split, with 32 DEV clips per language.

For the four SOVEREIGN target languages, the macro scores were:

| Metric | Frozen base | Final-block + CTC adapter | Change |
|---|---:|---:|---:|
| Macro WER | 16.87% | 16.32% | -0.55 pp |
| Macro CER | 5.92% | 5.80% | -0.12 pp |

Per-language WER (base → adapted): Assamese 18.88 → 19.36%; Bengali 15.81 → 14.74%; Hindi 10.84 → 10.23%; Odia 21.95 → 20.96%. Assamese regressed, so this small mean gain does not meet the all-language promotion gate. DEV is read speech, not speaker-disjoint natural speech. The run itself marks `promotion_eligible: false`.

The adapter is about 124 MB and still requires the 2.52 GB base checkpoint. This experiment is a useful partial-adaptation control, not a smaller standalone ASR model. It makes the need for an actually compact student clearer.

## Proposed SOVEREIGN teacher set

- TinyASR Zapformer pack: Assamese, Bengali and Odia.
- TinyASR Zipformer pack: Hindi.
- SOVEREIGN Pravega beam+LM as an independent sequence teacher for all four languages.
- The in-progress IndicConformer work may be added as a third teacher only after it produces usable, independently validated results.

Do not use a teacher's output as ground truth without checking it. For pseudo labels, retain only examples that pass normalization, language, duration and teacher-agreement checks. The new pseudo-label builder defaults to TinyASR/Pravega agreement. Human-transcribed samples remain the gold set.

## Student design — one four-language Zapformer

Train one compact Zapformer v10 student from scratch rather than merging a Zipformer checkpoint into a Zapformer checkpoint.

Candidate `micro-v0` changes the C6 architecture while keeping the same broad model family and TDT path:

| Setting | Upstream C6 | Micro-v0 proposal |
|---|---:|---:|
| Encoder blocks | 3, 4, 12, 4 | 2, 3, 8, 3 |
| Encoder dimensions | 256, 384, 512, 384 | 192, 256, 320, 256 |
| Unmasked dimensions | 256, 384, 512, 384 | 192, 256, 320, 256 |
| Feed-forward dimensions | 1024, 1536, 1536, 1536 | 768, 1024, 1280, 1024 |
| Attention heads | 4, 4, 4, 4 | 4, 4, 4, 4 |
| Downsampling | 1, 2, 4, 2 | 1, 2, 4, 2 |
| Tokenizer | 1024 per language | 1024 per language |
| Languages | 6-language group | as, bn, hi, or |

This is an experiment config, not a measured model. Parameter count, RAM and exported pack size must be read from the actual trained checkpoint and generated TZF file. Keep a full C6-derived student as a control so we can distinguish gains from data, architecture and quantization.

## Training strategy

1. **Gold-data anchor.** Start with speaker-disjoint human transcripts from IndicVoices and FLEURS. Keep each source's licence and immutable revision in every manifest. IndicVoices is published as CC-BY-4.0; FLEURS is CC-BY-4.0.
2. **Pseudo-label expansion.** Run the native TinyASR packs and Pravega on TRAIN-only speech. Keep consensus examples and preserve the source dataset, split, audio hash and speaker HMAC. Do not pseudolabel DEV or TEST.
3. **Sequence-level KD.** Train the smaller student with the teacher transcript as the sequence target using the upstream TDT/transducer training route. Mix these labels with gold examples, and retain some broad-domain speech replay to limit forgetting.
4. **Optional logit KD.** Add a teacher-forced joiner-distribution KL term only after the float32 teacher and student can be evaluated on identical token prefixes. Apply it to selected/pruned time-token positions to avoid materializing the full dense time × token × vocabulary tensor.
5. **Checkpoint averaging.** Average 3–5 cooldown-tail checkpoints as recommended by the upstream training notes.
6. **INT4 QAT.** Apply group-64 quantization-aware training and export to TZF. Validate the streaming and full-context paths separately.
7. **Compression search.** Compare C6, Micro-v0 and (only if quality allows) smaller variants. Measure actual bytes, peak RAM, CPU RTF, WER and CER before deciding which one is the Pareto winner.

Starting data-mix ratio for the first controlled run: 70% gold / 30% accepted pseudo-labelled cuts by sampling weight. This is only a starting experiment; sweep 90:10, 70:30 and 50:50 and keep the gold-only model as a control.

## Evaluation and promotion gates

- Development: pinned FLEURS validation, identical clips across teachers and students.
- Natural speech: speaker-disjoint IndicVoices conversational/extempore subset, with recording/speaker clusters kept intact.
- Report per-language WER/CER, macro and micro scores, confidence intervals, punctuation-preserving and normalized metrics, real-time factor, model load time, peak resident memory and pack bytes.
- Keep publisher TEST closed until the evaluation plan and checkpoint are frozen.
- Promote only if the student is smaller and either improves accuracy or passes a predeclared non-inferiority margin on every language. No single aggregate score can hide a language regression.
- Keep original TinyASR and SOVEREIGN teacher routes available as fallbacks.

## Compute reality

The public upstream recipes explicitly target NVIDIA CUDA, k2 and custom TDT training components. The free GitHub Actions runner used for this project is CPU-only; it can build the native inference runtime, validate manifests, create pseudo-labels and run evaluation, but it is not a substitute for a CUDA training run. No paid GPU job is started by this experiment. The training code and recipes will be kept reproducible, and any model-quality claim waits for an actual successful training/evaluation artifact.

## Files in this branch

- `experiments/configs/sovereign_tinyasr_zapformer_micro_v0.json`: candidate compact architecture.
- `experiments/pseudo_label_tinyasr.py`: TRAIN-only two-teacher pseudo-label pipeline.
- `experiments/SOVEREIGN_TINYASR_DISTILLATION_DATA_CONTRACT.md`: manifest and data isolation contract.

No model weights, audio, per-clip transcripts or pseudo-label outputs are committed.
