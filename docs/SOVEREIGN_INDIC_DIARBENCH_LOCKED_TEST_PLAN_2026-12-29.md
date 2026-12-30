# SOVEREIGN — Indic DiarBench locked 22-language evaluation protocol

**Date:** 2026-12-29  
**Status:** Locked evaluation only. This benchmark is never a training, pseudo-labelling, threshold-tuning or model-selection-development source.

## 1. Purpose

Add a final breadth-and-realism test that covers all 22 scheduled Indian languages in natural multi-speaker audio. This complements, and must remain separate from:

- FLEURS: controlled read speech;
- IndicContextEval: speaker- and attribute-stratified evaluation for eight languages (the current SOVEREIGN run covers Bengali, Hindi and Odia);
- eQOURSE: a very small conversational smoke test.

Do not pool these corpora into one score. Their recording conditions, reference conventions and sampling frames differ.

## 2. Dataset identity and immutable source

- Dataset: `sarvamai/indic-diarbench`
- Revision: `2edac741ebf5aa3b669dfef9a584ddb344d210e4`
- Split: `test` only
- Declared licence: CC BY 4.0
- Published population: 1,164 samples, approximately 108 hours, 22 scheduled languages, 590 source recordings, and speaker-attributed human-corrected transcripts.
- Dataset card: https://huggingface.co/datasets/sarvamai/indic-diarbench
- Paper: https://arxiv.org/abs/2607.23808

The repository exposes one `test` split per language. The dataset is publicly accessible and its annotations are already published. It is therefore a *SOVEREIGN-held-out test*, not a secret or globally uncontaminated benchmark. Other providers may have used it in their own development. We must state that limitation.

## 3. Language and condition coverage

The 22 language codes are:

`as, bn, brx, doi, gu, hi, kn, ks, kok, mai, ml, mni, mr, ne, or, pa, sa, sat, sd, ta, te, ur`.

Published recording-condition coverage is not uniform:

- Near-field: approximately 53.2 hours and covers all 22 languages.
- Far-field: approximately 26.8 hours, concentrated in the eight largest language populations.
- In-the-wild: approximately 27.6 hours, concentrated in ten widely spoken languages.

Consequently, report the actual per-language, per-condition denominators. Never imply every language has far-field and in-the-wild coverage.

## 4. Strict no-leakage rules

1. Never use this dataset for supervised training, fine-tuning, pseudo-label generation, teacher calibration, tokenizer training, prompt tuning, language routing, confidence calibration, threshold selection or PRISM sampling.
2. Do not copy references, audio, speaker IDs, segment transcripts or model hypotheses into a training manifest.
3. Do not publish raw audio, references, hypotheses, speaker IDs or demographics as CI artifacts.
4. Pin the exact dataset revision and verify the split is `test` before materialising any audio.
5. Freeze model weights, model revisions, decoding parameters, text normalisation, language routing, segment policy and metrics before the first official run.
6. A failed infrastructure run may be retried only if it produced no usable metric artifact and did not trigger tuning. A completed test result may not be used to modify the same candidate and then be reported as an untouched test.
7. For later model iterations, use separate training/development data and keep this benchmark as a final release gate. A new final evaluation must be labelled a new candidate/release, with previous results retained.

## 5. Scoring tracks

The dataset is a joint diarization-and-ASR benchmark. SOVEREIGN must not conflate ASR-only and speaker-attributed metrics.

### Track A — ASR-only, non-overlapping speech

Primary initial track for CTC/RNNT recognisers that do not output speaker identities:

- Read `annotated_transcript` exactly as published.
- Identify timestamped segments that do not overlap a different speaker's segment.
- Crop each eligible segment from the 16 kHz mono recording with a fixed 150 ms context margin, clipped to the recording bounds.
- Score the cropped segment against its own reference text.
- Report native/mixed-script conventions exactly as annotated; do not silently transliterate or remove English parenthetical material.
- Report macro-language WER, micro-WER, macro/micro grapheme CER, and per-language denominators.
- Report near-field, far-field and in-the-wild slices only where the source provides them.

The non-overlap primary score prevents a non-diarizing recogniser from being penalised for trying to transcribe multiple simultaneous speakers as one stream. Overlap windows are still important, but require a separate task contract.

### Track B — overlap robustness

Report separately on segments that overlap another speaker. Do not mix this score into Track A. Use the same crop policy and disclose that the crop contains competing speech. This is a stress test, not a direct substitute for speaker-attributed transcription.

### Track C — speaker-attributed ASR (future SOVEREIGN diarization system)

Only systems that emit speaker-attributed transcripts may be compared using the benchmark's speaker-aware metrics:

- cpWER (concatenated minimum-permutation WER);
- WDER (word diarization error rate);
- DER (diarization error rate), with the paper's exact collar/overlap policy.

For faithful comparison to the published baseline table, reproduce the paper's exact scoring implementation and settings. Do not claim that ordinary ASR WER is comparable to cpWER/WDER/DER.

## 6. Independence and sampling

- The 1,164 sample rows come from 590 source recordings. Some recordings contribute several rows; 47 recordings contribute more than one clip, and one contributes 21.
- Treat `recording_id` as the statistical cluster. Never bootstrap individual rows independently.
- Use paired recording-cluster bootstrap intervals when comparing two systems.
- For the official release evaluation, use all eligible samples rather than repeatedly experimenting on a convenient subset.
- For schema and code smoke tests, use synthetic fixtures. Do not use a subset of this public test to tune model choices.
- The helper `experiments/indic_diarbench_contract.py` implements language resolution, segment validation, overlap classification, padded crop bounds, deterministic recording-level sampling for non-scoring smoke tests, and privacy-safe metric rows.

## 7. Comparators and fairness

Run only models whose language support and output contract are verified. The initial matrix should include:

- SOVEREIGN frozen candidate, once selected;
- official IndicConformer 600M NeMo or equivalent pinned official export;
- official SraVaani 1.5, subject to account-holder access conditions;
- Indic-Transcribe Core/Flex, subject to licence and access review;
- Pravega as an established streaming baseline;
- authorised Saaras V4 and Google transcription APIs where permitted.

For each model, record exact checkpoint/API version, decoding mode, language hinting, normalization, sample denominator, hardware and latency. Automatic language identification and known-language prompting are distinct conditions and must be reported separately.

The dataset card reports publisher baselines including Sarvam DER 16.0%, cpWER 38.8%, WDER 33.1%, and several API/model baselines. These are published reference figures, not a SOVEREIGN result; compare only after confirming the exact paper implementation and evaluation conditions.

## 8. Required outputs

A privacy-preserving summary may contain:

- dataset ID, immutable revision, licence attribution and split name;
- checkpoint/API revision and inference settings;
- per-language and per-condition counts;
- macro/micro WER and CER for Track A;
- overlap-only metrics for Track B;
- cpWER/WDER/DER only for compatible speaker-attributed systems;
- paired recording-cluster bootstrap intervals;
- p50/p90 latency, RTF, model size and peak RAM.

Prediction artifacts may contain opaque sample hashes, language, condition, error counts and latency. Do not retain raw audio, references, hypotheses, raw speaker IDs or demographics.

## 9. Promotion rule

Indic DiarBench is one of the final release gates, not the entire definition of "best". Passing it does not establish performance on every accent, every district or every conversational setting. A release candidate must also pass the separately maintained language-balanced training/dev programme and all other declared SOVEREIGN gates.

## 10. SOVEREIGN evaluator implementation status

The metadata-only preflight passed before the evaluator was started:
- [Preflight workflow run 52566974313](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52566974313), artifact `18163564528`.
- All 22 language configurations were found and all expose only the locked `test` split.
- The four target-language Parquet footers confirm 27 Assamese, 104 Bengali, 94 Hindi and 48 Odia clips (273 total) across four files and 32 row groups. No row batches, audio payloads or transcript values were read.

Implementation files:
- Shared contract: `experiments/indic_diarbench_contract.py`.
- Frozen evaluator: `experiments/indic_diarbench_evaluator.py`.
- Synthetic tests: `experiments/test_indic_diarbench_evaluator.py`.
- Synthetic-only CI: `.github/workflows/sovereign-indic-diarbench-evaluator-tests.yml`.
- Separate synthetic-silence model-cache preflight: `.github/workflows/sovereign-indic-diarbench-model-preflight.yml`.
- Manual-only locked evaluation: `.github/workflows/sovereign-indic-diarbench-locked-evaluation.yml`.

The evaluator is designed for two distinct ASR-only tracks:
- **Track A:** cross-speaker non-overlapping turns, fixed 150 ms context padding, primary WER/CER.
- **Track B:** turns overlapping another speaker, same crop policy, reported only as a stress test and never pooled with Track A.
- Each turn is cropped from the original 16 kHz mono timeline after decode/downmix/resampling. Model comparisons assert identical crop keys and waveform hashes. Paired bootstrap resamples complete `recording_id` clusters within language.
- To bound RAM, each crop is written to a temporary float32 spool on local disk and loaded one crop at a time for inference. The spool is removed in `finally` cleanup and never uploaded.
- The only implemented first-pass model matrix is Pravega v1 beam+LM and the third-party public IndicConformer-600M INT8 ONNX export in CTC/RNNT modes. Do not describe this as the official NeMo checkpoint or as a complete reproduction of the publisher comparator table.
- The model-cache preflight uses synthetic silence only and pins the dataset/model revisions, source commit and evaluator-script SHA. The actual evaluation requires that manifest and runs model loading offline. The passed manifest is from [run 52575295100](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52575295100), artifact `18168230772`; every ONNX inference session is CPU-only and the manifest confirms the publisher TEST split was not read.
- The only evaluation artifact is the aggregate `summary.json`; it does not export row-level predictions, audio, text, sample IDs, recording IDs or speaker IDs.

**Current status:** synthetic-only evaluator CI passed in [run 52575114432](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52575114432): 20 tests, including Unicode grapheme-CER, disk-spool and recording-bootstrap fixtures; compilation and the no-network/no-dataset guard also passed. The CPU-only synthetic-silence model-cache preflight passed in [run 52575295100](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52575295100), artifact `18168230772`. PyTorch `2.6.0+cpu` was used; all 27 active ONNX sessions used only `CPUExecutionProvider`; peak RSS was 2,812.71 MB. IndicConformer loaded in 8.98 s. The one-second synthetic silence inference means were 0.212 s CTC, 0.219 s RNNT and 0.414 s Pravega beam. These are model-readiness timings, not ASR accuracy or representative speech latency. The manifest records zero publisher dataset rows/audio/transcripts during the model-cache preflight only. A later one-time locked attempt, [run #52688505338](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52688505338), streamed a publisher TEST row and stopped at annotation validation with an invalid segment time interval, before audio decoding, ASR inference or metrics. The TEST split has therefore been opened; the one-time attempt is consumed and must not be rerun or used for training, pseudo-labelling, tuning, route selection or candidate selection. See the outcome in Section 12.

## Sources

- Dataset card and schema: https://huggingface.co/datasets/sarvamai/indic-diarbench
- Pinned revision: https://huggingface.co/datasets/sarvamai/indic-diarbench/tree/2edac741ebf5aa3b669dfef9a584ddb344d210e4
- Paper: https://arxiv.org/abs/2607.23808


## 11. TinyASR frozen-candidate addendum (30 December 2026)

TinyASR INT4 has been added as a fourth, evaluation-only ASR candidate. Its model snapshot is pinned to `TelegramMessenger/TinyASR@0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`; its native C API runtime is pinned to `dkaraush/tinyasr@c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, API v10. The Assamese/Bengali/Odia Zapformer pack and Hindi Zipformer pack remain separate.

Before any publisher TEST row is read, the workflow compiles the pinned runtime, downloads the exact two packs and Silero VAD, verifies asset SHA-256/byte manifests, and smoke-tests every target language using synthetic silence only. The preflight manifest also fingerprints the native library, Python binding, C bridge, asset manifest and evaluator script. The locked evaluator requires an exact match before it opens the test split.

TinyASR runs with explicit language selection, full-context file mode and beam 4 on the same turn crops as Pravega and IndicConformer. It is scored independently on Track A and Track B. The output remains aggregate-only; no audio, transcript, hypothesis, speaker ID, sample ID or recording ID is exported. The test does not measure TinyASR streaming or automatic language identification, and it does not measure diarization, cpWER, WDER or DER.

The TinyASR synthetic-only evaluator regression passed in [run 52687718102](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52687718102). The one-time locked run is enabled only by a push commit whose exact message is `RUN SOVEREIGN TINYASR INDIC DIARBENCH LOCKED EVALUATION`, or by the manual `RUN_ONCE` control. At the time of this preflight (before the one-time attempt recorded in Section 12), the locked test had not yet been opened. After the attempt, the test is no longer available for candidate development; preserve the failure state and do not rerun it. The dataset is public, so this remains SOVEREIGN-held-out rather than globally secret evaluation evidence.


## 12. One-time TinyASR locked-run outcome (30 December 2026)

[Run 52688505338](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52688505338) passed CPU setup, native TinyASR build, model-pack checksums and the synthetic model preflight. The verified manifest recorded zero test rows/audio/transcripts during preflight. The locked evaluation then began reading the publisher TEST stream and stopped in annotation validation with an invalid segment time interval, before audio decoding, model inference or metric generation. The only uploaded artifact is [the preflight manifest](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52688505338/artifacts/18215410731); it contains runtime/model fingerprints and synthetic smoke timings, no test metrics.

The TEST split has been opened, so this failed attempt remains recorded. It is not retried for this candidate and is not used for training, pseudo-labelling, threshold tuning, language routing or model selection. The failure says nothing about TinyASR accuracy. Future development must use a separate dataset/split and any new locked evaluation must identify a distinct candidate/version.
