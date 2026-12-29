# SOVEREIGN — Humyn multi-speaker natural conversational benchmark protocol

**Date:** 29 December 2026  
**Status:** Three-language run being retried after correcting dataset coverage.  
**Dataset:** `humyn-labs/Indic-High-Fidelity-MultiSpeaker-ASR`  
**Pinned revision:** `2e4879d569bd57f675c227a41fecf4a2e56f467c`

## 1. Dataset provenance and verified coverage

The public dataset card declares CC BY 4.0, native conversational speech, dual-speaker interactions, speaker-labelled segment transcripts with timestamps, 16 kHz mono WAV and 37 source-recording rows. It advertises these languages in its tags: Assamese (`as`), Bengali (`bn`), Hindi (`hi`), Gujarati, Kannada, Malayalam, Marathi, Telugu, Tamil, Punjabi, Bhojpuri and more.

The dataset's declared language tags include **Assamese, Bengali and Hindi but do not include Odia (`or`)**. The first four-language workflow attempt completed corpus iteration and failed before ASR inference because it found zero usable Odia source recordings. No model scores or audio artifacts were produced. This failure is retained as a coverage finding, not hidden.

**This benchmark therefore covers Assamese, Bengali and Hindi only.** It is a separate natural-speech evaluation track and does not replace the four-language FLEURS benchmark, the Odia specialist evaluation or future Odia conversational data collection.

Source: https://huggingface.co/datasets/humyn-labs/Indic-High-Fidelity-MultiSpeaker-ASR

## 2. Dataset schema

Pinned release schema used by the loader:
- `language`: language name/code;
- `file_name`: source recording identifier;
- `audio`: 16 kHz mono source WAV;
- `transcript_json`: segment-level `start`, `end`, `speaker`, `text`.

The loader accepts numeric-second and HH:MM:SS timestamps, cuts segments from the source audio, keeps utterances between 0.6 and 25 seconds, rejects missing text/speaker/timestamps and invalid audio, and uses only the two local speaker labels for within-recording balancing. Speaker labels are not assumed globally unique across recordings.

## 3. Selection and uncertainty

This release exposes a single `train` split, not publisher-held-out train/dev/test partitions. The SOVEREIGN run is therefore a **diagnostic cross-model evaluation only**; it is not a final generalization test and no segment is used for training.

Selection procedure:
1. Stream the pinned dataset revision.
2. Retain Assamese, Bengali and Hindi source recordings only.
3. Require at least two distinct source recordings per target language.
4. Parse segment-level transcripts and extract mono float32 audio at 16 kHz.
5. Within each recording, shuffle each local speaker's segments and interleave the two speakers.
6. Round-robin across distinct recordings to select the same number of clips per language.
7. Require both local speakers to remain represented in every sampled recording.
8. Keep recording IDs as SHA-256 pseudonyms in diagnostics and use them as bootstrap clusters.
9. Never export source audio, raw transcript references, model hypotheses or speaker metadata into the metrics artifact.

The confidence intervals resample **whole recordings within language**, not individual utterances. Local speakers are nested within recordings. With only a few source recordings per language, intervals may be coarse; results remain descriptive. This is not a speaker-disjoint final test because the dataset lacks a separately held-out publisher test split.

## 4. Models and runtime

Three CPU-only systems are compared on identical selected segments:
- Pravega beam+LM;
- IndicConformer-600M public INT8 ONNX CTC;
- IndicConformer-600M public INT8 ONNX RNNT.

The IndicConformer encoder is dynamic INT8, decoder heads FP32; only ONNX Runtime CPUExecutionProvider is used. The same transcription normalization and scoring path is used for strict WER/CER. This is a separate track from FLEURS read speech.

## 5. Reproduction

Default pilot: 20 segments per language, four CPU threads, 5,000 recording-cluster bootstrap replicates.

```bash
python experiments/run_humyn_multispeaker_natural_benchmark.py \
  --out-dir /tmp/sovereign-humyn-natural \
  --clips-per-language 20 \
  --seed 20261229 \
  --threads 4 \
  --bootstrap-replicates 5000
```

The runner requires the pinned CPU model assets and optional benchmark dependencies described in the repository's IndicConformer setup instructions.

## 6. License and privacy

Dataset licence: CC BY 4.0. Preserve dataset attribution in derivative research, publications and releases. No source audio, raw transcript, ASR hypothesis, local speaker label or demographics are uploaded to GitHub. The workflow artifact contains only aggregate and per-clip numerical metrics plus recording-group pseudonyms.

This evaluation-only use must not be repurposed for SOVEREIGN training without a separate training-data provenance review and license/consent assessment.

## 7. Acceptance and limitations

- Do not publish a three-language macro as a four-language SOVEREIGN score.
- Do not pool results with FLEURS read-speech WER/CER.
- Report per-language metrics, macro/micro WER/CER, latency/RTF and recording-cluster intervals.
- Do not fit a router on the same clips used to evaluate it.
- Treat a result from one dataset with a small number of recordings as exploratory only.
- Build a larger multi-recording/multi-speaker collection with explicit regional, accent, noise, disfluency and word-level code-switch annotations before any production claim.

## 8. Sampler hardening update

The production sampler now:
- excludes any recording that does not contain at least two distinct local speakers and at least two eligible segments;
- chooses no more than `floor(clips_per_language / 2)` recording clusters;
- selects enough eligible recording capacity to meet the requested per-language count;
- round-robins over recordings while preserving the within-recording speaker-interleaved order;
- requires at least two selected recordings per language and at least two speaker turns from every selected recording.

This avoids a small sample accidentally dropping one of the two speakers or allowing a single long recording to dominate the language sample. The metrics report both the total number of eligible recordings and the number actually selected. The macro-WER/CER fields are explicitly named as three-language natural-track macros; the common FLEURS four-language macro is not reused.

## 9. Execution history (29 December 2026)

- First workflow attempt [52526282888](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52526282888) iterated the pinned release and stopped before model inference because no usable Odia source recordings existed. The release tags and row scan support Assamese, Bengali and Hindi only for this track; no metrics artifact was created.
- The subsequent three-language run [52527241826](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527241826) used the corrected target-language declaration but preceded the stricter two-speaker recording eligibility sampler. Any result from it is retained as preliminary only.
- The strict-sampler retry [52527909740](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527909740) uses three target languages, 20 clips each, at least two independent two-speaker source recordings per language, and 5,000 recording-group bootstrap replicates. It is the run to use for the current report; no metrics are claimed until its artifact completes and is inspected.
- The latest full regression suite [52527763686](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527763686) passed all 112 tests, including the three-language coverage and stricter two-speaker recording-selection cases.
