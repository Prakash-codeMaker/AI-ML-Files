# SOVEREIGN four-language ASR baseline protocol v1

**Target languages:** Assamese, Bengali, Hindi and Odia  
**Evaluation boundary:** labelled DEV only; TEST is rejected.  
**Purpose:** compare existing recognizers on the exact same audio and references before choosing a training backbone. This protocol does not itself establish model superiority.

## Runner

experiments/run_competitive_asr_benchmark.py evaluates the currently integrated CPU baselines:

- pravega_beam: Pravega beam search plus language-model fusion, all four target languages.
- pravega_greedy: Pravega greedy decoding, all four target languages.
- sravaani_int8: Sherpa-ONNX INT8 conversion, Bengali and Hindi only. Assamese and Odia are marked unsupported; no missing language score is imputed.

Indic-Transcribe Core/Flex, IndicConformer, Qwen3-ASR, Omnilingual ASR and other challengers are not approximated by these adapters. They need a separately reviewed implementation, pinned checkpoint and licence/access record before being added to this matrix.

## Required local inputs

The labelled DEV JSONL must contain one JSON object per recording with these fields:

    {
      "audio_sha256": "64 lowercase hex characters",
      "language": "Assamese | Bengali | Hindi | Odia",
      "audio_path": "relative/path/to/audio.wav",
      "speaker_hmac": "64 lowercase hex characters",
      "transcript": "verified reference text",
      "license": "dataset licence identifier",
      "license_source": "URL or provenance record",
      "dataset_id": "immutable corpus identifier",
      "dataset_revision": "immutable release or commit identifier",
      "split": "dev"
    }

Every clip must be from one dataset revision, have a valid audio SHA-256, and resolve inside --audio-root. All four languages must be present, with at least two DEV speaker clusters per language. The runner checks DEV HMACs against a separate TRAIN-speaker JSONL containing only records like:

    {"speaker_hmac":"<64-hex-HMAC>","split":"train"}

Use the same secret HMAC key and canonical speaker-ID procedure for both manifests. Keep the key and raw speaker IDs local; never commit either manifest if it contains personal data or licensed references.

The TRAIN-speaker file is only a denylist for overlap checks. The benchmark runner does not load TRAIN audio or transcripts. It never accepts TEST rows or opens TEST audio.

## Run

    python experiments/run_competitive_asr_benchmark.py \
      --manifest /data/sov-dev.jsonl \
      --train-speaker-manifest /data/sov-train-speakers.jsonl \
      --audio-root /data/audio \
      --out-dir runs/indic-four-language-full \
      --models pravega_beam pravega_greedy sravaani_int8 \
      --threads 4

For a pipeline-only smoke check, add --limit-per-language 8 --bootstrap-replicates 200. The output marks this as smoke_limited; do not cite such a run as model evidence or use it for release decisions. A full run uses all eligible DEV clips and 1,000 paired speaker-cluster bootstrap replicates by default.

The first run downloads the pinned Pravega and SraVaani snapshots unless --offline is selected. CI downloads no model weights.

## Outputs and scoring

- hypotheses.jsonl: hypotheses keyed by audio hash, model/revision and language. It omits reference transcripts, speaker HMACs and source paths.
- benchmark_summary.json: per-language and aggregate scores, model coverage, model revisions, paired deltas, bootstrap intervals and runtime metadata.
- benchmark_report.md: human-readable scorecard.

Text normalization is fixed: Unicode NFC, casefold, Unicode punctuation/symbols converted to spaces, and whitespace collapsed. No transliteration, stemming or language-specific rewriting is performed. WER uses whitespace tokens; CER uses normalized Unicode code points including spaces. Both micro and language-macro metrics are reported. OIWER is not reported because this input format contains one reference per clip; OIWER requires a separately verified multi-reference variant protocol. Latency and real-time factor are reported separately.

Paired bootstrap resamples DEV speaker clusters and computes candidate-minus-baseline differences against Pravega beam+LM using the same speaker draws for each model. Confidence intervals describe DEV uncertainty only; they do not replace a locked independent TEST evaluation. The initial sweep is for baseline selection and does not establish the North Star win conditions.

## Data and licensing gate

Do not create this manifest from a gated or licensed corpus until the account holder has reviewed and accepted the current dataset terms. Pin the corpus revision, document consent and licence provenance, verify speaker metadata and permitted use, and confirm every recording may be evaluated and retained locally. IndicVoices remains the intended primary conversational-data candidate, but access and terms have not been accepted by this workflow. Do not infer a dataset licence from a model card.
