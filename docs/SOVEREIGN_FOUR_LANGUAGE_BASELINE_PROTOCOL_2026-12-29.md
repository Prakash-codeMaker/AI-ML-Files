# SOVEREIGN four-language ASR baseline protocol v2

**Target languages:** Assamese, Bengali, Hindi and Odia  
**Evaluation boundary:** internal labelled DEV only; TEST inputs are rejected and never read by the benchmark runner.  
**Purpose:** compare recognizers on the exact same recordings and references before choosing a training backbone. This is a read-speech baseline, not evidence of conversational superiority.

## Integrated model adapters

`experiments/run_competitive_asr_benchmark.py` currently supports:

- `pravega_beam`: Pravega beam search plus language-model fusion, all four target languages.
- `pravega_greedy`: Pravega greedy decoding, all four target languages.
- `sravaani_int8`: Sherpa-ONNX INT8 conversion, Bengali and Hindi only. Assamese and Odia are marked unsupported; no missing language score is imputed.
- `omniasr_ctc_300m_v2`: `hf-audio/omniasr-ctc-300m-v2` at immutable revision `fb9c4942543c9f3dbfa09df7d448618dd47cd1b5`. Shared multilingual CTC inference across all four languages; no language hint is passed. Apache-2.0.

OmniASR's processor/model are imported lazily and loaded once for the full four-language pass. The first run downloads the pinned model snapshot unless `--offline` is supplied. Install its extra runtime dependencies with:

    python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
    python -m pip install -r experiments/requirements-competitive-asr.txt

Indic-Transcribe Core/Flex, IndicConformer, Qwen3-ASR, BuzzASR and commercial systems are not approximated by these adapters. They require separately reviewed adapters, exact model revisions, supported-language intersections and licence/access records before joining the common-audio matrix.

## Data source and partitioning

The first executable data path is Mozilla Common Voice Scripted Speech 28.0 for Assamese, Bengali, Hindi and Odia. The repository now includes:

- `sovereign_speech_lab/stage_common_voice_v28.py`: local MP3-to-WAV staging from each release's publisher `train.tsv` only.
- `experiments/prepare_common_voice28_benchmark.py`: converts only the new internal TRAIN and DEV manifests into benchmark inputs.
- `experiments/run_competitive_asr_benchmark.py`: scores the exact same DEV clips for every supported model.

The stager never opens publisher `dev.tsv`, `test.tsv`, `validated.tsv` or `other.tsv`. It partitions the publisher TRAIN pool by opaque `client_id` grouping key into internal 80/10/10 TRAIN/DEV/held-out TEST speaker groups. It writes only HMAC pseudonyms, not raw IDs. The same HMAC secret is used across all four locales to catch any repeated contributor token across languages. This is a dataset-token grouping safeguard, not an attempt to identify a person.

Before downloading, the account holder must personally review and accept the current Mozilla Data Collective release terms. The four 28.0 release pages identify CC0-1.0 but also prohibit speaker identification, voice cloning/imitating contributors, and dataset re-hosting/re-sharing:

- Assamese: https://mozilladatacollective.com/datasets/cmxnuhwcn006w07o0jhw371t0
- Bengali: https://mozilladatacollective.com/datasets/cmxnx10l300fv07o00x3agpve
- Hindi: https://mozilladatacollective.com/datasets/cmxnvf0jj00a107o0f9rcrwis
- Odia: https://mozilladatacollective.com/datasets/cmxnvg4oh00a707o0x782atby

The cards report highly uneven validated read-speech volumes, especially for Assamese and Odia. The scorecard must therefore publish per-language clip/speaker counts and cannot treat this four-language pilot as a balanced estimate of all Indian speech. It does not support claims about spontaneous, conversational, dialect-diverse or noisy speech.

The current MCD datasheets (release date 14 December 2026) list these publisher TRAIN split sizes and full archive sizes: Assamese 860 TRAIN clips / 2.87 validated hours / 161.98 MB archive; Bengali 18,927 / 49.31 hours / 24.86 GB; Hindi 4,907 / 15.33 hours / 548.66 MB; Odia 782 / 2.82 hours / 794.50 MB. These are release-card figures and must be rechecked against the downloaded manifest. The Bengali archive is disproportionately large because the release contains a very large unresolved/other pool; the stager processes only audio paths referenced by publisher `train.tsv`, but the compressed archive still needs to be downloaded and extracted locally.

### Local staging commands

Extract each personally downloaded release into a separate directory. Set one private HMAC secret (at least 32 bytes) in the environment; never put it in a command line, file, GitHub secret for these local scripts, or repository:

    export SOVEREIGN_SPEAKER_HMAC_KEY="<private-random-secret-of-at-least-32-bytes>"

Run only after personally reviewing and accepting the current four release conditions:

    python sovereign_speech_lab/stage_common_voice_v28.py \
      --language-root as=/data/cv28/as \
      --language-root bn=/data/cv28/bn \
      --language-root hi=/data/cv28/hi \
      --language-root or=/data/cv28/or \
      --output-root /data/sovereign-cv28 \
      --confirm-mcd-terms-reviewed

The stager requires `ffmpeg` and leaves all source and converted audio local. Default clip caps of zero mean all publisher-TRAIN rows are processed. An optional `--max-clips-per-language` is for a pipeline smoke test only, not for model claims. Do not use `--overwrite` without checking the entire existing output first.

Create the benchmark manifests (this reads only the internal TRAIN and DEV manifests and never opens internal `test.jsonl`):

    python experiments/prepare_common_voice28_benchmark.py \
      --staging-root /data/sovereign-cv28 \
      --output-dir /data/sovereign-cv28/benchmark-input

Then run the full DEV comparison:

    python experiments/run_competitive_asr_benchmark.py \
      --manifest /data/sovereign-cv28/benchmark-input/dev.jsonl \
      --train-speaker-manifest /data/sovereign-cv28/benchmark-input/train_speakers.jsonl \
      --audio-root /data/sovereign-cv28 \
      --out-dir /data/sovereign-cv28/results/full-four-language \
      --models pravega_beam pravega_greedy sravaani_int8 omniasr_ctc_300m_v2 \
      --threads 4

For a pipeline-only smoke run, add `--limit-per-language 8 --bootstrap-replicates 200`. The output marks this as `smoke_limited`; never cite it as model evidence. A full run uses all eligible DEV clips and 1,000 speaker-cluster bootstrap replicates by default. `--offline` prevents model downloads and requires all pinned model files to be cached.

## Benchmark input contract

The DEV JSONL has one row per recording:

    {
      "audio_sha256": "64 lowercase hex characters",
      "language": "assamese | bengali | hindi | odia",
      "audio_path": "/path/inside/audio-root/file.wav",
      "speaker_hmac": "64 lowercase hex characters",
      "transcript": "verified reference text",
      "license": "CC0-1.0",
      "license_source": "release metadata URL",
      "dataset_id": "language-specific Mozilla release ID",
      "dataset_revision": "cv-corpus-28.0-2026-12-04",
      "split": "dev"
    }

Dataset IDs differ by locale, but all rows must use the same corpus revision. All four languages must be present, with at least two DEV speaker clusters per language. The separate TRAIN-speaker manifest contains only:

    {"speaker_hmac":"<64-hex-HMAC>","split":"train"}

The runner verifies audio hashes, path containment, duplicate recordings, speaker separation, corpus revision and language coverage. It rejects TEST rows and requires that TRAIN speaker denylist to check DEV HMACs. It does not load TRAIN audio or TRAIN transcripts.

## Outputs and scoring

- `hypotheses.jsonl`: hypotheses keyed by audio hash, model/revision and language. It omits reference transcripts, speaker HMACs and source paths.
- `benchmark_summary.json`: per-language and aggregate scores, model coverage, revisions, paired deltas, bootstrap intervals and runtime metadata.
- `benchmark_report.md`: human-readable scorecard.

Text normalization is fixed: Unicode NFC, casefold, Unicode punctuation/symbols converted to spaces, and whitespace collapsed. No transliteration, stemming or language-specific rewriting is performed. WER uses whitespace tokens; CER uses normalized Unicode code points including spaces. Both micro and language-macro metrics are reported. Macro scores are null unless a model covers all four languages. Partial-coverage language macros are shown only as descriptive subsets and are not compared as a four-language result. OIWER is not reported because this input format contains one reference per clip; OIWER requires verified multi-reference variants. Latency and real-time factor are reported separately.

Paired bootstrap resamples DEV speaker clusters and uses the same draws across models. Full four-language confidence intervals are reported only for models covering all four languages on the same recordings. Partial models receive paired per-language point deltas on their exact shared clips. Confidence intervals describe DEV uncertainty only; they do not replace a locked independent held-out TEST evaluation.

## Scientific and legal boundaries

- Common Voice is read speech; it is not conversational evidence.
- The internal held-out TEST partition remains unused by conversion, benchmark scoring, teacher calibration or model selection.
- Do not upload audio, full manifests, references or HMAC keys to GitHub or workflow artifacts.
- Keep CC0 attribution and dataset restrictions in downstream model cards. Do not identify speakers, clone/imitate voices or re-host/re-share the dataset.
- The first run is baseline selection only. It does not establish that SOVEREIGN beats the frontier.
- IndicVoices remains the intended future natural-speech data candidate, but its gate/terms require separate account-holder review. No gated source is accessed by this protocol.


## Supplementary fast validation track — FLEURS

A separate CPU runner, `experiments/run_fleurs_validation_four_language.py`, samples 30 FLEURS **validation** clips per language (Assamese, Bengali, Hindi, Odia) using deterministic reservoir sampling at dataset revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. It compares Pravega beam+LM, SraVaani INT8 on Bengali/Hindi only, and OmniASR CTC-300M v2 on all four languages. All supported systems receive the exact same audio hashes within each language.

Run:

    python experiments/run_fleurs_validation_four_language.py \
      --out-dir runs/fleurs-validation-four-language \
      --models pravega_beam sravaani_int8 omniasr_ctc_300m_v2 \
      --sample-count-per-language 30 \
      --seed 20261229 \
      --threads 4 \
      --bootstrap-replicates 2000

This is a supplementary development smoke/benchmark track, not the primary speaker-safe data protocol. The converted FLEURS rows in this project do not expose reliable speaker IDs. Its paired bootstrap clusters by publisher sentence-group IDs, which are not speakers; report it as sentence-group uncertainty only. Do not describe it as speaker-disjoint. It is read speech and provides no conversational or noisy-speech evidence. The runner uses the publisher validation split only and never loads FLEURS TEST.

The manually reproducible GitHub Actions CPU workflow is `.github/workflows/sovereign-fleurs-validation-benchmark.yml`. It stores only JSON score summaries and per-clip metric counts; no audio, reference transcripts, model weights or raw predictions are uploaded as workflow artifacts. The workflow pins model/data revisions and defaults to 30 clips per language.
