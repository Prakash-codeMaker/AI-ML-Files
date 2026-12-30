# SOVEREIGN — Common Voice 28 Hindi speaker-disjoint DEV protocol

**Date:** 30 December 2026  
**Status:** Preparation and Hindi-only benchmark runner implemented; 12 synthetic tests and the no-download/no-TEST CI guard passed in [run 52693526740](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52693526740). The corpus has not been downloaded or evaluated.  
**Dataset:** Mozilla Common Voice Scripted Speech 28.0 — Hindi  
**Dataset ID:** `cmxnvf0jj00a107o0f9rcrwis`  
**Revision:** `cv-corpus-28.0-2026-12-04`  
**License:** CC0-1.0

## Why this is the Hindi development corpus

Mozilla Data Collective's current Hindi release page lists 19,118 clips, 26.84 hours total, 491 contributors, and a publisher DEV partition. The validated subset is 10,923 clips; the published modelling buckets list 4,907 TRAIN, 2,622 DEV and 3,317 TEST clips. The archive is approximately 548.66 MB.

This provides a much larger Hindi speaker-grouped read-speech development source than the 30-clip-per-language FLEURS comparison. It is not conversational speech and must not be described as such. The goal is to diagnose the Hindi WER/CER gap on hundreds or thousands of speaker-held-out clips, not to claim conversational robustness.

## Terms and access

The dataset is CC0-1.0, with additional restrictions:
- Do not attempt to determine the identity of any contributor.
- Do not clone or imitate a speaker's voice.
- Do not re-host, re-share or redistribute the source dataset.

The release is distributed exclusively through Mozilla Data Collective. Account holders must review and accept the dataset terms and use their own Data Collective API credential. The download helper reads `MDC_API_KEY` from the local environment only; never paste it into ChatGPT, place it in a code file, expose it in logs, or commit it to GitHub.

Official archive:
`common-voice-scripted-speech-28-0-hindi-78b1a6d8.tar.gz`

Download using the official SDK:
```bash
python -m pip install "datacollective>=0.2.0"
# After reviewing and accepting the Hindi dataset terms on Mozilla Data Collective,
# set MDC_API_KEY in your local shell without writing it into the repository.
python experiments/download_common_voice28_hindi.py --out-dir /data/mcd
```

The account holder must complete the terms acceptance on Mozilla Data Collective before the download. The official SDK uses the API credentials; this repository does not scrape the site or bypass its access control.

## Speaker-disjoint preparation

`experiments/prepare_common_voice28_hindi.py` calls the shared, tested Common Voice 28 preparation helper. It reads only:
- `train.tsv`;
- `dev.tsv`;
- `other.tsv`.

It never opens `test.tsv`, the TEST split, or any held-out test manifest.

For partitioning, the release's opaque `client_id` values are used only as grouping keys and immediately converted with HMAC-SHA256. This is a privacy-preserving split key, not an attempt to identify a contributor. Raw client IDs are never written to the manifest. Publisher DEV speakers remain held out; a deterministic additional 10% of remaining publisher-TRAIN speaker groups is reserved for DEV. Clips from held-out speakers are excluded from TRAIN, including unlabelled `other.tsv` clips. All DEV items require validated transcripts. The output contains TRAIN/DEV only.

Use a private random HMAC key (at least 32 bytes) in an environment variable. Do not save it in the repo:
```bash
# Generate/store your own private key in your shell's secret manager.
# Example environment variable name only; do not replace it with a literal in a script.
export SOVEREIGN_SPEAKER_HMAC_KEY="$(openssl rand -hex 32)"
python experiments/prepare_common_voice28_hindi.py \
  --corpus-root /data/mcd/common-voice-scripted-speech-28-0-hindi-78b1a6d8 \
  --out-dir /data/sovereign-cv28-hindi \
  --dev-percent 10 \
  --seed 20261230
```

The tool writes:
- `canonical_manifest.jsonl`: local TRAIN/DEV audio and transcript manifest with opaque HMAC speaker keys;
- `inventory.json`: counts, filters and zero-overlap confirmation.

Keep both local. Do not upload the manifest, raw audio, transcripts, speaker keys or HMAC key to GitHub.

## Local CPU Python environment

Use a fresh WSL2 Ubuntu virtual environment so the benchmark uses the same CPU-only PyTorch family as CI:
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0"
python -m pip install \
  "numpy>=2" \
  "soundfile>=0.13.1" \
  "datasets>=3.0,<5" \
  "transformers==5.27.1" \
  "accelerate>=1.2,<2" \
  "safetensors>=0.4,<1" \
  "huggingface_hub>=2.4,<3" \
  "sentencepiece>=0.2" \
  "lhotse>=1.30,<2" \
  "onnxruntime>=1.20,<2" \
  "regex>=2023.0.0"
```

## Pinned local TinyASR runtime

Build the pinned CPU native bridge and download the same immutable weights used by FLEURS:
```bash
bash experiments/setup_tinyasr_cpu_local.sh /data/sovereign-tinyasr
```

This requires Git, Rustup/Cargo, a C compiler, curl, gzip, FFmpeg and Python 3. On Windows, run it inside WSL2 Ubuntu. In WSL2, install the native tools with `sudo apt-get update && sudo apt-get install -y build-essential git curl gzip ffmpeg` before installing Rustup. It produces:
- `/data/sovereign-tinyasr/libsovereign_tinyasr.so`;
- `/data/sovereign-tinyasr/models/` with both pack groups, Silero VAD and `asset_checksums.json`.

The setup script pins the native runtime and weight revisions, verifies the upstream Apache-2.0 runtime declaration, downloads only from the immutable model snapshot, and writes a local checksum manifest. Do not commit the resulting shared library or model files.

## Hindi-only matched evaluation

`experiments/run_common_voice28_hindi_dev.py`:
- reads the canonical TRAIN/DEV manifest and verifies zero speaker and audio-hash leakage;
- evaluates only DEV;
- verifies the audio SHA-256, decodes each clip using FFmpeg to mono float32/16 kHz, and writes a temporary local audio spool which is deleted after evaluation;
- compares SOVEREIGN Pravega beam+LM, IndicConformer INT8 CTC and TinyASR INT4 on exactly the same Hindi clips;
- reports WER and grapheme-cluster CER (Unicode regex `\\X`), latency, RTF and Hindi Unicode error classes;
- computes paired speaker-HMAC-cluster bootstrap intervals;
- writes only aggregate `summary.json` — no sample identifiers, HMACs, audio, references or hypotheses.

The FLEURS comparison above used the earlier code-point CER implementation; the new Hindi DEV runner uses Unicode extended grapheme clusters, so do not compare its CER number directly with the FLEURS CER. WER remains comparable under the shared normalization.\n\nThe current default TinyASR route is the pinned Hindi Zipformer pack from the existing SOVEREIGN FLEURS workflow. The runner uses explicit Hindi language code `hi`, full-context file mode and beam 4. It does not evaluate streaming or automatic language identification.

Example:
```bash
python experiments/run_common_voice28_hindi_dev.py \
  --manifest /data/sovereign-cv28-hindi/canonical_manifest.jsonl \
  --corpus-root /data/mcd/common-voice-scripted-speech-28-0-hindi-78b1a6d8 \
  --library /data/sovereign-tinyasr/libsovereign_tinyasr.so \
  --models-dir /data/sovereign-tinyasr/models \
  --out-dir /data/sovereign-cv28-hindi/results \
  --threads 4 \
  --bootstrap-replicates 2000
```

The source archive, canonical manifest, audio spool and per-clip in-memory results remain local. Only aggregate output is suitable for publication.

## FLEURS evidence motivating this track

Corrected matched FLEURS DEV run [52687298447](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52687298447) completed successfully on 120 clips (30 per language). TinyASR INT4 achieved 17.53% four-language macro WER versus 19.47% for IndicConformer CTC and 20.75% for Pravega beam. Its macro improvement over Pravega was +3.22 pp with a paired sentence-group 95% interval of [+0.87, +5.17] pp.

Hindi is the exception and remains the focus:
- TinyASR: WER 14.67%, existing FLEURS code-point CER 9.92%;
- IndicConformer CTC: WER 14.04%, existing FLEURS code-point CER 6.25%;
- Pravega beam: WER 15.93%, existing FLEURS code-point CER 7.40%.

The TinyASR Hindi error profile on those 30 FLEURS clips contains 98 grapheme deletions, including 28 dependent-vowel-sign and 31 Devanagari-letter deletions. This is only a diagnostic signal on a small read-speech sample; it does not establish a tokenizer defect. The new Common Voice DEV run recalculates CER consistently over extended grapheme clusters.

The earlier DiarBench locked run [52688505338](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52688505338) stopped during annotation validation before ASR inference. That public TEST split is consumed for this candidate and is not reused. Common Voice DEV is a separate development source.

## CI boundary

Synthetic tests run on ordinary GitHub-hosted CPU runners without fetching the corpus or loading speech models. No Common Voice archive, API key, speaker key, transcript, audio or prediction is placed in GitHub Actions. The real DEV benchmark is launched locally after the account holder downloads the release and accepts its terms.

## Sources

- [Official Common Voice 28 Hindi dataset page](https://mozilladatacollective.com/datasets/cmxnvf0jj00a107o0f9rcrwis)
- [Common Voice dataset access and CC0 policy](https://common-voice.github.io/common-voice-docs/en/datasets/)
- [Mozilla Data Collective API documentation](https://mozilladatacollective.com/api-reference/docs)
- [Mozilla Data Collective Python SDK](https://mozilla-data-collective.github.io/datacollective-python/)


## Synthetic validation record

The synthetic CI run [52693526740](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52693526740) passed:
- Existing Common Voice speaker-disjoint preparation tests.
- Hindi manifest pin, audio-path and speaker-overlap checks.
- Explicit rejection of TEST rows and raw contributor/demographic fields.
- Unicode grapheme-CER fixture, FFmpeg decoder fixture and deterministic paired speaker-bootstrap fixture.
- Static guard confirming that the CI path does not download Common Voice or open a TEST split.

No real Common Voice corpus file, MCD API credential, TinyASR model, speaker identifier or transcript was accessed by this CI run.
