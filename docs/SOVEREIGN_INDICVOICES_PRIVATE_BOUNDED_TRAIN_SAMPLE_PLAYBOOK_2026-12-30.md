# SOVEREIGN — private bounded IndicVoices v1 TRAIN sample playbook

**Purpose:** prepare a small, local-only, clip-level human-gold sample from the official AI4Bharat IndicVoices v1 TRAIN archives, create a whole-speaker internal DEV holdout, and run the manifest integrity audit.

**This is a data-preparation/preflight workflow, not model training.** It does not request publisher VALID or TEST, does not launch a GPU, and does not upload audio, transcripts, row-level manifests, raw speaker identifiers, speaker HMACs or the HMAC key to GitHub.

## Scope and hard caps

The sample-preparer defaults to:

| Control | Default |
|---|---:|
| Source archives | v1 TRAIN only: Assamese, Bengali, Hindi, Odia |
| Compressed bytes requested per language | 128 MiB |
| Compressed bytes requested total | 512 MiB |
| Keyed target speakers per language | 32 (target, not guaranteed) |
| Recordings retained per selected speaker | Up to 2 |
| Normalized transcript segments per language | Up to 1,500 by default; current expanded workflow allows 5,000 |
| Maximum duration per emitted clip | 60 seconds |
| Total extracted clip-audio output | 1 GiB by default; current expanded workflow allows 4 GiB |
| Uncompressed tar-member bytes scanned per language | 8 GiB |
| Maximum single source WAV member | 256 MiB |

The tool uses an HTTP byte-range request and then independently enforces the byte cap while reading. If the object store ignores the range request, the reader still consumes no more than the configured cap. Object ETag and Last-Modified values are checked against the pinned listing; a source metadata change is a hard stop for review.

The prefix is not a random sample of the complete corpus and is not a representative estimate of the full dataset. The selected speakers are HMAC-ranked only among speaker identities encountered in the bounded prefix. A target of 32 may not be reached, especially for a language with low speaker diversity near the start of the archive. Inspect the aggregate report and do not describe the prefix sample as full-corpus coverage.

The program pairs WAV/JSON recordings, takes the publisher's normalized segment text as human-labelled reference text, and crops PCM audio using the annotation's start/end boundaries. It rejects unsafe archive paths and non-regular members. It counts and skips per-segment invalid/non-finite timing values and missing normalized text, and records those counts in the aggregate report. It also skips overlong segments and segments whose end time exceeds the WAV duration; it never silently trims the annotation. Structural JSON errors, invalid WAV data and unsafe archive contents remain hard stops. A successful crop is individually hashed. The local manifest records source recording IDs so the downstream auditor can detect recording-level split leakage.

## Privacy and handling

The output directory is private and contains:
- `audio/`: extracted clip WAVs;
- `source_train_manifest.jsonl`: row-level data, including raw speaker IDs, transcript text, local clip paths and recording identifiers;
- `sample_report.json`: aggregate statistics only, without raw speaker IDs, transcripts or row-level audio paths.

Keep the complete output directory and `SOVEREIGN_SPEAKER_HMAC_KEY` on protected local storage. Do not attach them to a GitHub issue/PR, push them to any repository, upload them as CI artifacts, put them in a public notebook, or include the key in logs. The cleaned auditor manifest still contains transcripts and local paths, so it is also private. Only share an aggregate summary after checking it contains no identifiers or text.

## Prerequisites

- Python 3.10 or newer.
- Internet access to the official AI4Bharat object-store endpoints and sufficient local disk for the requested prefix and extracted clips.
- No GPU, PyTorch, torchaudio, Kaggle token or Hugging Face token is needed by this raw-archive sample-preparation command.
- Review the dataset card and current publisher terms before downloading or redistributing any data. The dataset card declares CC BY 4.0; retain required attribution and comply with the license: https://huggingface.co/datasets/ai4bharat/IndicVoices. See also the dataset paper: https://arxiv.org/abs/2403.01926. This playbook is not a legal review.

## Run locally (Linux/macOS shell)

Run from the repository root on the PR branch:

```bash
python -m venv .venv
source .venv/bin/activate

# Generate a fresh private key in the current shell. Do not print or commit it.
export SOVEREIGN_SPEAKER_HMAC_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"

# This is bounded to 128 MiB per language / 512 MiB total by default.
python experiments/prepare_indicvoices_train_sample.py \
  --output-dir ./private-data/indicvoices-v1-prefix

# Create a deterministic 10% speaker-grouped DEV set from TRAIN only.
python experiments/build_speaker_group_holdout.py \
  --input ./private-data/indicvoices-v1-prefix/source_train_manifest.jsonl \
  --output ./private-data/indicvoices-v1-prefix/train_dev_manifest.jsonl \
  --summary ./private-data/indicvoices-v1-prefix/split_summary.json \
  --dev-fraction 0.10

# Audit clip hashes, speaker groups, recordings, paths and language/split coverage.
python experiments/audit_indic_speech_manifest.py \
  --input ./private-data/indicvoices-v1-prefix/train_dev_manifest.jsonl \
  --output ./private-data/indicvoices-v1-prefix/manifest_audited.jsonl \
  --summary ./private-data/indicvoices-v1-prefix/audit_summary.json
```

## Run locally (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Generate a fresh private key in this shell; never echo it or commit it.
$env:SOVEREIGN_SPEAKER_HMAC_KEY = (python -c "import secrets; print(secrets.token_hex(32))")

python experiments/prepare_indicvoices_train_sample.py --output-dir .\private-data\indicvoices-v1-prefix

python experiments/build_speaker_group_holdout.py --input .\private-data\indicvoices-v1-prefix\source_train_manifest.jsonl --output .\private-data\indicvoices-v1-prefix\train_dev_manifest.jsonl --summary .\private-data\indicvoices-v1-prefix\split_summary.json --dev-fraction 0.10

python experiments/audit_indic_speech_manifest.py --input .\private-data\indicvoices-v1-prefix\train_dev_manifest.jsonl --output .\private-data\indicvoices-v1-prefix\manifest_audited.jsonl --summary .\private-data\indicvoices-v1-prefix\audit_summary.json
```

Use the exact same private HMAC key for the sample preparer, speaker-group holdout builder and manifest auditor. The tools use the key for stable pseudonymous speaker comparisons; they do not write it into the sample report or cleaned manifest. If the key is lost, a new key can be generated, but speaker HMAC values and split assignments will change. Do not use different keys between the three steps.

## Review the results

1. Confirm `sample_report.json` has `status: passed` and includes all four languages.
2. For each language, inspect `compressed_bytes_read`, `prefix_limit_reached`, `prefix_truncated_at_boundary`, `speaker_candidates_selected`, `speakers_with_usable_clips`, `gold_segments_emitted`, and all skip counters. The speaker count is an observed count, not a guarantee of representativeness.
3. Confirm each language has at least two speakers with usable clips. The holdout builder requires all four languages and at least two unique speakers in each.
4. Confirm `split_summary.json` assigns whole speakers and reports zero TRAIN/DEV speaker overlap.
5. Confirm `audit_summary.json` reports `status: passed`, zero TRAIN/DEV speaker overlap, zero recording overlap and zero duplicate clip hashes.
6. Keep the full row-level files private. Only aggregate counts can be considered for sharing, and they should receive a separate privacy check first.

The source revision field uses a SHA-1 fingerprint of the pinned source-object metadata manifest (`source-object-manifest-sha1`), not a Git commit or a cryptographic checksum of all archive contents. Per-clip WAV SHA-256 hashes are computed separately. This distinction is reflected in the auditor summary.

## Split and benchmark policy

The previous bounded-prefix comparison found speaker identities shared between sampled TRAIN and the complete publisher v1 VALID inventory for all four languages, despite zero exact WAV hash duplicates. Accordingly:
- Keep publisher VALID separate and label it as a publisher-validation comparison, not as speaker-independent DEV.
- Use the internal TRAIN-derived DEV split for speaker-independent model selection and promotion.
- Keep publisher TEST closed. This workflow does not access it.
- Do not mix publisher VALID or TEST rows into this TRAIN-derived manifest.

## Advanced per-language allocation and DEV readiness assessment

For deliberate language-weighted experiments, the sampler accepts per-language byte caps. Overrides may range from 8 to 6,144 MiB per language, while the aggregate `--max-total-mib` ceiling is 6,144 MiB. The current larger inventory workflow is configured as:

```bash
python experiments/prepare_indicvoices_train_sample.py \
  --output-dir ./private-data/indicvoices-expanded \
  --prefix-mib-by-language "assamese=256,bengali=256,hindi=256,odia=5120" \
  --max-total-mib 6144 \
  --target-speakers-per-language 128 \
  --max-recordings-per-speaker 4
```

The current workflow also sets `--max-segments-per-language 5000` and `--max-output-mib 4096`; the tool defaults remain 1,500 segments and 1 GiB of extracted clip audio when these flags are not passed. The per-language uncompressed tar-member scan guard is 8 GiB. These higher limits remain hard caps; do not increase them automatically if a run stops. Review source metadata, disk, time and the resulting aggregate inventory before changing the limits.

After creating the speaker holdout and running the integrity auditor, assess inventory readiness separately:

```bash
python experiments/assess_asr_dev_readiness.py \
  --audit-summary ./private-data/indicvoices-expanded/audit_summary.json \
  --output ./private-data/indicvoices-expanded/readiness_report.json
```

The current project policy has two tiers per language:

- **Pilot inventory:** at least 3 DEV speakers, 25 DEV clips and 0.05 DEV hours.
- **Model-promotion inventory:** at least 10 DEV speakers, 100 DEV clips and 0.5 DEV hours.

The report can therefore say that the integrity audit passed while the DEV inventory is still blocked. These are explicit project thresholds, not universal statistical guarantees, not proof of dialect/domain representativeness, and not a model WER/CER result.

## Stop conditions and next gate

Stop if pinned metadata changes, HTTP range validation fails, an archive member is unsafe or malformed, the output budget is exhausted before there are usable clips, a language has fewer than two usable speakers, or either split/audit step fails. Do not work around a stop by increasing limits without reviewing the source and the intended data scope first.

A passing sample is only a bounded data-preparation gate. It does not establish full-corpus coverage, hours sufficient for training, transcript quality beyond the source annotations, model accuracy, WER/CER improvement, licensing suitability for every downstream distribution, or a production-ready checkpoint. Only after a private manifest passes the split and audit gates should a separate training plan be considered. No training job is started by this playbook.
