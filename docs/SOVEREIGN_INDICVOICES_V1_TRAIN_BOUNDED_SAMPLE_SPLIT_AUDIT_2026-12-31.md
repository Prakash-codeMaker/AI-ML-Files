# SOVEREIGN — IndicVoices v1 bounded TRAIN sample, split and audit

**Run:** [GitHub Actions #52815980590](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52815980590)  
**Run time:** 31 December 2026, Asia/Kolkata (30 December 2026 UTC)  
**Status:** sample preparation, whole-speaker DEV split and integrity audit passed. The Odia DEV sample is too small for model selection.

## Scope

- Official AI4Bharat IndicVoices v1 TRAIN prefixes only: 128 MiB per language, 512 MiB total compressed cap.
- HTTP 206 range reads were verified for all four languages.
- Speakers were HMAC-ranked within the bounded prefixes; up to two source recordings were retained per selected speaker.
- Human-gold normalized transcript segments were cropped into PCM WAV clips. Out-of-bounds segments were skipped rather than silently trimmed.
- A deterministic 10% whole-speaker DEV holdout was generated from sampled TRAIN only.
- Publisher VALID and TEST were not requested or accessed. No model training was started.
- The runner uploaded only aggregate JSON summaries and attribution. Raw audio, transcripts, speaker IDs, row-level manifests and the HMAC key stayed in the temporary runner directory and were removed at job exit.

## Sample inventory

- Compressed source bytes read: 536,870,912 (512 MiB).
- Extracted clip audio: 218,319,814 bytes (208.2 MiB).
- Unique clip rows and SHA-256 hashes: 2,670 / 2,670.
- Distinct sampled speakers: 107.
- Unique source recordings: 124.
- TRAIN: 2,410 clips / 2.8886 hours.
- Internal DEV: 260 clips / 0.3149 hours.

| Language | Sample speakers | TRAIN clips | TRAIN hours | DEV speakers | DEV clips | DEV hours | Alignment skips |
|---|---:|---:|---:|---:|---:|---:|---:|
| Assamese | 32 | 583 | 0.6007 | 3 | 56 | 0.0621 | 0 |
| Bengali | 32 | 734 | 0.9287 | 3 | 90 | 0.1119 | 0 |
| Hindi | 32 | 871 | 1.1386 | 3 | 112 | 0.1380 | 1 |
| Odia | 11 | 222 | 0.2206 | 1 | 2 | 0.0029 | 2 |

The per-language prefixes ended at the configured byte cap. Incomplete WAV/JSON members at the final byte boundary were discarded rather than emitted. The observed incomplete-member counts at the boundary were Assamese 2, Bengali 42, Hindi 42 and Odia 1. These bounded-prefix counts are not full-corpus inventory estimates.

## Integrity results

The local manifest auditor returned `status: passed`:

- TRAIN/DEV speaker overlap: **0** in each language.
- TRAIN/DEV recording overlap: **0**.
- TRAIN/DEV source-path overlap: **0**.
- Duplicate clip SHA-256 hashes: **0**.
- All DEV references are human gold; no pseudo-labels were included.
- Publisher TEST access: false.
- Publisher VALID access: false.

The successful GitHub Actions run also passed the sample, split and audit status checks and the aggregate-only artifact boundary check.

## Decision and limitation

**The integrity audit passed, but this sample is not ready to serve as a four-language promotion benchmark.**

Odia yielded only 11 speakers from its bounded prefix. Its 10% DEV holdout contains **one speaker, two clips and about 10.4 seconds of audio**. This is insufficient for meaningful Odia model selection or a reliable WER estimate. The other DEV sets are also short: about 3.7 minutes for Assamese, 6.7 minutes for Bengali and 8.3 minutes for Hindi.

The first 128 MiB prefixes are not random samples of the complete archives and are not proven representative of the full language, dialect, speaker or recording-domain distribution. This run validates a reproducible real-data ingestion path and shows that whole-speaker, recording, path and duplicate checks can pass on a small bounded sample. It does **not** establish adequate training hours, dialect/domain coverage, transcript correctness, model accuracy or WER/CER improvement.

**Next data gate:** expand the Odia TRAIN inventory and build a substantially larger internal DEV set. Increase the other language DEV durations as well before any four-language model comparison. Keep publisher VALID as a separately labelled comparison because the prior prefix audit found cross-split speakers. Continue to keep publisher TEST closed.

## Reproducibility and attribution

- Dataset: IndicVoices v1, AI4Bharat.
- Publisher-declared license recorded by the workflow: CC BY 4.0.
- Dataset card: https://huggingface.co/datasets/ai4bharat/IndicVoices
- Paper: https://arxiv.org/abs/2403.01926
- Source revision fingerprint: `9db0fe926defd1e8fdbad2a51d20f40dc45355d4`, scheme `source-object-manifest-sha1`. This is a fingerprint of pinned source-object metadata, not a full archive checksum or Git commit.
- Aggregate workflow artifact: [sovereign-indicvoices-aggregate-audit-52815980590](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52815980590).

The aggregate artifact contains only `sample_report.json`, `split_summary.json`, `audit_summary.json` and `ATTRIBUTION.txt`. It does not contain raw clips, transcript strings, speaker IDs, HMACs or row-level manifests.
