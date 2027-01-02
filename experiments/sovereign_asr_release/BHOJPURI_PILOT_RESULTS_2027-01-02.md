# SOVEREIGN Bhojpuri pilot — corrected alignment and provisional split

**Date:** 2027-01-02  
**Status:** corrected chunk-aligned data exported and verified; speaker-disjoint split is provisional.  
**Official AI4Bharat `itdb` PASS attestation:** not run — the toolkit requires the gated Core tokenizer before any pipeline stage can execute.

## Critical correction: chunk-aligned transcripts

`Rural_Women_ASR_v2` has chunk-level `text` associated with each `audio_path` item, while `verbatim` and `normalized` describe recording-level transcripts. The earlier 500-row trial paired recording-level `verbatim` with chunk audio and is **not valid for ASR training**. Do not train on or cite that earlier trial.

The corrected exporter defaults to `text`, refuses recording-level fields, checks the real WAV duration against `audio_chunk_duration`, and preserves `speaker_id` plus a metadata sidecar. See the [exporter](prepare_rural_bhojpuri.py) and [preparation guide](BHOJPURI_DATA_PREPARATION.md).

## Corrected sample inventory

| Metric | Verified value |
|---|---:|
| Chunk-aligned utterances | 500 |
| Rejected rows | 1 |
| Unique speakers | 214 |
| Audio duration | 1.1989 hours |
| Mean / median chunk duration | 8.632 s / 7.6465 s |
| Min / max duration | 0.352 s / 24.448 s |
| WAV rate / channels | 44.1 kHz / mono |
| Valid WAV files | 500 / 500 |
| WAV hash checks | 500 / 500 |
| WAV vs chunk-duration metadata checks | 500 / 500 |

The shuffle seed is `20270102`. District coverage: Bhadohi 125, Bhojpur 131, Buxar 66, Jaunpur 52, Mirzapur 126. Scenario mix: 440 extempore and 60 read.

## Provisional speaker-disjoint 80/10/10 split

The separate local split was generated deterministically from speaker IDs, with the seed above. It is deliberately marked provisional and does not claim equivalence to AI4Bharat's full BackHalf (deduplication, QA, registry, packing and attestation).

| Split | Clips | Speakers | Audio hours |
|---|---:|---:|---:|
| Train | 400 | 165 | 0.9653 |
| Dev | 51 | 22 | 0.1167 |
| Test | 49 | 27 | 0.1168 |
| **Total** | **500** | **214** | **1.1988** |

Independent archive verification confirms:
- zero speaker overlap between train/dev/test;
- all 500 source IDs appear exactly once across the three manifests;
- all split audio paths resolve to one of the 500 WAV files in the package;
- no long exact transcript duplicate-review case was identified across the splits at the current preflight threshold.

## Text-quality review required before fine-tuning

The exporter preserves source text rather than rewriting it. Preflight found:
- 165/500 rows contain markup tags (299 tag occurrences), including persistent-noise and breathing markers;
- 145/500 rows contain Latin-script fragments after tag spans are excluded;
- 2 rows contain digits.

Do not blindly strip tags, rewrite mixed-script words or spell out digits automatically. Review these cases with qualified Bhojpuri annotators and record any approved target edits. The Core normalizer may quarantine some rows, including those with tokenizer unknowns or unsupported control characters. Keep the test split untouched during such review and all model selection.

## What is and is not certified

### Verified
- GitHub Actions [corrected export run 53256895622](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53256895622) completed successfully and uploaded the corrected 500-example artifact.
- CPU CI [run 53257063676](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53257063676) passed the exporter, Core-evaluator and speaker-split unit tests.
- Local archive verification checked all 500 WAV files, hashes, split IDs and disjoint speaker groups.

### Not run
- The official `itdb` recipe and `gate_attestation.json` were not run. AI4Bharat's current runner calls `verify_tokenizer_dir` before any stage and requires the locked Core tokenizer files. Those files are supplied by the gated Core checkpoint. Without them, the official pipeline exits before ingest; an independent split is not an official PASS.
- No Indic-Transcribe Core base inference, fine-tuning, adapter training or Saaras v4 comparison was performed.
- No paid GPU or ASR API call was made.

Model access is gated at https://huggingface.co/bodhan-ai/indic-transcribe-core. After the operator accepts the model terms and makes the locked tokenizer available, run the official upstream Linux/Python 3.12 preparation path, inspect all QA/quarantine findings, and only use the official attestation when it genuinely reports PASS. Core inference and training still require suitable NVIDIA GPU hardware under the upstream toolkit.

## Artifact and source references

- [Corrected pilot workflow](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53256895622)
- [Successful CPU CI](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53257063676)
- [Corrected exporter](prepare_rural_bhojpuri.py)
- [Provisional splitter](split_bhojpuri_by_speaker.py)
- [Preparation guide](BHOJPURI_DATA_PREPARATION.md)
- AI4Bharat dataset: https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2
- Official fine-tuning/data toolkit: https://github.com/AI4Bharat/indic-transcribe-core-finetune
- Core model card: https://huggingface.co/bodhan-ai/indic-transcribe-core

**Claim boundary:** this is a corrected data-preparation pilot with a locally verified, provisional speaker-disjoint split. It is not a trained model, not an official tokenizer-aware ITDB PASS, and not evidence that SOVEREIGN ASR outperforms Saaras v4.
