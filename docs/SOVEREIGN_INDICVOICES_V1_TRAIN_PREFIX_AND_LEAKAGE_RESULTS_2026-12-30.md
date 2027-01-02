# SOVEREIGN — IndicVoices v1 TRAIN prefix and speaker-leakage preflight

**Run date:** 30 December 2026  
**Dataset:** AI4Bharat IndicVoices  
**Scope:** Official v1 TRAIN byte prefixes for Assamese, Bengali, Hindi and Odia, compared against each complete corresponding v1 VALID archive  
**Status:** Bounded real-data pilot completed. Publisher VALID has speaker overlap with the sampled TRAIN speakers in all four languages. No model training or WER/CER evaluation was performed.

## Executive result

A standard GitHub-hosted Ubuntu runner streamed the official raw object store using HTTP byte ranges. It read no more than 64 MiB per target-language TRAIN archive (256 MiB total cap). It stopped after finding 32 distinct speakers where possible; Odia reached the 64 MiB cap first and yielded 11 distinct speakers.

The complete corresponding v1 VALID archives were re-downloaded and scanned for speaker identities and exact WAV hashes. All raw audio, transcripts, recording names, speaker IDs and HMAC values remained in the ephemeral process and were not uploaded.

### TRAIN prefix sample

| Language | Compressed TRAIN bytes read | Complete WAV/JSON pairs | Distinct TRAIN speakers sampled | Annotation segments | Sample WAVs decoded | Sample timing warnings |
|---|---:|---:|---:|---:|---:|---:|
| Assamese | 23,068,672 | 32 | 32 | 632 | 8/8 | 0 |
| Bengali | 31,457,280 | 32 | 32 | 700 | 8/8 | 0 |
| Hindi | 36,700,160 | 32 | 32 | 776 | 8/8 | 0 |
| Odia | 67,108,864 | 52 | 11 | 298 | 8/8 | 0 |
| **Total** | **158,334,976** | **148** | **107** | **2,406** | **32/32** | **0** |

Odia's byte-prefix cap was reached before the 32-speaker target. Its first 64 MiB contained 52 complete WAV/JSON pairs but only 11 distinct speakers. It must be sampled more broadly before treating that pilot as representative.

### Complete v1 VALID inventory used for the comparison

| Language | VALID recordings | VALID distinct speakers | VALID segments |
|---|---:|---:|---:|
| Assamese | 62 | 54 | 446 |
| Bengali | 104 | 91 | 547 |
| Hindi | 106 | 81 | 558 |
| Odia | 120 | 97 | 347 |
| **Total** | **392** | **323** | **1,898** |

All four VALID archives matched their pinned publisher metadata. Every WAV was hashed in the same run so selected TRAIN sample hashes could be checked for exact duplicates.

## Speaker leakage result — decision-critical

| Language | Sampled TRAIN speakers also present in VALID | Approx. share of sampled TRAIN speakers | Exact WAV hash duplicates |
|---|---:|---:|---:|
| Assamese | 1 / 32 | 3.13% | 0 |
| Bengali | 3 / 32 | 9.38% | 0 |
| Hindi | 9 / 32 | 28.13% | 0 |
| Odia | 1 / 11 | 9.09% | 0 |

The overlap counts are measured against the selected bounded TRAIN speaker sample and the complete matching v1 VALID speaker inventory. These results establish that **the publisher's v1 VALID split is not speaker-independent relative to at least this sampled portion of v1 TRAIN**.

The absence of exact WAV hashes across the sampled TRAIN clips and full VALID audio inventory is useful, but it does not remove speaker leakage. A person can contribute different recordings to both splits.

### Split policy

1. Do not use publisher VALID as the sole speaker-independent DEV set for model selection or promotion.
2. Preserve publisher VALID as a separately labelled publisher-validation comparison set; do not silently merge it into TRAIN or call it speaker-disjoint.
3. Construct an internal DEV split from authorised TRAIN recordings, grouping by speaker before assigning any clips. The same speaker must never appear in both internal TRAIN and DEV.
4. Assign every recording/crop from a speaker to the same side. The existing manifest auditor also checks source-recording HMACs, source audio paths and duplicate clip hashes.
5. Keep publisher TEST closed. No TEST object was requested or accessed by this run.

The repository now includes experiments/build_speaker_group_holdout.py. It deterministically ranks speaker HMACs using the private SOVEREIGN_SPEAKER_HMAC_KEY, assigns a configurable share of whole speakers to DEV, and leaves pseudo-label provenance untouched. Its default DEV target is 10% of unique speakers per language (with at least one DEV speaker and at least one TRAIN speaker). Use the same private key for the builder and experiments/audit_indic_speech_manifest.py. Never write that key or HMAC values into repository files or CI artifacts.

## Source archive size and boundedness

The full official v1 TRAIN archive objects have these publisher-listed compressed sizes:

| Language | Full v1 TRAIN archive size |
|---|---:|
| Assamese | 27,289,113,135 bytes |
| Bengali | 21,758,924,392 bytes |
| Hindi | 14,322,746,939 bytes |
| Odia | 20,351,920,609 bytes |
| **Total** | **83,722,705,075 bytes (about 77.97 GiB)** |

The run used HTTP 206 byte-range responses for TRAIN. The actual compressed bytes read were **158,334,976 bytes (151 MiB total)**, well below the 256 MiB total cap. The full TRAIN archive objects were not downloaded.

## What the run proves — and what it does not

It proves that:
- the official publisher object-store TRAIN endpoints support the bounded byte-range reads used in this run;
- the pinned TRAIN object metadata matches;
- the inspected training prefixes contain parseable WAV/JSON pairs and real speaker identifiers;
- the first eight sampled WAVs per language decode and their sampled annotations do not exceed the paired recording duration;
- the publisher v1 VALID speaker inventory overlaps selected v1 TRAIN speakers in every target language;
- the selected TRAIN sample has no exact WAV hash matches against the complete matching v1 VALID audio inventory.

It does not prove:
- global speaker overlap counts across all v1 TRAIN data or all archive versions;
- that the bounded prefix represents the full language/domain/dialect distribution;
- that publisher VALID is unusable for every purpose (it remains a separate comparison set, but is not speaker-independent in this sample);
- final transcript accuracy, WER/CER or any model-quality improvement;
- that the small sample is sufficient to train/promote SOVEREIGN Micro.

No training run, pseudo-labelling, publisher TEST access, or benchmark evaluation was performed.

## Privacy, retention and attribution

- Source TRAIN and VALID archives were held only on the ephemeral hosted runner and removed after the run.
- No audio, transcript text, raw speaker ID, recording name, HMAC value or key was uploaded.
- The artifact contains aggregate statistics and attribution only.
- Dataset: **IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages**.
- Publisher: **AI4Bharat**.
- Publisher-declared license: **CC BY 4.0**.
- Dataset card: https://huggingface.co/datasets/ai4bharat/IndicVoices
- Publisher repository: https://github.com/AI4Bharat/IndicVoices
- Citation: Tahir Javed et al., “IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages,” *Findings of ACL 2024*, pp. 10740–10782. https://arxiv.org/abs/2403.01926

## Reproducibility

- [TRAIN-prefix and full VALID leakage preflight run](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52809192725)
- [Speaker-group holdout builder](https://github.com/Prakash-codeMaker/AI-ML-Files/blob/sovereign-natural-speech-data-plan-2026-12-30/experiments/build_speaker_group_holdout.py)
- [Manifest auditor](https://github.com/Prakash-codeMaker/AI-ML-Files/blob/sovereign-natural-speech-data-plan-2026-12-30/experiments/audit_indic_speech_manifest.py)
- [Natural-speech acquisition PR](https://github.com/Prakash-codeMaker/AI-ML-Files/pull/20)

**Next gate:** Obtain a representative private TRAIN inventory, build the internal speaker-group split locally, then pass the resulting four-language manifest through the existing auditor. Keep the publisher VALID comparison separately labelled. Only after the full local manifest passes should any substantial training run begin.
