# SOVEREIGN — IndicVoices v1 VALID real-archive preflight results

**Run date:** 30 December 2026  
**Dataset:** AI4Bharat IndicVoices  
**Scope:** Official publisher-linked Assamese, Bengali, Hindi and Odia `v1 VALID` archives only  
**Status:** Three language archives passed the bounded check; Bengali has one sampled annotation/audio timing warning. No model training was performed.

## Executive result

The four official `v1 VALID` archives were downloaded and streamed through the real-data validator using a standard GitHub-hosted Ubuntu runner. The total compressed download was **928,416,880 bytes (0.8647 GiB)**.

| Language | Compressed bytes | WAV/JSON pairs | Annotation segments | One-second audio samples decoded | Sampled alignment result |
|---|---:|---:|---:|---:|---|
| Assamese | 284,367,413 | 62 | 446 | 8/8 | 8/8 within recording bounds |
| Bengali | 191,076,850 | 104 | 547 | 8/8 | 7/8 within bounds; one warning |
| Hindi | 207,161,909 | 106 | 558 | 8/8 | 8/8 within recording bounds |
| Odia | 245,810,708 | 120 | 347 | 8/8 | 8/8 within recording bounds |
| **Total** | **928,416,880** | **392** | **1,898** | **32/32 decoded** | **31/32 within bounds** |

The validator parsed all JSON annotation members in each archive, checked WAV/JSON pairing, checked finite and ordered segment timings, and decoded only the first eight WAV members in publisher archive order per language. Audio sample decoding returned mono files; the sampled sample rates included 8 kHz and 44.1 kHz.

Every archive's HTTP status, Content-Length, ETag and Last-Modified matched the pinned publisher object listing. Archive SHA-256 values are recorded below.

## Bengali timing warning — diagnostic detail

The Bengali archive passed its remote metadata check, downloaded completely, and contained **104 WAV files paired with 104 JSON annotations**. The JSON structure and segment timing parser traversed **547 segments**. All eight sampled WAVs decoded successfully.

One of the first eight sampled pairs failed the sample-boundary rule:

| Check | Value |
|---|---:|
| Sample position in archive order | 5 of 8 |
| Paired WAV duration | 9.045261 seconds |
| Last annotation segment end | 9.481 seconds |
| Annotation overrun | 0.435739 seconds |
| Allowed tolerance | 0.090453 seconds |

Seven other sampled pairs passed. This is a concrete alignment warning, not evidence that the entire Bengali archive is unusable. The current evidence cannot distinguish whether this specific pair has a truncated waveform, a mismatched recording/annotation pair, or an annotation end-time error. No transcript was printed and no attempt was made to trim or repair the segment automatically.

**Disposition:** keep Bengali v1 VALID on a review list; do not count it as fully cleared by this preflight. A later manifest gate should reject or separately quarantine only the affected recording after a controlled local inspection.

## Archive integrity hashes

| Language | SHA-256 |
|---|---|
| Assamese | `4c09b92c79264b4d15563f4baf5f40bd7b2dea9987baf7ddd3fe118ee375ce82` |
| Bengali | `3f008647cbce4b5de3f7131e0f9fb4493f0c3c5bdf380518ab7d6b30f93fea1c` |
| Hindi | `7d659a091739744bb87999e7d6d7ae8fce6acd8d685cd57409b2717b2c80084c` |
| Odia | `005398cca102ee87758ee17d701712da80ac1203bb1e764859902c29311c4fe9` |

## Privacy and access boundaries

- Only the four publisher-linked `v1 VALID` archives were requested.
- No TRAIN archive or publisher TEST archive was requested or accessed.
- No Hugging Face gated parquet rows were accessed by these runs.
- The audio archives were held only on the ephemeral GitHub-hosted runner and removed after inspection; raw audio was not uploaded as a GitHub Actions artifact.
- Artifacts contain aggregate validation metadata, archive hashes and attribution only. They do not contain transcript values, raw speaker IDs, recording names or audio.
- No speaker-disjointness proof was performed. The v1 VALID archive set is not promoted as a trusted DEV/TEST partition.
- No WER/CER evaluation or model training was performed.

## What this proves — and what it does not

This is the first real speech-data integrity evidence for the SOVEREIGN acquisition pipeline. It confirms that the official download endpoint is reachable from GitHub-hosted runners, the pinned object metadata matches, the sampled archive members are structurally parseable, and at least the first eight audio samples per language can be decoded.

It does **not** establish the quality of every audio frame, the full corpus inventory, global speaker independence, final dataset suitability, or ASR accuracy. The three clean archive checks are bounded preflight successes, not model-quality results. Bengali has one sampled timing anomaly. A follow-up confirmed that the corresponding WAV fully decodes and its JSON archive stem matches; the likely issue is the annotation end timestamp, but semantic pairing and intended speech endpoint still require human review.


## Bengali sample 5 — full waveform decode follow-up

The targeted follow-up [workflow run #52807753040](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52807753040) re-downloaded the publisher-linked Bengali v1 VALID archive and fully decoded the fifth WAV member in archive order.

- Exact WAV/JSON archive-stem match: confirmed.
- WAV format: mono, 44.1 kHz; 398,896 declared frames.
- Full decode: all 398,896 frames decoded; all decoded values were finite.
- The corresponding JSON contains one segment, starting at 0.350 s and ending at 9.481 s.
- The WAV duration is 9.045261 s, so the annotation exceeds it by 0.435739 s (allowed tolerance 0.090453 s).

This evidence points more strongly to an annotation timing inconsistency than to a broken or decoder-truncated WAV. It cannot prove that the WAV and annotation are semantically the right pair, nor where the utterance was intended to end. No transcript text or recording name was emitted; no automatic trim or repair was performed. Human review is still required before admitting this pair to any gold manifest.

## Reproducibility and run records

- [Real-data per-language preflight workflow run](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52806132940)
- [Bengali timing diagnostic workflow run](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52807027111)
- [Bengali full-WAV decode diagnostic workflow run](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52807753040)
- [SOVEREIGN natural-speech acquisition PR](https://github.com/Prakash-codeMaker/AI-ML-Files/pull/20)

The raw-archive validator is `experiments/preflight_indicvoices_raw_archives.py`. The bounded runner is CPU-only and does not start training.

## Dataset attribution

Dataset: **IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages**  
Publisher: **AI4Bharat**  
Publisher-declared license: **Creative Commons Attribution 4.0 International (CC BY 4.0)**  
Dataset card: https://huggingface.co/datasets/ai4bharat/IndicVoices  
Publisher repository: https://github.com/AI4Bharat/IndicVoices  

Please cite: Tahir Javed et al., “IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages,” *Findings of the Association for Computational Linguistics: ACL 2024*, pp. 10740–10782. https://arxiv.org/abs/2403.01926
