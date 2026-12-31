# SOVEREIGN — IndicVoices v1 bounded TRAIN sample, speaker split and readiness audit

**Latest run:** [GitHub Actions #52820024797](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52820024797)  
**Run time:** 31 December 2026, Asia/Kolkata (30 December 2026 UTC)  
**Status:** sample preparation, whole-speaker split and integrity audit passed; all four languages passed the project's small pilot-inventory gate; none passed the model-promotion inventory gate.

## Scope and configuration

- Official AI4Bharat IndicVoices v1 raw TRAIN archives only.
- Compressed prefix budget: 512 MiB total — Assamese 32 MiB, Bengali 32 MiB, Hindi 32 MiB, Odia 416 MiB.
- HMAC-ranked speaker candidate target: up to 64 speakers per language; observed counts below are constrained by speakers appearing in each bounded prefix.
- Up to two source recordings per selected speaker; normalized human-gold segments cropped to PCM WAV clips.
- A deterministic 20% whole-speaker DEV holdout was created from the sampled TRAIN rows.
- Publisher VALID and TEST were not requested or accessed. No model training or GPU job was started.
- Source audio, transcript strings, row-level manifests, raw speaker IDs and HMAC key stayed on the ephemeral runner and were removed at job exit. The uploaded artifact contains aggregate JSON only and attribution.

## Inventory

- Compressed source bytes read: 536,870,912 (512 MiB).
- Extracted clip audio: 175,768,796 bytes (about 167.5 MiB).
- Unique clip rows and SHA-256 hashes: 2,575 / 2,575.
- Distinct sampled speakers across the four languages: 126.
- Unique source recordings: 107.
- TRAIN: 1,994 clips / 2.2073 hours.
- Internal DEV: 581 clips / 0.5862 hours.

| Language | Prefix MiB | Sampled speakers | TRAIN speakers | TRAIN clips | TRAIN hours | DEV speakers | DEV clips | DEV hours |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Assamese | 32 | 46 | 37 | 705 | 0.6756 | 9 | 210 | 0.1780 |
| Bengali | 32 | 34 | 27 | 581 | 0.7101 | 7 | 156 | 0.1608 |
| Hindi | 32 | 28 | 22 | 524 | 0.6344 | 6 | 162 | 0.1725 |
| Odia | 416 | 18 | 14 | 184 | 0.1872 | 4 | 53 | 0.0749 |

All sampled rows were human-gold. The sample-preparer skipped six Odia segments whose annotation boundaries exceeded the corresponding WAV duration, and one Hindi alignment overrun. No automatic trimming was performed.

## Integrity results

The local manifest auditor returned `status: passed`:

- TRAIN/DEV speaker overlap: **0 in every language**.
- TRAIN/DEV source-recording overlap: **0**.
- TRAIN/DEV source-audio-path overlap: **0**.
- Duplicate clip hashes: **0** (2,575 unique hashes).
- Pseudo-labelled DEV rows: **0**.
- Publisher TEST access: **false**.
- Publisher VALID access: **false**.

The synthetic CI suite also passed, including the new readiness-policy tests: [CI run #52820024790](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52820024790).

## Readiness gates

The new policy deliberately separates inventory adequacy from integrity:

| Tier | Minimum per language | Result |
|---|---|---|
| Small pilot inventory | 3 DEV speakers, 25 DEV clips, 0.05 DEV hours | **All four passed** |
| Model-promotion inventory | 10 DEV speakers, 100 DEV clips, 0.5 DEV hours | **None passed** |

These are explicit project operational thresholds, not universal statistical guarantees. Passing the small pilot gate means there is enough material for limited pipeline and engineering checks; it does **not** mean the DEV data are representative or that a model's WER estimate will be reliable.

The model-promotion gate remains blocked because each language has substantially less than 0.5 DEV hours. In addition, the Odia inventory has only 18 sampled speakers and 0.1872 TRAIN hours in this bounded prefix. This run must not be used to claim model accuracy, WER/CER improvement, robust multilingual coverage or a production-ready checkpoint.

## Interpretation and next data gate

The Odia-weighted allocation found 18 speakers in the 416 MiB prefix, compared with 16 in the earlier 320 MiB Odia prefix. The exact DEV speaker assignment and clip-duration distribution can vary because each ephemeral run generates a fresh HMAC key; the runs are not paired statistical comparisons. The bounded prefixes are also archive-order slices, not random samples of the complete corpus.

Next, expand the full TRAIN inventory using an authorized private acquisition route and build materially larger speaker-disjoint DEV sets, especially for Odia. Preserve publisher VALID as a separately labelled comparison because earlier TRAIN-prefix checks found speakers shared between TRAIN and publisher VALID. Keep publisher TEST closed. Do not begin model-promotion comparisons until the promotion inventory gate and manual transcript/domain-quality review are satisfied.

## Provenance and privacy

- Dataset: IndicVoices v1, AI4Bharat.
- Publisher-declared license recorded by the workflow: CC BY 4.0.
- Dataset card: https://huggingface.co/datasets/ai4bharat/IndicVoices
- Dataset paper: https://arxiv.org/abs/2403.01926
- Source revision fingerprint: `9db0fe926defd1e8fdbad2a51d20f40dc45355d4`, scheme `source-object-manifest-sha1`. This fingerprints pinned source-object metadata; it is not a full archive checksum or Git commit.
- Aggregate-only workflow artifact: [sovereign-indicvoices-aggregate-audit-52820024797](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52820024797).

The artifact contains only `sample_report.json`, `split_summary.json`, `audit_summary.json`, `readiness_report.json` and `ATTRIBUTION.txt`. It contains no raw clips, transcript strings, row-level manifests, speaker IDs, HMAC values or HMAC key.



## Superseding expanded TRAIN result — 31 December 2026

The current PR-head run [#52902245194](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52902245194) completed successfully on commit `8b5ed6d5ba4bffd255014316ef666d77ca26d2ef`. It read **5,888 MiB (5.75 GiB) of compressed official v1 TRAIN prefixes**: 256 MiB Assamese, 256 MiB Bengali, 256 MiB Hindi and 5,120 MiB Odia. The workflow used a 20% whole-speaker DEV holdout, up to 128 selected speakers and four source recordings per speaker, a 5,000-segment-per-language cap and a 4 GiB extracted-audio ceiling.

Aggregate inventory:

- **8,005** unique gold clip rows and **8,005** unique clip SHA-256 hashes.
- **397** selected speakers across the four languages.
- **752** source recordings in the final split (588 TRAIN and 164 DEV).
- **6,352 TRAIN clips / 8.3533 hours** and **1,653 internal DEV clips / 2.3761 hours**.
- Extracted clip-audio output: **1,128,869,090 bytes** (about 1.05 GiB).
- All emitted clips used human-gold transcripts; no pseudo-labelled rows were used.

| Language | Selected speakers | TRAIN speakers | TRAIN clips | TRAIN hours | DEV speakers | DEV clips | DEV hours | Pilot | Promotion inventory |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| Assamese | 54 | 43 | 822 | 0.9472 | 11 | 244 | 0.2237 | Pass | Blocked: DEV hours |
| Bengali | 87 | 70 | 1,616 | 2.0901 | 17 | 345 | 0.4847 | Pass | Blocked: DEV hours |
| Hindi | 128 | 102 | 3,181 | 3.8888 | 26 | 907 | 1.2671 | Pass | **Pass** |
| Odia | 128 | 102 | 733 | 1.4272 | 26 | 157 | 0.4006 | Pass | Blocked: DEV hours |

The local integrity auditor and readiness assessor both passed their status gates:

- TRAIN/DEV speaker overlap: **0 in every language**.
- TRAIN/DEV source-recording overlap: **0**.
- TRAIN/DEV source-audio-path overlap: **0**.
- Duplicate clip hashes: **0**.
- DEV transcript sources: human gold only; pseudo rows: **0**.
- Publisher VALID and TEST were not requested or accessed by this run.
- No raw speaker IDs, recording IDs, transcript values, audio, row-level manifests or HMAC key were included in the uploaded artifact. The workflow removed its private runner directory at exit.

The parser skipped 208 individually misaligned segment annotations and one segment with invalid timing; it did not silently trim or rewrite their boundaries. Aggregate-only artifact boundary passed. Artifact: [run #52902245194 artifact](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52902245194/artifacts/18304031899). Current-head manifest/readiness CI [#52902245243](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52902245243) passed.

## Readiness interpretation and next bounded pass

The project pilot gate requires, per language, at least 3 DEV speakers, 25 DEV clips and 0.05 DEV hours. **All four languages pass.** The promotion-inventory gate requires at least 10 DEV speakers, 100 DEV clips and 0.5 DEV hours. Hindi passes all three conditions. Assamese, Bengali and Odia already exceed the speaker and clip minimums; their remaining blockers are only DEV duration:

- Assamese needs another **0.2763 DEV hours** (about 16.6 minutes) to reach the inventory threshold.
- Bengali needs another **0.0153 hours** (about 55 seconds).
- Odia needs another **0.0994 hours** (about 6 minutes).

These are explicit project operational gates, not statistical guarantees or corpus-representativeness claims. Meeting the inventory gate will still require manual audio/transcript/domain-quality review and a matched model evaluation before model promotion. This run is not ASR training, a WER/CER result, or evidence of a model improvement.

The next bounded acquisition pass will focus additional source budget on Assamese and Bengali while preserving the large Odia prefix and allowing more recordings and speakers per language: **384 MiB Assamese + 384 MiB Bengali + 256 MiB Hindi + 5,120 MiB Odia = 6,144 MiB maximum**; up to 192 speakers per language; up to eight source recordings per speaker; 10,000 segments per language; the same 20% whole-speaker DEV split and 4 GiB output ceiling. This is a bounded prefix experiment, not a full-corpus download.

Publisher VALID remains a separately labelled comparison because earlier TRAIN-prefix checks found speakers shared with it. Publisher TEST remains closed. No training, paid compute or GPU job is started by this data-only workflow.


## 10,000-segment cap validation fix — 31 December 2026

The first attempt using the expanded 6,144 MiB configuration, [run #52903374965](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52903374965), failed before any source archive bytes were requested. The sampler still contained a hard-coded `max_segments_per_language <= 5000` validation bound even though the workflow had been increased to 10,000. This was a configuration/validation mismatch, not an archive, annotation, speaker-split or audio-integrity failure.

Fixed in commit `26a447b8036d2d3be98766c27ab3cfbacc70cd3d` by defining and enforcing `MAX_SEGMENTS_PER_LANGUAGE = 10_000`. Added a regression test in commit `ac7314792ee95b4ef15cab6725be4546bd5a937b` which proves 10,000 passes the cap validation and 10,001 is rejected. Full manifest/sampler CI [#52904509523](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52904509523) passed, including the bounded sample-preparer fixture suite.

The corrected bounded data run [#52904509517](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52904509517), pinned to the code/test commit above and using the configured 6,144 MiB budget, is pending at the time of this report update. No result or new data inventory is claimed until its aggregate report is produced and checked.


## Latest focused 6 GiB TRAIN sample — 31 December 2026

The corrected focused run [#52904809161](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52904809161) completed successfully on the tested sampler cap commit `a635f32788c85ff8c74f6f576a167768929cbb02`. It consumed the configured 6,144 MiB compressed prefix budget (384 MiB Assamese, 384 MiB Bengali, 256 MiB Hindi, 5,120 MiB Odia), selected 446 speakers, and emitted **9,982 unique gold clip rows**.

Aggregate split:

- **TRAIN:** 8,047 clips / **11.8564 hours** / 357 speakers / 1,048 source recordings.
- **Internal DEV:** 1,935 clips / **2.9499 hours** / 89 speakers / 265 source recordings.
- Extracted clip audio: **2,213,922,820 bytes** (~2.06 GiB).
- All emitted transcripts are human-gold; pseudo rows: zero.

| Language | TRAIN clips | TRAIN hours | DEV speakers | DEV clips | DEV hours | Pilot | Promotion inventory |
|---|---:|---:|---:|---:|---:|---|---|
| Assamese | 1,030 | 1.5288 | 11 | 297 | 0.3378 | Pass | Blocked: DEV hours |
| Bengali | 1,671 | 2.2570 | 18 | 341 | 0.4584 | Pass | Blocked: DEV hours |
| Hindi | 3,793 | 4.6496 | 30 | 934 | 1.3196 | Pass | **Pass** |
| Odia | 1,553 | 3.4210 | 30 | 363 | 0.8341 | Pass | **Pass** |

All languages exceed the project speaker and clip minima for promotion inventory. The only remaining numerical inventory gaps are **0.1622 DEV hours (~9.7 minutes) Assamese** and **0.0416 hours (~2.5 minutes) Bengali**. Hindi and Odia pass the 0.5-hour minimum. These thresholds are project inventory gates, not statistical guarantees or evidence of ASR accuracy.

Integrity audit: status **passed**; zero TRAIN/DEV speaker overlap in every language; zero recording overlap; zero source-audio-path overlap; 9,982 unique clip SHA-256 hashes; zero pseudo-labelled DEV rows. Publisher VALID and TEST were not requested or accessed. The workflow uploaded aggregate-only JSON/attribution; raw audio, transcript text, row manifests, source identifiers and HMAC key remained private and were removed at runner exit.

The parser counted 391 individual alignment-overrun annotations and one invalid-timing annotation as skipped; it did not automatically trim or rewrite them. The 4 GiB audio ceiling was not reached (actual output about 2.06 GiB). The run is data preparation/integrity evidence only: `training_started=false`; no WER/CER or model improvement is claimed.

- [Aggregate artifact #18304189357](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52904809161/artifacts/18304189357)
- [Manifest/readiness CI #52904809117](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52904809117) — passed.


## Audited IndicVoices → TinyASR/Lhotse training-bundle handoff — 31 December 2026

Added `experiments/prepare_indicvoices_tinyasr_bundle.py` to close the gap between the private v1 prefix sample and the pinned TinyASR trainer's data contract. The adapter consumes only the already audited manifest and passing integrity summary. It rejects TEST/pseudo rows, verifies clip SHA-256 and unique IDs, re-checks HMAC speaker disjointness and recording/path audit status, enforces safe relative paths, and verifies the four-language TRAIN/DEV row counts against the audit summary.

For every accepted row it writes the pinned TinyASR `{audio,text,duration,lang,samples,id}` manifest contract, with only the pseudonymous speaker HMAC in the optional speaker field. It creates separate per-language TRAIN and DEV JSONL files and TRAIN-only tokenizer text. The TinyASR v5 end-of-utterance quote is appended exactly once after NFC and whitespace normalization. Source clips already mono 16-kHz PCM16 are used unchanged; otherwise FFmpeg converts to mono 16-kHz PCM16 and the output duration is rechecked. All generated manifests, converted clips and tokenizers remain local/private; the aggregate summary contains no transcript values, audio paths or speaker identifiers. The adapter does not access publisher VALID/TEST and does not train a model.

Synthetic adapter suite and all existing natural-speech manifest/split/readiness suites passed in [CI run #52908363720](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52908363720), including:
- Four-language TRAIN/DEV TinyASR bundle generation and TRAIN-only tokenizer text.
- 8-kHz source normalization through the FFmpeg boundary.
- Rejection of publisher TEST rows, actual HMAC speaker overlap and bad source-audio hashes.
- Python compilation of the adapter and all previous sampler/audit tests.

This is a synthetic contract result only; it does not convert the previously sampled real IndicVoices clips inside GitHub CI. The new Kaggle notebook performs this adapter handoff in its private working directory from a newly sampled real TRAIN prefix before Lhotse conversion and TDT training. Latest data sample #52904809161 remains the verified 9,982-clip evidence set. A new bounded workflow run #52908363768 was triggered by the PR head update and remains pending; no new sample result is claimed until its aggregate artifact is checked.


## Repeat bounded sample with fresh ephemeral HMAC key — 31 December 2026

The PR-head repeat [run #52908363768](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52908363768) completed successfully using the same 6,144 MiB official v1 TRAIN byte-prefix budget and sampling limits as #52904809161, but a new ephemeral HMAC key and therefore a fresh whole-speaker DEV assignment. The total source inventory remained identical at **9,982 unique gold clips / 446 selected speakers**; only the speaker-level TRAIN/DEV allocation changed.

- **TRAIN:** 7,806 clips / **11.3889 hours** / 357 speakers / 1,048 source recordings.
- **Internal DEV:** 2,176 clips / **3.4174 hours** / 89 speakers / 265 source recordings.
- Extracted clip-audio output: **2,213,922,820 bytes** (~2.06 GiB).
- Unique clip hashes: **9,982**; integrity audit: **passed**.

| Language | TRAIN clips | TRAIN hours | DEV speakers | DEV clips | DEV hours | Pilot | Promotion inventory |
|---|---:|---:|---:|---:|---:|---|---|
| Assamese | 1,070 | 1.4944 | 11 | 257 | 0.3722 | Pass | Blocked: DEV hours |
| Bengali | 1,524 | 2.0749 | 18 | 488 | 0.6404 | Pass | **Pass** |
| Hindi | 3,778 | 4.7273 | 30 | 949 | 1.2420 | Pass | **Pass** |
| Odia | 1,434 | 3.0923 | 30 | 482 | 1.1628 | Pass | **Pass** |

All languages pass the pilot gate. Bengali, Hindi and Odia pass the project promotion-inventory minimums. Assamese is the sole remaining duration gap: **0.1278 hours, about 7.7 minutes**, with the required 11 DEV speakers and 257 DEV clips already present. This is a corpus-inventory gate only; it is not ASR accuracy evidence or a statistical guarantee.

The integrity audit again found zero TRAIN/DEV speaker overlap in every language, zero source-recording overlap, zero source-audio-path overlap, zero duplicate clip hashes and zero pseudo-labelled rows. Publisher VALID and TEST were not requested or accessed. Only aggregate-only JSON/attribution was uploaded; private source audio, transcripts, row-level manifests, identifiers and HMAC key were deleted at runner exit. The parser skipped 391 individual alignment-overrun annotations and one invalid-timing annotation without trimming or rewriting their boundaries. `training_started=false`; no WER/CER or model improvement is claimed.

- [Aggregate artifact #18307091610](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52908363768/artifacts/18307091610)
- [Run #52908363768](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52908363768) — succeeded.
- [Adapter + manifest CI #52908363720](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52908363720) — succeeded.

This fresh-key result supersedes the previous split statistics for the same 9,982 source clip inventory. Re-running the bounded sampler uses a new ephemeral key, so the exact DEV membership may change; never merge or combine split assignments from different runs.
