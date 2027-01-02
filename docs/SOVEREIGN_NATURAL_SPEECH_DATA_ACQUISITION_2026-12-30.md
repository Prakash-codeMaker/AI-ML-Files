# SOVEREIGN — four-language natural-speech data acquisition plan

**Prepared:** 30 December 2026  
**Target languages:** Assamese (as), Bengali (bn), Hindi (hi), Odia (or)  
**Status:** research and source-selection plan; no new corpus has been downloaded by this change.

## Objective

Build a legally traceable, speaker-aware dataset foundation for a compact offline four-language ASR student. Separate human-transcribed gold data, unlabeled TRAIN audio, DEV, and any publisher-held-out TEST. Keep all source audio, reference transcripts, raw speaker IDs, HMAC keys, and per-record teacher outputs local.

A dataset being publicly described as CC BY 4.0 is not, by itself, proof that the specific files, access conditions, speaker split, audio linkage, or downstream training use are ready. Every source below remains subject to a local access, schema, integrity, attribution, and split audit before it enters training.

## Executive recommendation

Use **IndicVoices** as the first four-language gold-data backbone, and **VAANI transcription-part** as the complementary spontaneous, image-prompted speech source. Keep FLEURS for controlled read-speech development and Common Voice for a separate read-speech track. Do not treat the eQOURSE simulation sample as a scaling corpus. Exclude Karya Indic Speech Dataset 2022 from any commercial or closed-source path unless its restrictive license is separately reviewed and the project explicitly accepts its obligations.

Do not merge these corpora into one manifest until their schemas, speaker scopes, duplicate audio, transcript conventions, licensing terms, and source-specific split boundaries have been checked.

## Candidate A — IndicVoices (first acquisition priority)

- Dataset: `ai4bharat/IndicVoices`
- Dataset card: https://huggingface.co/datasets/ai4bharat/IndicVoices
- License declaration: CC BY 4.0
- Access: gated on Hugging Face; an account holder must log in and accept the dataset conditions before files can be accessed.
- Official card update: 23 December 2025 reports 23.7K total speech hours, 11.2K transcribed hours, 51K speakers, 400+ districts and 22 languages. Speech mix is reported as 8% read, 76% extempore and 15% conversational (rounded).
- The Hub metadata currently exposes language-specific `train` and `valid` splits and includes `audio_filepath`, `text`, `duration`, `lang`, `verbatim`, `normalized`, `speaker_id`, `scenario`, and `task_name`. It also contains demographic/geographic and unsanitized fields; do not carry those into SOVEREIGN manifests or artifacts.
- Important: the repository is gated and its mutable `main` branch must not be used for a reproducible experiment. Resolve and record the full immutable 40-character Hub commit SHA after access is approved. No revision is guessed in this plan.

Hub metadata counts currently displayed in the dataset card:

| Language config | TRAIN records | VALID records |
|---|---:|---:|
| `assamese` | 255,626 | 5,062 |
| `bengali` | 335,367 | 4,009 |
| `hindi` | 216,331 | 2,970 |
| `odia` | 246,593 | 2,829 |
| **Total** | **1,053,917** | **14,870** |

These are dataset-card example counts, not verified speech hours, unique speakers, accepted gold cuts, or speaker-disjointness results. The full split audit must independently calculate:
1. unique speaker counts per language and split;
2. TRAIN/VALID speaker intersection (must be zero before VALID is treated as speaker-independent);
3. duplicate audio hashes within and across splits;
4. missing/empty transcript and missing audio rates;
5. duration totals and duration quantiles;
6. language/script and task/scenario counts;
7. audio-to-annotation linkage and decode success on a deterministic sample.

The source card also documents a second full-length audio distribution as five incremental, non-overlapping archives (`v1`–`v5`) per language, with a JSON sidecar beside each recording. Do not download all archives by default. First use the curated Hugging Face dataset if it provides the complete audio required for the selected records; otherwise verify the sidecar-to-record linkage and download only the required language/archive set. Never assume the join key from filename similarity alone.

### Acquisition procedure

1. The account holder visits https://huggingface.co/datasets/ai4bharat/IndicVoices, reviews the conditions, signs in and accepts access conditions.
2. On the trusted local machine, authenticate with the Hugging Face CLI or a private environment variable. Never paste a token into ChatGPT, a repository file, an issue, or an Actions log.
3. Resolve the repository's current commit to a full SHA and freeze it in the local data provenance manifest.
4. Inspect the four configs' feature schema and split sizes before downloading audio.
5. Download only the four target-language TRAIN and VALID partitions to protected local storage. Do not access a publisher TEST split unless a separately frozen one-time evaluation has been approved.
6. Run the local speaker/audio/transcript preflight. Do not mark VALID speaker-disjoint until the computed intersection is zero.
7. HMAC raw speaker identifiers with a private project secret before writing any local experiment manifest. Discard raw speaker IDs from derived manifests after HMAC generation. Do not upload HMAC values or key material.
8. Preserve source attribution and CC BY 4.0 notices in internal and public model documentation. Record modifications and any additional source-specific conditions.

A split with speaker overlap must fail the natural-speech DEV gate. If overlap exists, create a new deterministic speaker-group holdout from TRAIN and keep the publisher VALID split as a separate comparison until its properties are understood. Do not silently split by clip.

## Candidate B — VAANI transcription-part (second acquisition priority)

- Dataset: `ARTPARK-IISc/Vaani-transcription-part`
- Dataset card: https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part
- License declaration: CC BY 4.0
- Access: gated on Hugging Face; accept the dataset conditions using the account holder's account.
- Latest card update inspected: 8 October 2026; 2,122.20 transcribed hours over 86 languages. The page reports the following transcribed hours for the four target languages:

| Language | VAANI transcribed hours |
|---|---:|
| Assamese | 33.43 |
| Bengali | 162.42 |
| Hindi | 1,003.78 |
| Odia | 51.20 |
| **Total** | **1,250.83** |

The broader VAANI corpus is described by its current dataset card as about 31,278 hours of spontaneous, image-prompted speech from 156K speakers across 165 districts; the transcription-part is the labelled subset. The transcription-part Hub page reports 244 GB total repository size, so never download all languages indiscriminately.

The hours above are publisher-reported corpus statistics, not a local inventory. Before use, verify the four named language configs are accessible, inspect the exact schema, check speaker identifiers and split availability, verify all audio/text alignment, and calculate language-level duration totals from the rows actually obtained.

Use VAANI to supplement IndicVoices' spontaneous/ex tempore coverage and to test geographic and conversational robustness. The very uneven language hours mean Hindi cannot dominate the student: use language-balanced sampling or predeclared caps/temperature sampling and report the real hours and examples per language. Do not simply concatenate all available speech.

The main `ARTPARK-IISc/Vaani` repository also describes untranscribed spontaneous audio. It may become a TRAIN-only pseudo-label pool only after:
- its audio and speaker metadata schema are verified;
- train-only status is established;
- duplicates against transcribed VAANI and IndicVoices are checked;
- license and access conditions are reviewed;
- teacher agreement is audited on a separate gold sample.

Do not use images or image annotations for ASR. The access-gated source must be downloaded only by the account holder after accepting its terms. No credentials belong in this repository.

## Candidate C — existing controlled read-speech corpora

### FLEURS

- Dataset: `google/fleurs`, pinned revision already recorded in the SOVEREIGN benchmark protocol.
- Use publisher TRAIN only for training and VALIDATION only for development.
- Keep it as a small reproducible read-speech benchmark and pipeline test, not as the main natural-speech data source.
- Its current schema lacks stable speaker IDs in our pipeline, so do not claim speaker-cluster confidence intervals.

### Mozilla Common Voice 28

- Scripted Speech release, CC0-1.0; access is through Mozilla Data Collective and requires the account holder to accept the dataset terms.
- A Hindi-only speaker-grouped DEV runner already exists, but the dataset has not been downloaded or evaluated.
- Extend the same careful procedure to Assamese, Bengali and Odia when their releases and speaker counts justify it.
- Do not attempt to identify contributors or re-host/re-share the source material. Keep API credentials local.

These corpora complement but do not replace natural extempore/conversational speech.

## Candidate D — sources to keep out of the primary training mixture

### Karya Indic Speech Dataset 2022

- Repository: https://github.com/karya-inc/dataset-indicspeech-2022
- The repository describes sample speech in 11 languages, including Assamese, Bengali and Odia, and says the full dataset has about 200 hours per language.
- It includes speaker mapping files (`utt2spk`, `spk2utt`) and transcripts.
- Its declared license is Attribution-NonCommercial-ShareAlike-FreeSoftware 1.0 (BY-NC-SA-FS). It forbids commercial use and imposes ShareAlike/FreeSoftware obligations.
- Decision: exclude from any commercial, proprietary or closed-source model path unless legal review explicitly approves its use and all obligations can be met. It may be considered only for a separately isolated, explicitly non-commercial research track. Do not assume that the license is compatible with the SOVEREIGN deployment goal.

### eQOURSE Multilingual Indian Conversational Speech

- Dataset: https://huggingface.co/datasets/eQOURSE/multilingual-speech
- Declared license: CC BY 4.0; languages include all four target languages.
- Current viewer shows only 168 utterance rows across 13 languages. The displayed samples describe telephony/medical-helpline simulations and clean simulated conversations.
- Decision: too small and scenario-specific to be a core training source. Keep, at most, for a tiny pipeline/format smoke test after independently reviewing provenance, recording rights, and row quality. Do not describe it as a representative spontaneous-speech benchmark.

### IndicVoices-R

- Dataset: https://huggingface.co/datasets/ai4bharat/indicvoices_r
- Declared CC BY 4.0, about 1,704 hours and 10,496 speakers across 22 languages; the dataset is designed for TTS and derived from an ASR dataset.
- Decision: secondary candidate only. Before mixing into ASR training, verify transcript/audio fields, source lineage, speaker overlap and audio-hash overlap against IndicVoices. It may share lineage or material with IndicVoices; do not assume it is independent gold data.

## Additional acquisition candidates discovered 30 December 2026

These sources should extend the primary IndicVoices/VAANI collection, not replace the natural-speech anchor. The access conditions, actual row schema and exact revision still need a local preflight; none of these data has been downloaded by this plan.

### Candidate C — Kathbath / IndicSUPERB

- Dataset: `ai4bharat/Kathbath`; paper: Javed et al., *IndicSUPERB* (2022).
- Dataset card: https://huggingface.co/datasets/ai4bharat/Kathbath
- Project README: https://github.com/AI4Bharat/IndicSUPERB
- Publisher paper: https://arxiv.org/abs/2208.11761
- 1,684 hours of human-labelled speech from 1,218 contributors in 203 districts, across 12 languages.
- It covers Bengali (115.8 h), Hindi (150.2 h), Odia (111.6 h), but not Assamese. The published repository README shows per-language train and valid Parquet configs for the 12 languages.
- **License requires clarification before use:** the Hub card metadata is tagged CC BY 4.0, but the linked README's licensing section says the IndicSUPERB/Kathbath packaging is CC0 and explains that the underlying raw text originates from IndicCorp, which AI4Bharat does not own. Do not infer from the Hub badge alone that every underlying text/recording right is CC BY or cleared for our use. Preserve both declarations and obtain a written interpretation from the dataset owner before training or redistribution.
- The source's speaker counts and train/valid split metadata are useful, but verify the raw speaker_id semantics, train-valid speaker intersection, duplicate audio and audio/text join before using it. Do not use the public validation data for training or pseudo-labeling.
- Decision: **high-value Bengali/Hindi/Odia supervised supplement; legally blocked until the CC0-vs-CC-BY and source-text rights are reconciled.** It does not solve Assamese coverage.

### Candidate D — Numo Indic Speech

- Dataset: `psdn-ai/numo-indic-speech`; official card: https://huggingface.co/datasets/psdn-ai/numo-indic-speech
- License declaration: CC BY 4.0; access is gated and requires the account holder to provide the requested access details and accept the conditions.
- 353,349 recordings / 3,845.5 hours of quality-filtered, scripted, single-speaker read speech, collected by Poseidon AI.
- Exact published inventory: Bengali 57,628 recordings / 745.1 h; Hindi 101,450 / 1,314.6 h; Tamil 61,783 / 561.6 h; Telugu 132,488 / 1,224.2 h.
- Its single data split is not a ready-made train/dev/test separation. The card describes stable pseudonymous speaker_id, clip audio_sha256, embedded WAV, reference transcript, duration, sample rate/channel and per-record quality/synthetic-suspicion metrics. Split by whole speaker groups locally before any training or tuning. Keep the source split separate from IndicVoices/VAANI until duplicate and speaker overlap are checked.
- The repository's total file size is approximately 1.23 TB. Use streaming/Parquet row-group filtering to select only Bengali/Hindi initially; do not download the full repository by default.
- Decision: **high-value Bengali/Hindi read-speech supplement and controlled robustness source; not a natural conversational dataset and not a four-language solution.** Do not allow it to dominate the language/domain mix.

### Updated source coverage matrix

| Source | Assamese | Bengali | Hindi | Odia | Main value | Current gate |
|---|---|---|---|---|---|---|
| IndicVoices | Yes | Yes | Yes | Yes | Read, extempore, conversational | Gated; main priority |
| VAANI transcription-part | Reported | Reported | Reported | Reported | Spontaneous / prompted audio | Gated; verify current config matrix |
| Kathbath | No | Yes | Yes | Yes | Human-labelled speech, speaker metadata | Gated; reconcile licence |
| Numo Indic Speech | No | Yes | Yes | No | Large scripted read-speech | Gated; CC BY 4.0 |
| Shrutilipi | No | Yes | Yes | Yes | AIR radio/news broadcast speech | Gated; broadcast-only supplement |
| Common Voice 28 | Yes | Yes | Yes | Yes | Scripted read-speech | MCD access; CC0 |

Counts and hours above are publisher-card/repository statements, not locally audited totals. Do not combine these source totals as though they were deduplicated hours. Cross-corpus leakage, speaker overlap, source lineage, rights and audio duplication must be checked first.

### Candidate E — Shrutilipi (AIR news/broadcast domain; supplementary only)

- Dataset: `ai4bharat/Shrutilipi`; dataset card: https://huggingface.co/datasets/ai4bharat/Shrutilipi
- The publisher describes a labelled ASR corpus mined from parallel audio/text at document scale from All India Radio news bulletins. It reports more than 6,400 hours across 12 languages: Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Sanskrit, Tamil, Telugu and Urdu. It does **not** cover Assamese.
- Hub metadata declares CC BY 4.0. As checked on 30 December 2026, the repository is gated and requires the account holder to accept Hugging Face access conditions. The Hub page reports about 271 GB of repository data; do not fetch the full corpus by default.
- The card documents language-specific `train` loading examples, but its overview does not establish a speaker-disjoint DEV split, speaker-ID semantics, or recording-level grouping. Inspect the full schema and immutable revision before using any rows. Do not assume that shuffled sentence-level rows are independent.
- Treat this source as a **broadcast/news-domain supervised supplement**, not spontaneous conversation, not extempore speech, and not natural conversational gold. Radio news has different microphones, speaking styles, named entities and lexical distributions. Keep it in its own source/domain bucket and report its contribution separately.
- If the schema exposes stable bulletin/recording/program identifiers, make all local splits by the coarsest reliable source-recording group (and inspect repeated bulletins, syndicated content and overlapping cuts). If no reliable grouping key exists, keep it TRAIN-only after rights and transcript-quality review; do not claim speaker-independent validation or use it for final evaluation.
- Before training, verify audio/text alignment and mined-transcript quality on a stratified sample, check clip/audio hashes against IndicVoices, VAANI, FLEURS, Common Voice and prior SOVEREIGN data, preserve source attribution, and retain the publisher's licence notice. The CC BY 4.0 declaration is a useful starting point, not a substitute for the required source-specific provenance and use review.
- Decision: **optional Bengali/Hindi/Odia broadcast-domain supplement after primary natural-speech gold has passed its gates**. It does not solve Assamese coverage and must not dominate the four-language sampling mixture.

## Unified manifest contract

Every retained clip/cut must carry these fields in protected local storage:

- `dataset_id`, immutable `dataset_revision`, `license`, `license_source`;
- `language`, source `split`, `task_name`/scenario class when supplied;
- relative `audio_path`, exact `audio_sha256`, verified duration, sample rate and channel count;
- `speaker_hmac` only (never raw speaker ID); optional `speaker_namespace` only when a trusted cross-corpus identity registry is shared.
- transcript, transcript source (`gold` or `pseudo`), normalization version and quality flags.

Do not put raw speaker IDs, speaker HMACs, transcripts, local paths, audio, per-row predictions, district or demographic fields in a public repository or CI artifact. Public artifacts should contain aggregate counts, error statistics and hashes that cannot identify individual rows.

Gold and pseudo targets must remain distinguishable. Never overwrite a human transcript with a teacher output. Pseudo-labelling is allowed only on TRAIN, and teacher agreement must be audited against a separate gold sample. Use fixed model revisions, language hints, audio hashes and normalization settings.

## Local manifest audit tool

The branch adds `experiments/audit_indic_speech_manifest.py`. It consumes a local JSONL prepared after the source-specific download/conversion step. It does not download a dataset, call a hosted service, open TEST, or write any source audio/transcripts to the repository.

Required input fields are `dataset_id`, full 40-character `dataset_revision`, `license`, `license_source`, `language`, `split`, relative `audio_path`, clip/crop-level `audio_sha256`, `duration_seconds`, `transcript`, `transcript_source` (`gold` or `pseudo`), and the source `speaker_id`. DEV rows must always be `gold`. Pseudo rows are TRAIN-only and must also supply `teacher_id` plus a pinned `teacher_revision` (40-character commit SHA or 64-character SHA-256); the cleaned manifest and aggregate report retain pseudo/gold counts separately. Optional `task_name` and `scenario` are retained; all other columns—including demographics and geography—are dropped. The speaker secret is read from `SOVEREIGN_SPEAKER_HMAC_KEY` (at least 32 bytes) and never written.

Optional `speaker_namespace` is for the rare case where two corpora expose IDs from the **same trusted speaker-identity registry**. If supplied, it must be identical across those source manifests for the same identity domain; this lets the auditor detect cross-corpus TRAIN/DEV speaker reuse without exporting raw IDs. When absent, the namespace defaults to `dataset_id`, so unrelated source-local IDs are never falsely treated as the same person. Never set a shared namespace merely because two datasets both use numeric or short speaker IDs. The emitted `speaker_hmac` remains HMAC-only; the namespace label is non-identifying metadata.

The auditor checks exact clip-hash duplicates across the entire combined JSONL, including across corpus IDs. It cannot infer a human speaker match across unrelated datasets when there is no trusted shared identity key; acoustic/voiceprint matching is deliberately not attempted by this privacy-safe manifest tool.

Output and summary paths must be distinct from each other and the source input. The auditor rejects symlink destinations and same-file/hard-link collisions, stages results in temporary files, and publishes them only after the full manifest passes. A failed re-audit therefore does not truncate the source input or destroy a previously accepted output.

Example invocation after generating a local four-language JSONL:
```bash
export SOVEREIGN_SPEAKER_HMAC_KEY="$(openssl rand -hex 32)"
python experiments/audit_indic_speech_manifest.py \
  --input /secure/data/indicvoices_source.jsonl \
  --output /secure/data/indicvoices_clean.jsonl \
  --summary /secure/data/indicvoices_audit_summary.json
```

The default gate requires all four languages, both TRAIN and DEV/VALID rows, immutable revisions, no TEST records, unique clip hashes, and zero speaker-HMAC overlap between TRAIN and DEV within each language. Use `--allow-partial-coverage` only when auditing a single source/config before building the complete four-language manifest. The cleaned JSONL still contains transcripts and local paths: it is a private training asset, not a CI artifact. The summary contains counts/hours and source revisions only. It does not decode audio or validate transcription accuracy; separately run deterministic waveform-decode and annotation-alignment checks on a stratified sample.

## Gated IndicVoices first-access preflight

A dedicated Kaggle CPU notebook is available at `experiments/kaggle_indicvoices_access_preflight.ipynb`. Raw import URL:

`https://raw.githubusercontent.com/Prakash-codeMaker/AI-ML-Files/sovereign-natural-speech-data-plan-2026-12-30/experiments/kaggle_indicvoices_access_preflight.ipynb`

This is a bounded access/schema check, not a training run. Before use, the account holder must review and accept the official [IndicVoices access conditions](https://huggingface.co/datasets/ai4bharat/IndicVoices), then place a Hugging Face read token in Kaggle Secrets under the name `HF_TOKEN`. Never put the token in notebook source, output, GitHub or chat.

The notebook verifies the current account can read the repository, freezes the returned 40-character revision, resolves the four language configs without guessing, and reads at most 16 rows each from the publisher TRAIN and VALID splits. It does not load publisher TEST, decode waveforms, write audio or emit transcript/speaker/path values. The aggregate JSON report includes only the revision, config/split names, feature names and bounded sample counts. A successful small sample does not prove full speaker separation, transcript quality, corpus duration or training readiness.

Kaggle setup: import the notebook from the raw URL, add `HF_TOKEN` as a Kaggle Secret, leave Accelerator set to None/CPU, enable Internet, then use Save Version → Save & Run All. Attach only `SOVEREIGN-IndicVoices-access-preflight.json`. If repository metadata access is denied, stop; the access gate must be accepted on Hugging Face by the account holder.

## Acceptance gates before a source is allowed into training

A source is not marked "ready" until all of these pass:

- exact immutable revision and license provenance recorded;
- account conditions reviewed and access permitted;
- schema and actual config/split names checked;
- all four language coverage and duration counts measured locally;
- transcript text non-empty and native-script quality reviewed on a stratified sample;
- all sampled audio decodes; sample rate/channel conversion is deterministic;
- annotation/audio linkage verified using source-provided identifiers;
- duplicate audio hashes checked across corpora and splits;
- speaker IDs available and split overlap measured, or the source clearly marked "speaker-disjointness unavailable";
- no publisher TEST data loaded for development, tuning, pseudo-labelling, or training;
- only aggregate, privacy-safe results leave the local machine.

## Next execution sequence

1. Account holder reviews and obtains access for IndicVoices and VAANI transcription-part first. Kathbath rights must be clarified before use; Numo is an optional read-speech supplement; Shrutilipi is an optional Bengali/Hindi/Odia broadcast-domain supplement, each with separate gated access and source-specific acceptance.
2. Resolve immutable dataset commit SHAs, inspect exact config/split schemas and download sizes, then sample only target-language TRAIN/VALID rows first. For Numo, create a speaker-grouped internal DEV from its one data split.
3. Run the source-specific integrity checks and speaker split audit; publish only aggregate preflight results.
4. Combine only the verified TRAIN partitions into a balanced four-language manifest; keep VALID partitions independent.
5. Add unlabelled VAANI audio only after duplicate, speaker and source-rights checks; pseudo-label TRAIN only.
6. Re-run TinyASR and Pravega teacher quality checks on a stratified gold set for every language before large-scale pseudo-labelling.
7. Only then expand the student training run. Keep the existing free-CPU CTC experiment separate from the actual Zapformer-v10/TDT model plan.

## Sources inspected

- IndicVoices dataset card: https://huggingface.co/datasets/ai4bharat/IndicVoices
- Shrutilipi dataset card and access/metadata status checked 30 December 2026: https://huggingface.co/datasets/ai4bharat/Shrutilipi
- IndicVoices repository: https://github.com/AI4Bharat/IndicVoices
- IndicVoices paper: https://arxiv.org/abs/2403.01926
- VAANI dataset: https://huggingface.co/datasets/ARTPARK-IISc/Vaani
- VAANI transcription-part: https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part
- VAANI project: https://vaani.iisc.ac.in/
- VAANI paper: https://arxiv.org/abs/2603.28714
- Common Voice datasets and access terms: https://common-voice.github.io/common-voice-docs/en/datasets/
- Karya Indic Speech Dataset 2022: https://github.com/karya-inc/dataset-indicspeech-2022
- eQOURSE multilingual speech: https://huggingface.co/datasets/eQOURSE/multilingual-speech
- IndicVoices-R: https://huggingface.co/datasets/ai4bharat/indicvoices_r
- Kathbath: https://huggingface.co/datasets/ai4bharat/Kathbath
- IndicSUPERB/Kathbath license and source: https://github.com/AI4Bharat/IndicSUPERB
- Numo Indic Speech: https://huggingface.co/datasets/psdn-ai/numo-indic-speech


## External source re-check and benchmark lock policy — 30 December 2026

A further source check was completed against the current Hugging Face dataset metadata, the VAANI project pages and Mozilla's Common Voice release notes. This section supersedes any assumption that a public project page or CC BY tag means its audio is immediately accessible.

### VAANI: useful four-language natural-speech source, but still gated

The current Hugging Face metadata for `ARTPARK-IISc/Vaani` and `ARTPARK-IISc/Vaani-transcription-part` reports a CC BY 4.0 licence tag, but both repositories are marked gated. Reading public metadata does not establish that the account has accepted the repository conditions or can read the files. No gate was bypassed and no VAANI audio or transcript rows were downloaded in this review.

The transcription-part page's current published inventory is 2,122.20 hours across 86 languages. Its four target-language entries are 33.43 hours Assamese, 162.42 hours Bengali, 1,003.78 hours Hindi and 51.20 hours Odia (1,250.83 hours combined). These are publisher-reported hours, not a locally audited inventory. The extreme Hindi skew requires language-balanced sampling/caps; raw concatenation would make Hindi dominate.

Keep VAANI as the highest-priority complementary natural-speech source after its access conditions are accepted. Resolve the exact immutable revision and actual language configs/splits first. Use publisher TRAIN only for training and pseudo-labelling; verify speaker identity semantics, audio/text alignment and split overlap locally. Do not pull the whole 244 GB transcription repository by default.

Sources:
- https://huggingface.co/datasets/ARTPARK-IISc/Vaani
- https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part
- https://vaani.iisc.ac.in/

### VAANI Benchmark V1.0: reserve as locked external evaluation

The separate `ARTPARK-IISc/Vaani-Benchmark-V1.0` repository is a distinct held-out `test` collection, gated behind account-holder acceptance, with a CC BY 4.0 metadata tag. Its page-level description reports 25,588 audio segments from 7,698 speakers, while the detailed README summary reports 28,047 segments, 7,737 speakers and about 45.5 hours. The same README confirms three independent human transcriptions per segment and includes Assamese, Bengali, Hindi and Odia. **The segment/speaker counts conflict within the live dataset card**; do not hard-code either count into an experiment or report. After authorised access, freeze the exact repository revision, inspect the four language configs and compute the actual `test` row counts from that revision before a one-time locked evaluation.

This is potentially the strongest external final-evaluation asset in the current source shortlist, but it must **not** be used for router threshold selection, fine-tuning, pseudo-labelling, prompt/decoder tuning, model selection or repeated interim score checks. After all model and routing choices are frozen, obtain access through the account holder's normal acceptance flow, resolve and record the immutable revision, verify the benchmark protocol and permitted use, then run one pre-registered evaluation. Preserve the three reference transcripts as an independent-reference evaluation where permitted; do not silently collapse them to one reference. Do not load benchmark examples into CI or a development manifest.

Source: https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0

### Common Voice 28: useful auxiliary read-speech track, not conversational coverage

Mozilla's current release notes list Common Voice Corpus 28.0 as released on 14 December 2026, with 42,540 total hours and 28,994 validated hours across 296 languages. Current dataset access is through Mozilla Data Collective, not the old direct-download workflow. Treat it as a separate scripted/read-speech track and inspect actual target-language inventory and speaker counts before allocating it to any model mixture.

Before staging Common Voice 28, apply the existing SOVEREIGN historical-exposure guard from PR #23: exclude the previously consumed 454 Common Voice 19 TEST clips and their 287 speakers from any new training, tuning, threshold selection or evaluation. Keep the Common Voice CC0 collection conditions and the prohibition on contributor re-identification in force. Do not infer that the aggregate 296-language count means each of the four target languages has enough validated hours.

Sources:
- https://common-voice.github.io/common-voice-docs/en/datasets/
- https://github.com/common-voice/cv-dataset

### Common Voice Spontaneous Speech v6.0: investigate as a naturalistic supplement

Mozilla Data Collective's 15 December 2026 release announcement lists Spontaneous Speech v6.0 as 89 languages with 91,469 free-form response clips and 304 hours transcribed and validated. This is a more relevant domain candidate for conversational ASR than Scripted Speech v28, but the release announcement does not provide enough evidence to establish the Assamese, Bengali, Hindi and Odia inventories, their validated hours, speaker counts, split structure or licence/access conditions individually.

Before use, inspect the current Mozilla Data Collective release inventory and conditions for each target language. Proceed only where gold transcripts, audio, speaker/group identifiers and usable split semantics are present. Create speaker-grouped TRAIN/DEV partitions from approved training material if the source does not provide a valid speaker-independent split. Keep it separate from Scripted Speech and the Vaani/IndicVoices source buckets until audio-hash overlap, contributor/speaker semantics, transcript quality and licensing are audited. Do not count the 304 validated hours as target-language hours; it is an overall publisher figure.

Source: https://community.mozilladatacollective.com/common-voice-v28/

### eQOURSE: pipeline smoke only

The current `eQOURSE/multilingual-speech` Hub view reports a single `train` split with 168 segment rows across 13 Indian languages, including the four SOVEREIGN targets, and a CC BY 4.0 metadata tag. Its visible examples include telephony/medical-helpline simulations and clean simulated conversations. The record schema includes conversation/recording IDs, speaker labels, segment timestamps and text.

This is too small and scenario-specific to establish language-level WER, speaker-disjoint DEV performance, natural conversational generalisation or useful training scale. A single train split with only 168 rows is not a substitute for speaker-diverse TRAIN/DEV or a locked test set. After provenance, audio rights and annotation alignment are independently checked, it may be used only as a bounded ingestion/segmentation/format smoke test. Keep any such result labelled as a simulated-call pipeline check, not an ASR benchmark.

Source: https://huggingface.co/datasets/eQOURSE/multilingual-speech

### Kathbath remains blocked pending rights reconciliation

The current Hub card metadata and linked IndicSUPERB README still expose a licence/provenance ambiguity: the Hub metadata is tagged CC BY 4.0, while the project README describes CC0 packaging and notes that underlying text is sourced from IndicCorp, which the publisher does not own. Kathbath also lacks Assamese. Do not promote it into the SOVEREIGN training mixture until the rights holder clarifies the underlying audio/text rights and allowed downstream use in writing.

Sources:
- https://huggingface.co/datasets/ai4bharat/Kathbath
- https://github.com/AI4Bharat/IndicSUPERB

### Current acquisition priority and decision gates

| Priority | Source | Role | Decision |
|---|---|---|---|
| 1 | IndicVoices | Four-language gold natural-speech backbone | Access-gated; account holder accepts terms, then freeze revision and audit |
| 2 | VAANI transcription-part | Complementary transcribed spontaneous/prompted speech | Access-gated; balance language sampling and verify splits |
| 3 | Common Voice 28 | Auxiliary scripted read-speech | Use only as separate track after MDC access and PR #23 exposure guard |
| 4 | eQOURSE | Ingestion/segmentation smoke test | Optional only; no quality or generalisation claims |
| Final only | VAANI Benchmark V1.0 | External locked evaluation | Keep closed until model, decoder and router are frozen |
| Blocked | Kathbath | Potential BN/HI/OD supervised supplement | No training until CC0/CC BY/source-text rights are clarified |

The current account's successful retrieval of public repository metadata is **not** proof of gated dataset acceptance. The next real-data milestone remains an access and schema check followed by a local integrity audit. No audio, transcript values, credentials, speaker identifiers or benchmark examples were accessed or included in this source review.



### Benchmark-card discrepancy and Common Voice Spontaneous v6 clarification — 30 December 2026

A live re-check found that the Vaani Benchmark V1.0 Hub page gives two different totals within its own current card: the top-level benchmark description says 25,588 segments / 7,698 speakers, while the detailed README summary says 28,047 segments / 7,737 speakers / approximately 45.5 hours. The README confirms three independent human references per segment and a publisher `test` split. This conflict is now explicitly recorded above. Treat the row count as unresolved until the exact gated revision and actual four-language config counts have been read from the authorised dataset; never infer or silently pick one total.

The Common Voice Spontaneous Speech v6.0 release is also now included as a candidate to investigate separately from scripted v28. Mozilla's release announcement reports 91,469 free-form clips across 89 languages, of which 304 hours are transcribed and validated. Target-language hours and speaker/split structure remain unverified; it is not yet approved as a SOVEREIGN source.


### eQOURSE structure correction: segment annotations reference shared recordings

The live Dataset Viewer inspected on 30 December 2026 exposes one publisher split, train (168 rows), not separate TRAIN and DEV partitions. Its visible schema includes segment_id, recording_id, audio_file, language, speaker_id, speaker_role, start_time, end_time, start_seconds, end_seconds, duration_seconds, transcript, domain, collection_method, sample_rate, channels, bit_depth and source_recording.

Rows are time-aligned utterance segments cut from shared source recordings (the viewer shows multiple segments for the same recording and reused speaker IDs). Therefore, a correct local ingestion path must:
- download only the required source recording files after rights and provenance review;
- crop each hypothesis to the row's start_seconds/end_seconds, not transcribe the full recording once per utterance;
- keep all segments from a source recording in one partition;
- derive HMAC speaker IDs from a recording-scoped speaker key if speaker IDs are local to each recording; and
- drop gender, age, region, accent/dialect and other unnecessary descriptive fields from the SOVEREIGN manifest.

The single train split and apparently small recording inventory are not enough to assume a valid speaker-disjoint TRAIN/DEV experiment. Until recording-level inventory demonstrates multiple independent recordings per target language, this source is restricted to ingestion/segment-cropping and unscored recogniser smoke tests. It cannot support a WER improvement claim or final evaluation. The generator's timed-segment support and recording-level split rejection are implemented on the selective-escalation research branch; run only after using a locally approved source manifest.



## Segment-aware manifest integrity and recording-level split guard — 30 December 2026

The first-stage local manifest auditor now accepts timed utterance segments inside shared source recordings. It accepts either `audio_start_seconds` / `audio_end_seconds` or the source aliases `start_seconds` / `end_seconds`, requires both finite non-negative bounds, checks the segment duration against the supplied duration (maximum tolerance: 20 ms or 1% of segment duration), and emits canonical offset names.

Every source row may carry `recording_id` and, where a trusted cross-corpus recording registry exists, `recording_namespace`. The auditor HMACs this identity with the same local secret-key boundary used for speaker tokens. Raw recording IDs and namespaces are not written to the cleaned manifest. Rows with the same recording HMAC may not cross TRAIN/DEV, even if their speakers and extracted clip files differ. It independently rejects one local source audio path used across both splits, protecting against inconsistent recording IDs. Without explicit recording metadata, the relative source audio path is used as the recording identity fallback.

This change still does not download audio, inspect actual waveform boundaries, verify a publisher's license, or claim that a corpus has enough independent recordings. It validates source-manifest metadata only; waveform crop bounds are checked later by the pinned local recogniser runner. All regression tests use synthetic fixtures.


## Direct hand-off contract for the hypothesis generator — 30 December 2026

The cleaned local manifest now includes downstream aliases: `clip_id` is the unique clip SHA-256, `reference_gold` carries the NFC-normalized transcript, and `reference_source` mirrors the gold/pseudo provenance label. The existing `transcript` fields remain for corpus-audit workflows. Human-gold TRAIN/DEV rows therefore have the field names expected by the local hypothesis generator without manual transcript copying or row-level editing. Pseudo rows retain their explicit `pseudo` label and remain rejected by the hypothesis generator's human-gold-only gate.


## Official IndicVoices raw-archive route and bounded acquisition sizing — 30 December 2026

A second official distribution path was verified so the project is not blocked on the Hugging Face browser session alone. The upstream [AI4Bharat/IndicVoices README](https://github.com/AI4Bharat/IndicVoices) links its data-download page and documents the paired full-recording `.wav` + `.json` archive format. The README's IndicASR preparation notes state that the versioned language archives are distinct subsets (the published instructions mention v1–v5) and that all required versions must be combined for a full-language corpus. It documents a preprocessing step that chunks utterances using the annotation's `verbatim[].start` / `end` times, preserves `verbatim` and `normalized` text, and builds separate TRAIN and VALID manifests. The upstream config sets `test_ds.manifest_filepath: null`; the raw workflow need not open publisher TEST.

The linked E2E Networks object-store listing is publicly readable at:

`https://iv-release.objectstore.e2enetworks.net/?list-type=2&prefix=dmu_release%2F&max-keys=1000`

The live listing was inspected by version prefix on 30 December 2026. For the four SOVEREIGN target languages, 46 archive objects were listed (23 TRAIN and 23 VALID). TRAIN archive version coverage is Assamese v1–v5; Bengali v1–v6; Hindi v1–v6; and Odia v1–v6. No Assamese v6 object appeared in the listing. The bucket contains v1–v4 objects dated 10 July 2025, v5 objects dated 9 March 2026, and v6 objects dated 11 June 2026. Object-store listing metadata gives the following aggregate compressed object sizes:

| Language | TRAIN archives | TRAIN compressed size | VALID archives | VALID compressed size |
|---|---:|---:|---:|---:|
| Assamese | 5 | 193.50 GiB | 5 | 1.79 GiB |
| Bengali | 6 | 147.14 GiB | 6 | 1.17 GiB |
| Hindi | 6 | 179.44 GiB | 6 | 1.74 GiB |
| Odia | 6 | 169.94 GiB | 6 | 1.23 GiB |
| **Total** | **23** | **690.03 GiB** | **23** | **5.93 GiB** |

These are compressed archive-object sizes from the listing, not extracted audio sizes, hours, row counts, or a proof of split/speaker independence. A bounded first-format probe could use the four v1 VALID archives, totalling 928,416,880 bytes (0.865 GiB compressed), then verify actual archive members, JSON schema, audio pairing, sample rate, segment timing, language tags, transcript fields and recording/speaker grouping. That is only a v1 subset, not the complete current VALID inventory. The full four-language VALID archive set is about 5.93 GiB compressed. The four-language TRAIN archives total about 690.03 GiB compressed; do not launch a full download on a constrained Kaggle runtime.

### Current Hugging Face metadata cross-check

The public Hub API currently identifies dataset revision `c96f9088f138cf89d419da7e8e643e1f05c00a87` (last modified 15 June 2026), with gated mode `auto`. Its public card metadata reports the following per-config split counts:

| Config | TRAIN rows | VALID rows |
|---|---:|---:|
| Assamese | 469,187 | 5,062 |
| Bengali | 335,367 | 4,009 |
| Hindi | 445,160 | 5,530 |
| Odia | 394,263 | 5,245 |
| **Total** | **1,643,977** | **19,846** |

These are current public metadata counts, not a successful read of gated rows or downloaded parquet. The Hub API still reports the repository as gated; public metadata and the public raw-archive object listing do not constitute proof that a given account has accepted every current access condition. The object-store route is linked from the upstream publisher repository, not an unofficial mirror, but retain the published CC BY 4.0 attribution and comply with the dataset's current conditions.

### Approved next step and integrity boundaries

1. Start with only the four v1 VALID archives (0.865 GiB compressed) as a raw-format and decode smoke test; do not treat that subset as the complete VALID split or as a benchmark.
2. Inventory archive members before extraction. Accept only expected language/version/VALID paths, reject path traversal and duplicate members, and extract into a private local workspace.
3. Parse paired JSON annotations and source audio locally. Crop segments using their source `verbatim` time boundaries only after checking finite ordered offsets, recording duration and sample-rate conversion. Keep all segments from one source recording together.
4. Export only the required fields: source revision/provenance, language, publisher split, relative audio path, clip SHA-256, duration/segment offsets, selected human-gold reference, speaker ID and source recording ID. Do not export demographics, raw speaker identifiers, or unsanitized transcript variants to public artifacts.
5. Run the existing local manifest auditor with an appropriate full 40-character source commit SHA and a private HMAC key. Preserve publisher TRAIN/VALID labels. Do not move VALID into training; do not read publisher TEST.
6. Only after the smoke test passes should a separate storage/compute plan be made for any TRAIN acquisition. The roughly 690 GiB compressed four-language TRAIN inventory is not a practical default download for Kaggle.

No archive object, audio waveform, transcript row, speaker identifier, or gated parquet row was downloaded or inspected during this metadata-only check. The SOVEREIGN synthetic CI results remain synthetic-only; no WER, model-quality, data-quality or training-readiness result is claimed.


## Bounded raw-archive execution tool — 30 December 2026

Added a standalone CPU-only runner at `experiments/preflight_indicvoices_raw_archives.py` and a Kaggle notebook at `experiments/kaggle_indicvoices_raw_archive_preflight.ipynb`. This is the direct publisher-storage alternative to the gated Hub-row notebook and does not require an HF token.

The runner has a fixed allow-list of only:
- `v1_Assamese_valid.tgz`
- `v1_Bengali_valid.tgz`
- `v1_Hindi_valid.tgz`
- `v1_Odia_valid.tgz`

The four pinned objects total **928,416,880 bytes (0.865 GiB compressed)**. Before downloading, the runner checks each object's HTTP status, byte length, ETag and Last-Modified against the values recorded from the publisher's object listing. It stops if any metadata changes. The 1,000,000,000-byte cap in the Kaggle notebook prevents an accidental expansion of the allow-list.

Archive processing is streaming and does not extract the corpus wholesale. It rejects absolute/parent-traversal paths, symlinks/hardlinks and unexpected member types/extensions; reads recording JSON annotations locally; requires exact WAV/JSON stem pairing; validates non-empty `verbatim` / `normalized` arrays and finite ordered segment boundaries; and checks a bounded sample of up to eight paired audio recordings per language by decoding one second of waveform frames. For each decoded sample it checks that the annotation's maximum segment end does not exceed the source recording duration. It reports sample rates and channels, aggregate recording/segment/speaker counts, and archive SHA-256 hashes. It does not print raw speaker IDs, transcript text, recording names, or audio values. The retained archives and report remain in the private Kaggle working directory.

The notebook installs only the small `soundfile` reader, asks for no GPU, and does not access any publisher TEST object or any TRAIN object. It writes `indicvoices_v1_valid_preflight.json` for transfer back into the local SOVEREIGN audit workflow.

### Validation boundary

Added synthetic archive fixtures covering successful WAV/JSON pairing, bounded WAV decoding, speaker/identifier redaction, missing/extra pairs, invalid time ranges, audio-duration overrun, unsafe tar paths and unexpected file types. Notebook JSON/Python compilation is also checked in CI. These tests do not download source archives and are not real-data results.

The current ChatGPT execution container could not resolve external DNS, so the four v1 VALID objects were **not** downloaded or decoded in this environment. The remote Kaggle notebook is ready, but its live execution and the real-data aggregate report remain pending a Kaggle CPU session with Internet enabled. No WER, dataset-quality or speaker-disjointness claim is made from the synthetic tests.


## Empirical TRAIN/VALID speaker-overlap result — 30 December 2026

The bounded raw-archive TRAIN pilot and full matching v1 VALID inventory comparison have now been run on the official publisher object store. This section supersedes any assumption that publisher v1 VALID is automatically speaker-disjoint.

### Bounded TRAIN prefix result

The workflow used HTTP 206 byte ranges and read no more than 64 MiB per language (256 MiB total cap). It stopped after 32 distinct speakers where possible; Odia reached its prefix cap first.

| Language | Compressed TRAIN bytes read | Complete WAV/JSON pairs | Distinct TRAIN speakers sampled | Annotation segments | Sample WAV decode |
|---|---:|---:|---:|---:|---:|
| Assamese | 23,068,672 | 32 | 32 | 632 | 8/8 |
| Bengali | 31,457,280 | 32 | 32 | 700 | 8/8 |
| Hindi | 36,700,160 | 32 | 32 | 776 | 8/8 |
| Odia | 67,108,864 | 52 | 11 | 298 | 8/8 |

The full four v1 TRAIN objects sum to 83,722,705,075 bytes (about 77.97 GiB) compressed. The run read 158,334,976 bytes (151 MiB) total, not the full archives.

### Complete v1 VALID comparison

The matching v1 VALID archives were fully scanned for annotation speaker identities and exact WAV hashes:

| Language | VALID recordings | VALID distinct speakers | VALID segments |
|---|---:|---:|---:|
| Assamese | 62 | 54 | 446 |
| Bengali | 104 | 91 | 547 |
| Hindi | 106 | 81 | 558 |
| Odia | 120 | 97 | 347 |

### Measured overlap

| Language | TRAIN speakers also found in VALID | Exact WAV hash duplicates |
|---|---:|---:|
| Assamese | 1 of 32 | 0 |
| Bengali | 3 of 32 | 0 |
| Hindi | 9 of 32 | 0 |
| Odia | 1 of 11 | 0 |

**Decision:** v1 VALID is not treated as speaker-independent DEV for SOVEREIGN model selection or promotion. The result is based on a bounded TRAIN prefix, so it does not estimate the complete global overlap rate. It is nevertheless sufficient to reject the assumption of zero overlap. Preserve publisher VALID as a separately labelled comparison set, not a speaker-independent DEV set. No publisher TEST was requested.

### Internal speaker-group DEV construction

The repository now includes `experiments/build_speaker_group_holdout.py`. This utility takes a protected local TRAIN-only JSONL and assigns whole speakers—not clips—to a deterministic internal DEV holdout using a keyed HMAC ranking. Its default target is 10% of unique speakers per language (bounded to leave at least one speaker in both TRAIN and DEV). The same `SOVEREIGN_SPEAKER_HMAC_KEY` must be used by the builder and `experiments/audit_indic_speech_manifest.py`.

- It rejects VALID/TEST rows as input; only source TRAIN rows are accepted.
- All clips for a speaker remain on the same side of the split.
- Use `speaker_namespace` only when the sources genuinely share a trusted speaker-ID registry.
- The split output remains a protected local manifest containing raw speaker IDs, transcripts and local audio paths. The aggregate summary contains counts only.
- Run the existing manifest auditor after splitting; it additionally checks exact clip hashes, source-recording HMAC overlap, source audio path overlap and speaker HMAC overlap.
- Synthetic tests cover deterministic repeatability, whole-speaker grouping, TEST/VALID rejection, low speaker-count failure and downstream auditor compatibility.

GitHub Actions [run #52809943284](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52809943284) passed the new split-builder tests, existing manifest auditor tests and archive safety tests.

**Important limitation:** the deterministic split utility has passed synthetic tests but has not yet been run on a complete private four-language TRAIN manifest. The bounded prefix experiment also did not retain source audio or manifest rows, and it did not train a model. A representative authorised TRAIN acquisition, local split, and full manifest audit remain the gate before serious training.

Detailed evidence: [SOVEREIGN IndicVoices v1 TRAIN prefix and leakage results](https://github.com/Prakash-codeMaker/AI-ML-Files/blob/sovereign-natural-speech-data-plan-2026-12-30/docs/SOVEREIGN_INDICVOICES_V1_TRAIN_PREFIX_AND_LEAKAGE_RESULTS_2026-12-30.md). Workflow: [bounded TRAIN prefix and VALID leakage check](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52809192725).


## Private bounded v1 TRAIN sample preparation — 30 December 2026

Added a local-only clip-level sample preparation tool, `experiments/prepare_indicvoices_train_sample.py`, and a runbook at `docs/SOVEREIGN_INDICVOICES_PRIVATE_BOUNDED_TRAIN_SAMPLE_PLAYBOOK_2026-12-30.md`.

- Defaults to 128 MiB compressed prefix per language / 512 MiB total across Assamese, Bengali, Hindi and Odia; no full TRAIN archive is downloaded.
- Reads only the official v1 TRAIN object prefixes, validates pinned ETag/Last-Modified/Content-Range metadata, and independently caps bytes consumed.
- Creates a keyed HMAC-ranked speaker sample, extracts normalized gold transcript segments into PCM WAV clips, and emits a private row-level manifest plus an aggregate-only report.
- Rejects unsafe archive members and malformed annotations, skips overlong or out-of-bounds segments without silently trimming them, hashes each emitted clip, and retains source-recording identity for the later leakage audit.
- The existing speaker-group builder and auditor run next with the same private HMAC key. The auditor now accepts a documented source-object-manifest SHA-1 revision fingerprint scheme in addition to Git commit SHA-1.
- Added synthetic fixture coverage for bounded reads, tar extraction/pairing, clip boundary preservation, unsafe paths and annotation alignment. CI workflow includes the new tests. `.gitignore` now blocks the private data directory and row-level manifest outputs.

This is a reproducible preparation path only. It has **not** been run against real TRAIN audio in this change; its tests use synthetic WAV/tar fixtures. It does not access publisher VALID or TEST, does not start model training, and does not claim a WER/CER result. The sample remains prefix-bounded and must not be described as representative of the complete source corpus.

The first CI attempt exposed and fixed an auditor aggregation-scope bug for the optional source-object revision scheme. The corrected head passed [workflow run #52813962733](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52813962733): compilation plus 10 notebook-safety tests, 8 raw-archive tests, 23 auditor tests, 5 speaker-group holdout tests and 6 new sample-preparer tests. All tests are synthetic fixtures; no data archive was fetched by CI.

## First real bounded TRAIN sample, speaker DEV split and integrity audit — 31 December 2026 IST

The ephemeral CPU workflow [#52815980590](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52815980590) successfully ran the new private sample-preparation script, the HMAC-ranked whole-speaker split builder and the local manifest auditor.

- Read exactly 128 MiB of official v1 TRAIN prefix for each target language (512 MiB total); HTTP 206 range responses verified.
- Extracted 2,670 unique normalized gold clip rows from 107 sampled speakers and 124 unique source recordings (218,319,814 bytes of clip audio).
- Internal 10% speaker-grouped DEV: 260 clips / 0.3149 hours; TRAIN: 2,410 clips / 2.8886 hours.
- Manifest auditor passed with zero TRAIN/DEV speaker overlap in all four languages, zero source-recording overlap, zero source-path overlap and zero duplicate clip hashes.
- No publisher VALID or TEST was requested. No training job was started.
- Only aggregate JSON summaries and attribution were uploaded. Raw audio, transcripts, speaker IDs, row-level manifests and the HMAC key remained under the ephemeral runner's temporary directory and were removed at job exit.

**Critical adequacy limitation:** Odia provided only 11 speakers within its first 128 MiB prefix; its DEV holdout is one speaker, two clips and 0.0029 hours (about 10.4 seconds). This passes the structural integrity auditor but is not a usable Odia model-selection set. Assamese, Bengali and Hindi DEV are also small (0.0621 / 0.1119 / 0.1380 hours respectively). This result validates the real-data ingestion and split pipeline, not corpus representativeness or model readiness.

Detailed results: [SOVEREIGN IndicVoices v1 TRAIN bounded sample, split and audit](https://github.com/Prakash-codeMaker/AI-ML-Files/blob/sovereign-natural-speech-data-plan-2026-12-30/docs/SOVEREIGN_INDICVOICES_V1_TRAIN_BOUNDED_SAMPLE_SPLIT_AUDIT_2026-12-31.md).
