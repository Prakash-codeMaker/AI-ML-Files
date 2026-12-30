# SOVEREIGN Micro — IndicVoices corpus plan for Zapformer/TDT

Date: 30 December 2026
Status: corpus research and split-contract correction; no gated dataset audio has been downloaded by this work.

## Why this corpus

AI4Bharat's IndicVoices is a better natural-speech training foundation than the tiny FLEURS-only CTC pilot. The dataset card describes read, extempore and conversational speech and exposes transcript, duration, speaker ID, scenario and task metadata. It is published under CC BY 4.0. Access is gated and requires the account holder to have Hugging Face access.

The card reports 23.7K hours across 22 languages (8% read, 76% extempore, 15% conversational), with 11.2K hours transcribed as of 23 December 2025. These are whole-dataset totals, not per-language transcribed-hour counts.

## Four-language dataset-card counts

The current Hugging Face dataset-card metadata lists:

| Language | TRAIN examples | VALID examples |
|---|---:|---:|
| Assamese | 469,187 | 5,062 |
| Bengali | 335,367 | 4,009 |
| Hindi | 445,160 | 5,530 |
| Odia | 394,263 | 5,245 |
| **Total** | **1,643,977** | **19,846** |

These are row counts, not verified hours. The dataset schema contains `audio_filepath` (Audio), `text`, `duration`, `speaker_id`, `scenario`, `task_name`, and additional demographic/geographic metadata. Do not assume all 23.7K hours are transcribed or that these four language subsets have equal recording conditions.

## Access, versioning and privacy

1. The dataset is gated. Obtain access with the user's own Hugging Face account and review CC BY 4.0 attribution obligations.
2. Use the pinned full IndicVoices dataset commit `c96f9088f138cf89d419da7e8e643e1f05c00a87` (the full commit behind the current dataset-card README snapshot retrieved on 30 Dec 2026). Never use the moving `main` alias or abbreviated `c96f908` as a manifest revision.
3. Use `HF_TOKEN` only from a local environment variable or an approved private secret. Never commit it, print it, or upload it.
4. HMAC the source `speaker_id` with a private project key. Do not store raw speaker IDs, demographics, district, state, area or occupation in public artifacts.
5. Hash exact audio bytes. Preserve dataset ID, full revision, license source, language, task/scenario and duration in local manifests.

## Split contract — corrected

- IndicVoices optimization and pseudo-label source: `train` only.
- IndicVoices development source: `valid` only.
- FLEURS optimization source: `train` only.
- FLEURS development source: `validation` only.
- Both `valid` and `validation` are forbidden for pseudo-labelling and optimization. The IndicVoices held-out split is literally named `valid`; do not relabel it as `dev` or allow the pseudo-label script to ingest it.
- Audit HMACed speaker overlap between each source's train and development split before claiming speaker-disjoint evaluation. If overlap exists, hold out complete speakers from training or construct a new development set from TRAIN before any teacher inference.
- The current IndicVoices card advertises only `train` and `valid`; do not invent a publisher TEST split.

## First ingestion sequence

1. Metadata-only preflight at revision `c96f9088f138cf89d419da7e8e643e1f05c00a87`: validate four lowercase config names and schema; count rows and speakers; report duration, scenario/task distributions; measure train/valid speaker overlap; no audio decoding or export.
2. Bounded sample: select a deterministic, speaker-balanced subset of TRAIN, capped per speaker and stratified across available scenario/task labels. Confirm local disk and GPU staging capacity before increasing the cap.
3. Audio preparation: materialize only selected audio; convert to mono 16 kHz; verify decode, duration and SHA-256; keep source audio private.
4. Gold manifests: produce upstream TinyASR JSONL/Lhotse train inputs with human reference text intact. Never overwrite gold text with teacher output.
5. Pseudo-label manifests: separate files from gold; apply teacher qualification by language/domain. No IndicVoices VALID rows may enter this step.
6. TDT training: use the pinned upstream Zapformer-v10/TDT trainer, not the failed from-scratch BiGRU/CTC pilot. Run C6 control and Micro-v0 candidate, first with dry-run and a small GPU smoke test.

## Teacher acceptance cautions

IndicContextEval's completed matched run showed TinyASR INT4 macro native WER 20.98% versus Pravega 18.30%; Hindi was 25.00% versus 16.31%. Therefore do not use TinyASR Hindi transcripts as natural-speech pseudo targets in the first IndicVoices corpus. Keep Hindi gold-only until an independent Hindi conversational DEV qualification supports a teacher. For Assamese, Bengali and Odia, use per-language/domain filtering and hidden-gold audits; agreement is a noise filter, not truth. Keep the CTC negative-control branch separate from the TDT training path.

## Compute boundary

Free CPU workflows can validate schema, split contracts, manifests, tokenizer/config compatibility and dry-run commands. The upstream training guide requires CUDA, matched PyTorch/torchaudio/k2 and icefall for real Zapformer/TDT training. No paid GPU compute is authorized here. No actual Zapformer/TDT checkpoint, parameter count, TZF export size or model-quality improvement is claimed by this plan.

## Source references

- Dataset card and metadata: https://huggingface.co/datasets/ai4bharat/IndicVoices
- Dataset paper: https://arxiv.org/abs/2403.01926
- Official TinyASR training guide: https://huggingface.co/TelegramMessenger/TinyASR/blob/main/train/README.md
- Upstream code/config snapshot used for this project is separately pinned in the SOVEREIGN Micro config; verify its exact commit before training.


## Verified upstream recipe pin

The CPU-only source preflight [#52752668287](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52752668287) passed against TinyASR revision `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. It verified the official C6 recipe at `train/recipes/zapformer_c6.json`, plus `train/run.py`, `train/prepare_cuts.py`, tokenizer/export scripts and the Zapformer/TDT source trees (22 Zapformer Python files; 15 TDT-related files). The preflight downloaded source files only; it fetched no model weights or dataset audio.

## Metadata-only local preflight utility

The new `experiments/audit_indicvoices_metadata.py` script audits the exact pinned dataset without selecting the audio column. It requires `HF_TOKEN`, a 32-byte `SOVEREIGN_SPEAKER_HMAC_KEY`, and a full immutable `--revision`. It scans `train` and `valid` and emits local aggregate counts, duration buckets, task/scenario distributions and per-language HMAC speaker overlap only. It writes no transcript values, raw speaker IDs or audio. Unit tests run in GitHub CI without accessing the gated dataset. See the runbook for invocation.


## Verified Micro-v0 recipe overlay and scratch path

The upstream-compatible recipe file is `experiments/configs/sovereign_tinyasr_micro_v0_recipe.json`. Its structure is validated against the pinned upstream C6 recipe. The latest successful preflight [#52756111679](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52756111679) confirmed that only five encoder args differ; 42 others, TDT durations/chunk sizes/left contexts, tokenizer size (1024) and C6 environment settings are preserved.

Upstream `train/run.py` explicitly supports scratch training: omit `--init` and pass `--start-step 0`. The stock `finetune.sh` wrapper is not suitable for this use because it requires a matching float32 `INIT_CKPT` and defaults to start step 1000. Use the direct run.py path documented in the Micro training runbook. The source/recipe check has passed, but no actual training/dry-run with CUDA, k2, icefall or local cuts has been executed here.


## Direct upstream command-generation check

CPU preflight [#52757237178](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52757237178) ran the pinned `train/run.py --dry-run` using placeholder data/tokenizer/mix/dev paths and an 8-step scratch command. It successfully generated the expected Zapformer-v10 TDT command with four languages, `--start-batch 0`, all Micro encoder/TDT settings and the expected Lhotse mix/dev paths, without `--init` or `--v5-init`. Because `--dry-run` returns before file-existence checks and trainer launch, this is a command-generation check only—not a real data dry-run, CUDA test or training result.

## Deterministic speaker-balanced TRAIN row plan — 30 Dec 2026

Added `experiments/plan_indicvoices_train_sample.py` as a metadata-only first-stage sampler. It scans only the pinned `train` split for each of the four language configs, projects `text`, `duration`, `speaker_id`, `scenario` and `task_name`, and never selects the audio column. Transcript text is inspected only to reject empty labels and is not emitted. The sampler selects at most 64 HMAC-ranked speakers per language and at most 8 deterministically HMAC-ranked clips per selected speaker (up to 2,048 planned rows total).

The private output contains row indexes, durations, scenario/task labels and keyed speaker HMACs, but no raw speaker IDs or transcript values. The row indexes are only valid for the exact dataset commit, language config, `train` split, default unshuffled stream order and recorded `datasets` library version. This is a selection plan only; it is not an audio export, a 16 kHz manifest or Lhotse cuts. The next materialization stage must independently verify that exact row-order contract before using the plan.

CPU workflow [#52759597541](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52759597541) passed the new planner's syntax compilation and four synthetic unit tests, without accessing gated IndicVoices, downloading audio, reading real transcript rows, or starting training. The branch and PR remain draft.

## Full-length archive sidecar path — 30 Dec 2026

To avoid guessing how Hugging Face streaming row indexes map to the separately distributed full-length recordings, the actual audio-preparation route now samples directly from the official archive sidecars. The HF metadata-only row-index planner remains a diagnostic tool; do not use its row indexes as archive filenames or audio joins.

The dataset card states that full audio is provided as incremental, non-overlapping `v1`–`v5` archives, each with a matching JSON metadata/annotation sidecar per audio recording. AI4Bharat's public IndicVoices preparation code confirms the concrete sidecar contract: top-level `speaker_id`, `scenario`, `task_name`, paired `verbatim` and `normalized` segment arrays, segment start/end offsets, and normalized text. It pairs each JSON with a same-basename WAV or FLAC recording.

New local tool: `experiments/prepare_indicvoices_archive_sample.py`. It enumerates only `<Language>/v1..v5/train/` for Assamese, Bengali, Hindi and Odia; it never traverses `valid` or `test` directories. It deterministically selects a maximum of 64 speakers × 8 eligible clips per language using keyed HMAC ranks, drops empty/invalid/out-of-range segments and the publisher-side excluded speaker marker, then uses FFmpeg to transcode only selected clips to mono 16 kHz PCM16 WAV. It checks the output sample rate, channels, sample width and duration and computes SHA-256 for materialized audio. It writes paired local manifests: the exact pinned TinyASR `prepare_cuts.py` input contract (`audio`, `text`, optional `id`/`duration`) with extra language/sample/HMAC metadata, plus a SOVEREIGN gold manifest with audio hash, `train` split, language, speaker HMAC, `archive-vN` provenance and the gold transcript. Raw speaker IDs, demographics and source audio paths are never written. Transcript values are written only to the user's local manifests, where they are required for ASR training.

The archive versions actually scanned are recorded per language in `summary.json`. A limited archive version set is permitted for a smoke sample; full archive coverage requires v1–v5 for each language. The script refuses output inside the Git repository or source archive tree and refuses overwriting an existing output directory. It does not download archives itself.

After materialization, the sample builder emits paired manifests: the exact pinned TinyASR `prepare_cuts.py` shape (`audio`, `text`, optional `id`/`start`/`duration`) and the separate SOVEREIGN gold contract (sample-relative audio path, audio SHA-256, language, `train` split, speaker HMAC, archive release provenance, license, exact original source transcript and target transcript). The `audio` path is relative to the JSONL manifest's parent directory, matching pinned `prepare_cuts.py`. The training target whitespace-normalizes the source text and appends TinyASR v5's terminal double-quote EOU marker exactly once; `source_text` retains the original sidecar string and `eou_marker_added` records the transformation. Validate them with `experiments/validate_indicvoices_archive_sample.py` before conversion. The pinned upstream Lhotse converter reads `row['audio']` and `row['text']`, verifies mono 16 kHz audio, builds a Lhotse `CutSet`, and optionally writes a one-language mix file. The separate `experiments/build_indicvoices_tokenizer_text.py` validates the paired sample and writes one private gold-TRAIN transcript line per utterance for each language; the pinned SentencePiece trainer then creates 1024-piece BPE tokenizers in `TOK_DIR/LANGUAGE`. The pseudo-label CLI now defaults to Assamese, Bengali and Odia only; Hindi remains gold-only. The first sample remains a pipeline smoke test, not the final corpus, and no actual archive was downloaded or processed by CI.

CI history: workflow [#52761030513](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52761030513) first identified a defect in the synthetic test WAV writer. The fixture was corrected and [#52761087225](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52761087225) passed all archive-preparation tests. The follow-up [#52761200497](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52761200497) passed the TRAIN-only traversal/version-reporting checks, and final full CPU preflight [#52761613220](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52761613220) passed all suites including the all-five-archive coverage gate and synthetic end-to-end manifest test. No real archive/audio was accessed by CI.

## Pinned Lhotse and SentencePiece handoff — 30 Dec 2026

CPU source audit [#52777757728](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52777757728) inspected the actual `prepare_cuts.py` and `train_tokenizer.py` at TinyASR revision `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. The converter docstring explicitly requires JSONL `{audio, text, optional id/start/duration}`; it checks 16 kHz mono audio and writes Lhotse cuts. The tokenizer consumes one UTF-8 transcript per line and trains SentencePiece BPE at size 1024 with identity normalization, byte fallback disabled and digit splitting enabled.

Added `experiments/validate_indicvoices_archive_sample.py` to validate the paired manifest fields, split, archive release, transcript/audio correspondence, audio hash, sample count, waveform format and path containment before Lhotse conversion. Added `experiments/build_indicvoices_tokenizer_text.py` to build private, one-transcript-per-line text files from validated gold TRAIN only; it does not print transcripts or speaker identifiers.

The pseudo-label CLI defaults to Assamese, Bengali and Odia; Hindi is excluded and remains gold-only until a separate natural-speech Hindi DEV qualification passes. Source inspection was added to `experiments/validate_tinyasr_upstream_training_snapshot.py` so future upstream changes to the converter or tokenizer input contract fail the preflight rather than silently breaking this pipeline.

Final source-contract hardening passed in [CPU workflow #52779096419](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52779096419). The validator now fails closed unless the pinned upstream `prepare_cuts.py` contains the `audio`/`text` Lhotse conversion contract and the pinned tokenizer contains the exact SentencePiece BPE options used by this runbook. The same workflow compiled all changed tools and passed all existing and synthetic data-pipeline tests.

All these validations use synthetic sidecars/audio or inspect public pinned training source only. They do not access gated IndicVoices records or archives, do not print/collect user credentials, and do not start a model-training process.

## v5 end-of-utterance and language-block tokenizer contract

The pinned `train/support/v5tok.py` reserves shared token ID 12 for the end-of-utterance marker and interprets a trailing double quote as that marker. The archive preparation tool and accepted pseudo-label targets now append that quote exactly once where it is absent, while teacher agreement is evaluated on the original teacher hypotheses. The gold manifest retains both `source_text` and the final training `text` and records whether the marker was added.

The same source wrapper loads `TOK_DIR/<language>/tokenizer.model` for each language and maps each language's 1024 SentencePiece IDs into its own disjoint global token block after the shared special-token block. The pinned `train/run.py` explicitly sets `V5_LANGS` from the `--langs` argument and `V5_TOK_SIZE` from the recipe's `tokenizer_size`. Therefore the immutable order `as,bn,hi,or` must be used consistently in the model config, tokenizer directories and every training invocation; do not reorder the languages after tokenizer or checkpoint creation.

Source-audit workflow [#52779905491](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52779905491) inspected the actual `v5tok.py` and confirmed this language-block/EOU convention, as well as the launcher wiring. The next preflight hardens these exact source assertions and synthetic EOU tests.

## Final manifest portability and transcript-provenance checks

The pinned upstream converter resolves `row['audio']` relative to the input JSONL's parent, so the generated TinyASR manifest now uses sample-relative `audio` paths rather than machine-specific absolute paths. The validator independently confirms both manifests use the same safe relative path and that it resolves inside the sample output.

`source_text` now preserves the original normalized sidecar string exactly. The final model target is derived separately: collapse CR/LF and repeated whitespace, then append the v5 EOU double-quote marker exactly once if absent. The validator re-derives and verifies that transformation and the manifest records `eou_marker_added` for auditing.

CPU workflow [#52781838189](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52781838189) passed all suites for the final code state, including the v5 EOU transformation and validation tests, source-text retention, paired manifest checks, archive preparation with synthetic FFmpeg, tokenizer text extraction, pinned Lhotse/tokenizer/v5tok source audit, Hindi pseudo-label exclusion and no-training/no-paid-compute assertions. This is implementation validation only; no real corpus records or archives were accessed and no model was trained.

## Four-language Lhotse/tokenizer bundle gate

Added `experiments/validate_indicvoices_training_bundle.py`. After the pinned `prepare_cuts.py` has generated `train_<language>.jsonl.gz` and `mix_<language>.json` for each language, and the four upstream SentencePiece models are present under `TOK_DIR/{as,bn,hi,or}/tokenizer.model`, this validator:

- Matches every Lhotse cut ID, single supervision, transcript, language and duration to its exact TinyASR gold TRAIN input row.
- Verifies the per-language mix JSON points to exactly its corresponding cut manifest, then creates `cuts/mix.json` with exactly four inputs.
- Loads all four tokenizer models using SentencePiece, checks 1,024 pieces and the defined EOU quote symbol, and enforces `as,bn,hi,or` order.
- Records exact tokenizer model SHA-256 hashes, cut-manifest hashes, sample counts and aggregate audio hours in a private training-bundle manifest, without transcript values, speaker IDs or audio paths.

The helper does not launch training. The runbook now gives the command to validate this bundle and a real-path upstream `run.py --dry-run` example that uses the generated mixture/tokenizers and a separately prepared DEV-only cutset. Publisher TEST remains prohibited. The upstream dry-run exits before dependency/file checks and training, so it confirms command construction only.

CPU workflow [#52784874284](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52784874284) passed the new four-language bundle tests alongside every prior source, config, privacy, archive-preparation and EOU test. The cutsets and tokenizer models in this CI test are synthetic fixtures; no actual IndicVoices records/audio, real SentencePiece models or GPU training were used.
