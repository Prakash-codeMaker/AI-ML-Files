# SOVEREIGN CV28 Odia-targeted TinyASR micro-adaptation — 1 Jan 2027

## Purpose

This experiment connects the existing Mozilla Data Collective Common Voice 28.0 extraction path to the exact six-language TinyASR tokenizer/training-manifest format. It is a bounded CPU diagnostic, not a release candidate.

The experiment is deliberately limited to:
- Assamese and Odia from Common Voice 28.0 source TRAIN only, with an internal speaker-HMAC split.
- Bengali replay from the existing pinned FLEURS TRAIN subset, with FLEURS validation held for internal DEV.
- A relative sampling mixture of Assamese 1.0, Bengali 1.0, Odia 2.0, to focus the adaptation on Odia while retaining the other target languages.
- The original pretrained TinyASR six-language checkpoint and original shared SentencePiece tokenizer; no tokenizer expansion or new vocabulary IDs.

Bengali Common Voice is intentionally deferred because its published archive is approximately 24.86 GB. The first experiment uses a small FLEURS Bengali replay set instead of downloading that archive.

## Access gates and data boundaries

Before a live run, the account owner must personally review and accept the current Assamese and Odia Common Voice 28.0 dataset terms in Mozilla Data Collective, create an MDC API key, and add it privately to GitHub Actions as MDC_API_KEY. Also configure a random private COMMON_VOICE_SPEAKER_HMAC_SALT of at least 24 characters. Do not paste either secret into chat, code, issues, or workflow artifacts.

The manual workflow refuses to start extraction without both secrets. It requests only the Assamese and Odia archives, each under a 2 GiB guard. The extractor reads only each locale's train.tsv and selected clips. It never opens publisher DEV, TEST, validated.tsv, other.tsv, or invalidated rows. Its default 10% internal DEV split is speaker-HMAC-disjoint from internal TRAIN.

The converter reads only:
- common_voice_28_train.jsonl and common_voice_28_dev.jsonl from the extractor output;
- train_bengali.jsonl and dev_bengali.jsonl from a pinned FLEURS bundle.

It never reads the FLEURS TEST manifest, and it verifies the bundle's test-exclusion flags. It validates audio hashes, data-source revisions, licenses, source split, and Common Voice speaker disjointness. It does not copy audio. Private WAVs/manifests remain in the runner's temporary workspace; no dataset or transcript artifact is uploaded.

## Baked-in sample caps

- Common Voice Assamese: at most 512 TRAIN and 64 internal DEV clips.
- Common Voice Odia: at most 512 TRAIN and 64 internal DEV clips.
- FLEURS Bengali replay: 64 TRAIN and 16 validation/DEV clips (from the pinned small bundle).
- Deterministic sample selection uses audio hashes, not raw contributor IDs.
- All three language cutsets are mixed at 1:1:2 (Assamese:Bengali:Odia).

The Common Voice 512 selection cap is applied before the internal 90/10 speaker split, so actual per-language TRAIN/DEV counts may be below the caps. The converter fails closed if any Common Voice locale lacks at least 8 TRAIN and 2 DEV examples. The run remains diagnostic; this data size is not sufficient for population-level ASR claims.

## Reproducible local commands

After the account owner accepts terms and obtains the data access key, set both secrets in a private shell. Example commands (never echo secret values):

~~~
export MDC_API_KEY='[set privately in your shell]'
export COMMON_VOICE_SPEAKER_HMAC_SALT='[generate a random private value]'
python experiments/extract_common_voice_mdc.py \
  --languages as,or --download \
  --max-clips-per-language 512 \
  --max-download-gb 2.0 --dev-permille 100 \
  --cache-root ./private_data/cv28-archives \
  --output-root ./private_data/cv28-extracted

python experiments/prepare_fleurs_tinyasr_bundle.py \
  --output-dir ./private_data/fleurs-replay \
  --train-per-language 64 --dev-per-language 16

python experiments/prepare_common_voice_tinyasr_bundle.py \
  --common-voice-root ./private_data/cv28-extracted \
  --fleurs-bundle ./private_data/fleurs-replay \
  --output-dir ./private_data/cv28-tinyasr-bundle \
  --cv-train-per-language 512 --cv-dev-per-language 64
~~~

The GitHub manual workflow performs these steps, restores the pinned TinyASR checkpoint/tokenizer, builds the three Lhotse cutsets, applies the 1:1:2 language weights, evaluates the untouched baseline on the same internal DEV sample, and runs 8/16/32 bounded CPU updates as selected by the operator.

## Evaluation and promotion rules

The base checkpoint and adapted checkpoint are decoded on the identical small internal DEV sample, with aggregate WER/CER and per-language comparisons only. The default run uploads aggregate summaries, not raw audio, transcripts, utterance-level hypotheses, or model weights. Uploading the experimental checkpoint is a separate manual boolean choice and is off by default. GitHub Actions artifact visibility follows repository access settings; do not enable checkpoint upload unless storing the derivative model there is acceptable.

A short update run only proves that the data path and optimizer can execute. It does not establish improvement. No model is promotion-eligible unless a later, separately preregistered independent speaker-disjoint holdout shows a paired speaker-cluster WER improvement with a 95% confidence interval below zero, no material CER or per-language regression, and acceptable native CPU latency/memory. Keep upstream SOVEREIGN INT4 / beam 4 as the release baseline until all criteria and model/data licensing are independently checked.



## GitHub Actions dispatch availability — important branch constraint

The training workflow is committed on this draft PR branch, not on the repository default branch (`main`). GitHub documents that a `workflow_dispatch` event is accepted only when the workflow file exists on the default branch. Therefore this workflow is **not launchable from the Actions tab yet**, even though its manual-only YAML and secrets contract are committed and CI-tested. To launch it later, the workflow file must first be present on `main` (for example, after an authorized merge or a separately reviewed landing of the workflow and required code). Once it is on the default branch, select this research branch in the workflow's branch selector. Do not merge this large draft research PR automatically merely to expose the dispatch button.

The offline CI test asserts the workflow remains dispatch-only, requires both private secrets, restricts updates to 8/16/32, and leaves checkpoint upload off by default. This prevents accidentally converting the gated training path into an automatic push/PR job.

## Offline contract checks

No MDC credentials or real data are needed to run:

~~~
python experiments/extract_common_voice_mdc.py --self-test
python experiments/test_prepare_common_voice_tinyasr_bundle.py
~~~

CI synthesizes tiny manifests/audio files and verifies the source-split gate, speaker-HMAC disjointness, audio hash integrity, FLEURS TEST exclusion, EOU handling, no overwrite, and Odia 2x mixture. These tests do not download real speech or contact Mozilla Data Collective.
