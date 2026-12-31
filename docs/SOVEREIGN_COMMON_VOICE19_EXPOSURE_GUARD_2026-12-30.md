# SOVEREIGN — Common Voice 19 historical exposure exclusion

Date: 30 December 2026

## Why this guard is mandatory

SOVEREIGN already evaluated 454 Common Voice 19 publisher-TEST recordings from 287 speakers (Assamese 68/36, Bengali 123/100, Hindi 182/100 and Odia 81/51) in the matched Pravega/TinyASR comparison. That TEST exposure is consumed. Common Voice 28 must not silently admit those same clips or contributors into a future TRAIN/DEV pool.

The aggregate artifact from the consumed run intentionally contains no per-clip hashes, raw filenames, transcripts or speaker identifiers. It is therefore not sufficient to construct a reliable exclusion ledger. The original pinned selection procedure is reproducible from the immutable mirror revision and seed, so the new local-only builder reconstructs that exact sample for exclusion purposes only.

## Local exclusion-ledger build

Use the same private random HMAC key for ledger generation and Common Voice 28 staging. The key must remain in a local environment variable and must never be committed, sent in chat, or added to CI.

    export SOVEREIGN_SPEAKER_HMAC_KEY="<private-random-secret-of-at-least-32-bytes>"

    python experiments/build_common_voice19_exposure_ledger.py \
      --output /secure/data/cv19_consumed_test_exclusions.json

The builder reads only the pinned Common Voice 19 TEST TSVs and their matching audio TAR members. It recreates the exact 454-clip selection using the original seed (20261230), speaker cap (100 per language) and two-clip-per-speaker cap, then writes only:
- SHA-256 hashes of the original audio bytes for the 454 selected clips;
- HMAC-SHA256 contributor grouping tokens for the selected speakers, using the same cv28-client-group namespace as the Common Voice 28 stager;
- pinned source revision, selection parameters, aggregate counts and a key-consistency check.

It does not write source clip filenames, raw contributor IDs, references, audio, model hypotheses, or model outputs. It does not score, train on, tune on, calibrate against, or pseudo-label from the consumed TEST sample. The resulting file is a private exclusion ledger only and must never be uploaded or committed.

## Required use during Common Voice 28 staging

After the account holder reviews and accepts the current Mozilla Data Collective release conditions and downloads/extracts the four release archives locally, run:

    python sovereign_speech_lab/stage_common_voice_v28.py \
      --language-root as=/data/cv28/as \
      --language-root bn=/data/cv28/bn \
      --language-root hi=/data/cv28/hi \
      --language-root or=/data/cv28/or \
      --output-root /data/sovereign-cv28 \
      --historical-exposure-ledger /secure/data/cv19_consumed_test_exclusions.json \
      --confirm-mcd-terms-reviewed

The stager fails closed unless the ledger is present, pinned to the expected Common Voice 19 TEST revision, non-empty, and authenticated with the same private HMAC key. Before sampling, it:
1. excludes every row whose opaque Common Voice contributor token appears in the historical ledger;
2. hashes every remaining publisher-TRAIN audio file and excludes exact byte-for-byte audio matches to the consumed 454-clip sample;
3. selects and stages only the remaining eligible publisher-TRAIN rows.

The output summary records only aggregate exclusion counts and the ledger SHA-256. Source audio, references, raw IDs, private manifests, the HMAC key and the exclusion ledger remain local.

## Important limitation

Cross-release contributor exclusion works only where Common Voice's opaque contributor token is stable across the two source releases. Exact audio SHA-256 exclusion catches byte-identical clips even if a token differs. Neither technique can prove that a different contributor token is not the same human or detect audio that has been transcoded/edited. Therefore report how many contributor tokens matched; do not claim person-level deduplication across versions. Do not use the Common Voice 28 split as the natural-conversation acceptance test; it is scripted read speech only.

## Status

This PR adds the exclusion-ledger builder, fail-closed staging requirement, synthetic regression tests and CPU-only CI. It does not download any real Common Voice data, open any further publisher TEST split, accept any dataset terms, or start model inference/training.
