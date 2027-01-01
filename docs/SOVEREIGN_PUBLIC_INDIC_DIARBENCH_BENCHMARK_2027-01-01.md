# SOVEREIGN — public Indic DiarBench natural-speech benchmark

**Protocol date:** 1 January 2027  
**Branch:** `sovereign-tinyasr-student-distill-2026-12-30`  
**Status:** Contract tests passed; bounded evaluation workflow is ready.

## Why this corpus

The gated IndicVoices dataset could not be accessed from the connected execution environments: no `HF_TOKEN` was present in GitHub Actions, and the Hugging Face Jobs route returned a payment-required response before starting. Instead of blocking on another credential, this track uses the public Sarvam Indic DiarBench release.

- Dataset: `sarvamai/indic-diarbench`
- Immutable revision: `dc576310b20db241c7e76f95ed9eb0d23f1d8b3d`
- License: CC BY 4.0
- Natural-speech evaluation languages: Bengali and Odia. Assamese is excluded from inferential comparison because the pinned test release contains only two independent Assamese source-recording clusters.
- Source split: publisher `test`
- Published corpus: 1,164 samples, about 108 hours, 590 anonymised source recordings across 22 Indic languages.
- Speech includes near-field, far-field and in-the-wild conditions; annotations are human-corrected and speaker-attributed.

The dataset is published by **Sarvam**, which also provides Saaras. That creates a possible provider-familiarity or benchmark-overlap risk. It is therefore an exploratory public natural-speech evaluation, not a vendor-neutral independent ranking.

## Dataset loader note

For the pinned data revision used by the workflow, Hugging Face exposes a single `default` BuilderConfig rather than separate language BuilderConfigs. The loader streams that default test split once per pass and filters `language` values to Bengali and Odia for the inferential natural-speech comparison. It does not request nonexistent `Assamese`, `Bengali` or `Odia` configurations.

## Sampling contract

- Scan metadata first; do not decode or materialize unselected audio.
- Bengali metadata contains 104 rows / 74 source-recording clusters; Odia contains 48 rows / 20 source-recording clusters; Assamese contains 27 rows / only 2 source-recording clusters.
- Select up to 20 source-recording clusters per eligible language.
- Select two turns per selected recording; prefer different speakers when available, but do not require multiple speaker IDs inside a recording cluster.
- Retain turns between 0.8 and 20 seconds so the same clips fit Saaras synchronous REST limits.
- Exclude segments whose interval overlaps another speaker's turn by more than 10% of that segment's duration. This avoids scoring one speaker's reference against audio dominated by competing speech.
- Use deterministic HMAC-ranked recording and turn selection.
- Bootstrap complete recording clusters (5,000 paired replicates), not individual utterances.

The publisher exposes a single `test` split; the workflow does not query or invent train/dev partitions. No Indic DiarBench data is used to train or tune the SOVEREIGN checkpoint in this workflow.

## Systems and conditions

1. **SOVEREIGN upstream INT4:** native C API, CPU, beam 4, supplied known evaluation language.
2. **Saaras v4 automatic language identification:** REST transcribe mode with `language_code` omitted entirely.
3. **Saaras v4 explicit language hint:** REST transcribe mode with `bn-IN` or `od-IN` as appropriate.

The explicit-hint condition isolates the recognition comparison when the language is known; the no-hint condition includes Saaras language identification and recognition together. Report both separately. The natural-speech macro averages are over Bengali and Odia only; Assamese remains in the separate FLEURS read-speech benchmark.

All systems receive the same saved crop files. The same NFC/casefold Unicode normalizer and WER/CER scoring path are applied. Paired confidence intervals are computed against the SOVEREIGN baseline by resampling recording clusters within language.

## Spend and safeguards

Two Saaras conditions are run over the selected clips. The workflow estimates API usage from the exact selected duration and refuses to send any audio if the combined estimate exceeds **₹50 before GST**. The published rate used for the estimate is ₹0.49 per audio minute; actual billing, credits, minimums and tax may differ.

The existing `SARVAM_API_KEY` is required, with explicit paid-API opt-in. A fresh 256-bit HMAC key is generated inside the ephemeral GitHub runner; no extra Hugging Face token or HMAC secret is required.

## Privacy

Only an aggregate `summary.json` is uploaded. The artifact excludes raw audio, reference transcripts, hypotheses, local paths, raw speaker IDs, recording IDs and HMAC values. Temporary audio crops and manifests remain on the ephemeral runner.

## Interpretation limits

A recording cluster is not required to contain two different speaker IDs: the near-field source may be a separate microphone track for one participant. The sampling unit is the anonymised source recording, not a forced multi-speaker mix. The metadata-only diagnostic found only two Assamese source-recording clusters; that is inadequate for the ten-cluster minimum and no Assamese natural-speech score or confidence interval will be claimed.

- Sarvam is the dataset publisher and Saaras vendor; disclose this relationship prominently.
- The result is a single-corpus test-split evaluation and does not prove generalisation to all Indian conversational speech.
- The overlap filter deliberately removes some difficult overlapping turns; it does not measure diarization quality.
- The benchmark compares known-language SOVEREIGN routing with both hinted and automatic Saaras modes; only the explicit-hint condition is language-routing matched.
- No model is trained, promoted or added to production routing from this experiment.

## Sampling correction — 1 January 2027

The source-recording cluster is the bootstrap unit. A near-field microphone stream can represent one speaker, so the sampler does not require two distinct speakers within a recording. It selects up to two non-overlapping turns per recording cluster, prefers distinct speakers when present, and requires at least ten independent recording clusters per language before scoring. The clip-count cap is two per recording. Assamese fails the minimum by design (two independent recording clusters); the natural-speech runner therefore evaluates Bengali and Odia only.

## Execution scope — final protocol

The natural-speech run is limited to Bengali and Odia. The metadata-only diagnostic of the pinned test split measured 74 Bengali and 20 Odia source-recording clusters, meeting the ten-cluster threshold; Assamese has only 2 and is excluded from this inferential run. The existing 30-clip-per-language FLEURS comparison remains the Assamese read-speech reference. The natural-speech macro score must be labelled Bengali/Odia only.
