# SOVEREIGN — public Indic DiarBench natural-speech benchmark

**Protocol date:** 1 January 2027  
**Branch:** `sovereign-tinyasr-student-distill-2026-12-30`  
**Status:** Contract tests passed; inferential natural-speech run ready.

## Corpus and provenance

- Dataset: `sarvamai/indic-diarbench`
- Pinned revision: `dc576310b20db241c7e76f95ed9eb0d23f1d8b3d`
- Source split: publisher `test`
- License: CC BY 4.0
- Evaluated natural-speech languages: **Bengali and Odia**.
- Published corpus: 1,164 clips, approximately 108 hours, 590 anonymised source-recording IDs across 22 Indic languages.
- Recording conditions: near-field, far-field and in-the-wild.
- Annotations: human-reviewed, speaker-attributed segments with start/end times.

**Important provenance caveat:** Sarvam publishes this corpus and also provides Saaras. A result on this dataset is not an independent vendor-neutral ranking of Saaras. Treat it as exploratory and disclose the publisher/vendor relationship.

## Dataset loading and Assamese exclusion

This pinned revision is exposed by the Hugging Face Datasets loader as a single `default` BuilderConfig. The runner streams the publisher's `test` split and filters rows by the `language` field. It accepts full language names and corresponding ISO codes because the original release history had inconsistent labels for some in-the-wild rows.

The public viewer exposes **27 Assamese rows and only two distinct `recording_id` values**. Two recording clusters are not enough for a defensible inferential recording-cluster confidence interval. The natural-speech comparison therefore excludes Assamese entirely rather than presenting a fragile score. Assamese remains covered by the separate 90-clip FLEURS read-speech comparison.

## Sampling protocol

- Metadata is scanned before any audio is decoded or materialized.
- Deterministic HMAC-ranked recording selection, capped at 20 source-recording clusters per language.
- Two transcript turns are selected per recording cluster; distinct speakers are preferred when available but are not required because near-field tracks can represent one participant.
- Turn duration is restricted to 1.0–20 seconds so shared clips meet Hima-ASR's minimum input duration and remain below Saaras's synchronous REST limit.
- Turns with more than 10% overlap from another speaker are excluded from this single-reference ASR scoring protocol.
- Complete recording clusters, not individual turns, are the statistical resampling unit.
- At least eight independent recording clusters per language are required for inferential intervals; the sampler fails closed below two eligible clusters.

The publisher exposes one `test` split; this workflow does not invent train/dev partitions and does not train or tune SOVEREIGN on any DiarBench data.

## Systems and conditions

1. **SOVEREIGN upstream INT4:** native CPU C API, beam 4, supplied known evaluation language.
2. **Saaras v4 automatic language identification:** transcribe mode with `language_code` omitted entirely.
3. **Saaras v4 explicit language hint:** transcribe mode with `bn-IN` or `od-IN` as appropriate.

The explicit-hint comparison is routing-controlled when the language is known. The automatic condition includes Saaras language identification and recognition together. Both are reported separately.

All systems receive identical selected crop files. Scoring uses the same Unicode NFC + casefold normalizer and WER/CER path as the other SOVEREIGN benchmarks. The natural-speech macro average is Bengali/Odia only. Cluster-bootstrap confidence intervals resample complete recording clusters separately within each language. If a future pinned dataset revision has fewer than eight recording clusters for either language, that language is excluded from inferential intervals and explicitly listed in the aggregate report.

## Subset compatibility

The Saaras shared helper now derives its clip-length validation and request loop from the supplied sample-pack keys. This supports the natural-speech Bengali/Odia subset without indexing Assamese entries that are not present in this experiment.

## Spend and safeguards

Two Saaras conditions are run over the selected clips. The runner estimates spend from the exact selected audio duration and refuses to send audio if the combined estimate exceeds **₹50 before GST**. The estimate uses ₹0.49 per audio minute; actual provider billing, credits, minimums and tax may differ.

The existing `SARVAM_API_KEY` is required, and the workflow requires explicit paid-API opt-in. A fresh 256-bit HMAC key is generated ephemerally inside the runner. No IndicVoices token or additional HMAC secret is required.

## Privacy

Only one aggregate `summary.json` is uploaded. The artifact must not contain raw audio, reference transcripts, hypotheses, local paths, raw speaker IDs, raw recording IDs or HMAC values. Audio crops and private manifests stay on the ephemeral runner.

## Interpretation limits

- Sarvam is the dataset publisher and Saaras vendor; possible benchmark familiarity must be disclosed.
- Assamese is excluded from this natural-speech comparison due to only two available source-recording clusters in the pinned test subset.
- The overlap filter removes some difficult overlapping turns; this experiment does not measure diarization or overlapping-speech attribution.
- The comparison supplies known language to SOVEREIGN; Saaras automatic LID has a different information condition. The explicit-hint Saaras condition is the routing-controlled comparison.
- The result is a single-corpus test-split evaluation; it does not establish performance across all spontaneous Indian speech.
- No checkpoint is trained, promoted or added to production routing from this experiment.

## Current default execution mode — 1 Jan 2027

The default public natural-speech run compares the frozen upstream SOVEREIGN INT4 CPU runtime with the pinned Hima-ASR ONNX Q4/INT8 package on the same recording-balanced Bengali and Odia turns. The selected utterances are 1.0–20.0 seconds, with two clips per independent source recording and up to 20 recordings per language.

Saaras v4 is excluded from the default run. Its two conditions (automatic language detection and explicit language hint) run only when both paid-API opt-in and a repository SARVAM_API_KEY are present. The current workflow invocation has neither; its expected Saaras spend is ₹0.00.

Hima-ASR is an inference-only comparator. Its text decoder is derived from Gemma 3 270M and remains subject to the Gemma Terms of Use. This evaluation does not grant permission to redistribute Hima weights or include Hima in a commercial SOVEREIGN release.

The run uploads aggregate metrics only. It does not train a checkpoint, promote a candidate, or change production routing.
