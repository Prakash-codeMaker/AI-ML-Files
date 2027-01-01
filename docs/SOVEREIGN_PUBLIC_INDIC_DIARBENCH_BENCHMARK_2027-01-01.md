# SOVEREIGN — public Indic DiarBench natural-speech benchmark

**Protocol date:** 1 January 2027  
**Branch:** `sovereign-tinyasr-student-distill-2026-12-30`  
**Status:** Descriptive-pilot protocol; contract tests under CI.

## Corpus and provenance

- Dataset: `sarvamai/indic-diarbench`
- Pinned revision: `dc576310b20db241c7e76f95ed9eb0d23f1d8b3d`
- Source split: publisher `test`
- License: CC BY 4.0
- Target languages: Assamese, Bengali and Odia.
- Published benchmark: 1,164 clips, approximately 108 hours, 590 anonymised source-recording IDs across 22 languages.
- Recording conditions: near-field, far-field and in-the-wild.
- Annotations: human-reviewed speaker-attributed segments with start/end times.

**Important provenance caveat:** Sarvam publishes this corpus and also provides Saaras. A result on this dataset is not an independent vendor-neutral ranking of Saaras. Treat it as exploratory and disclose the publisher/vendor relationship.

## Dataset loading and the Assamese limitation

This pinned revision is exposed by the Hugging Face Datasets loader as a single `default` BuilderConfig. The runner streams the publisher's `test` split and filters rows by the `language` field. It accepts full language names and the corresponding ISO codes because the original release history had inconsistent labels for some in-the-wild rows.

The public viewer exposes **27 Assamese rows and only two distinct `recording_id` values**. Those two recordings are not enough to support an inferential recording-cluster confidence interval. The runner therefore includes Assamese in descriptive scoring but automatically excludes it from cluster-bootstrap intervals. It does not silently claim that two clusters provide population-level certainty.

Bengali and Odia are included in the same descriptive report. A language receives an inferential cluster-bootstrap interval only when its selected sample has at least eight independent recording clusters. The interval's macro average is over only those eligible languages; the report includes both the included and excluded language sets and the recording-cluster count for every language.

## Sampling protocol

- Metadata is scanned before any audio is decoded or materialized.
- Deterministic HMAC-ranked recording selection, capped at 20 recording clusters per language.
- Two transcript turns are selected per recording cluster; distinct speakers are preferred when available but not required because near-field tracks can represent one participant.
- Turn duration is restricted to 0.8–20 seconds for compatibility with the synchronous Saaras REST path.
- Turns with more than 10% overlap from another speaker are excluded from this single-reference ASR scoring protocol.
- Complete recording clusters, not individual turns, are the statistical resampling unit.
- A minimum of two eligible recording clusters is required for a descriptive pilot. Fewer than eight clusters disables that language's inferential interval.

The publisher exposes one `test` split; this workflow does not invent train/dev partitions and does not train or tune SOVEREIGN on any DiarBench data.

## Systems and conditions

1. **SOVEREIGN upstream INT4:** native CPU C API, beam 4, supplied known evaluation language.
2. **Saaras v4 automatic language identification:** transcribe mode with `language_code` omitted entirely.
3. **Saaras v4 explicit language hint:** transcribe mode with the corresponding BCP-47 code.

The explicit-hint comparison is routing-controlled when the language is known. The automatic condition includes Saaras language identification and recognition together. Both are reported separately.

All systems receive identical selected crop files. Scoring uses the same Unicode NFC + casefold normalizer and WER/CER path as the other SOVEREIGN benchmarks. Metrics are descriptive across the three target languages. Inferential cluster-bootstrap intervals are reported only for languages with at least eight source recordings, and their aggregation is labelled accordingly.

## Spend and safeguards

Two Saaras conditions are run over the selected clips. The runner estimates spend from the exact selected audio duration and refuses to send audio if the combined estimate exceeds **₹50 before GST**. The estimate uses ₹0.49 per audio minute; actual provider billing, credits, minimums and tax may differ.

The existing `SARVAM_API_KEY` is required, and the workflow requires explicit paid-API opt-in. A fresh 256-bit HMAC key is generated ephemerally inside the runner. No IndicVoices token or additional HMAC secret is required.

## Privacy

Only one aggregate `summary.json` is uploaded. The artifact must not contain raw audio, reference transcripts, hypotheses, local paths, raw speaker IDs, raw recording IDs or HMAC values. Audio crops and private manifests stay on the ephemeral runner.

## Interpretation limits

- Sarvam is the dataset publisher and Saaras vendor; possible benchmark familiarity must be disclosed.
- Assamese descriptive metrics come from at most two independent source recordings in the pinned test subset. Do not claim a reliable Assamese population estimate from them.
- The cluster bootstrap excludes languages with fewer than eight independent recordings; its macro interval does not represent all three languages.
- The overlap filter removes some difficult overlapping turns; this experiment does not measure diarization or overlapping-speech attribution.
- The comparison supplies known language to SOVEREIGN; Saaras automatic LID has a different information condition. The explicit-hint Saaras condition is the routing-controlled comparison.
- The result is a single-corpus test-split evaluation; it does not establish performance across all spontaneous Indian speech.
- No checkpoint is trained, promoted or added to production routing from this experiment.
