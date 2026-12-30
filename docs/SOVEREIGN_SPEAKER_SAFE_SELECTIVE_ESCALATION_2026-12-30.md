# SOVEREIGN speaker-safe first-pass selective escalation

**Date:** 30 December 2026  
**Status:** CPU-only research prototype; synthetic tests only until approved real TRAIN/DEV hypotheses are available.

## Research question

Can a fast primary recogniser handle easy utterances, while a slower specialist is invoked only when the primary output's own evidence suggests that the specialist is likely to reduce WER?

This is deliberately not the same as the earlier SraVaani-first cascade. That experiment used a confidence-only risk model on FLEURS development predictions and found an accuracy/latency trade-off rather than a defensible accuracy win. This prototype generalises the protocol to arbitrary pinned primary/specialist pairs and requires speaker-grouped out-of-fold TRAIN predictions before selecting an escalation threshold.

## Decision protocol

1. Run the primary recogniser.
2. Extract only primary-side features: genuine primary confidence if exposed, script fractions, token/character counts, output rate relative to duration, optional SNR, primary latency and a TRAIN-only primary reliability prior.
3. Estimate the probability that the configured specialist has lower WER on this clip.
4. Escalate only if that probability reaches a threshold selected from speaker-grouped out-of-fold human-gold TRAIN predictions.
5. If escalated, run the pinned specialist and use its transcript; otherwise keep the primary transcript.

The specialist transcript, specialist confidence, reference text, clip ID and speaker identity are not inputs to the inference-time decision. The training process uses paired human-gold TRAIN hypotheses to create the specialist-win target. DEV is speaker-disjoint and is used only for final evaluation of the locked policy/threshold. TEST and pseudo references are rejected by the shared manifest loader.

## Train and evaluate locally

Keep the private hypothesis JSONL, the two candidate maps, policy and all transcripts on protected local storage. Example maps:

~~~json
{
  "assamese": "indicconformer_rnnt",
  "bengali": "indicconformer_rnnt",
  "hindi": "indicconformer_rnnt",
  "odia": "indicconformer_rnnt"
}
~~~

~~~json
{
  "assamese": "pravega_beam",
  "bengali": "pravega_beam",
  "hindi": "pravega_beam",
  "odia": "pravega_beam"
}
~~~

Replace the examples with candidate IDs that actually exist, are licensed for the intended use, and have exact pinned model revisions in the manifest. Do not include an unavailable model for a language.

~~~bash
python experiments/speaker_safe_selective_escalation.py \
  --input /secure/data/evidence_hypotheses.jsonl \
  --primary-map /secure/config/primary.json \
  --specialist-map /secure/config/specialist.json \
  --policy-out /secure/output/escalation_policy.json \
  --summary-out /secure/output/escalation_dev_report.json \
  --folds 4 \
  --bootstrap-reps 2000
~~~

This command does not download or run any ASR model, read audio, call hosted APIs, request a GPU, or modify model weights. It analyzes already-generated paired TRAIN/DEV hypotheses.

## Validation and interpretation

The policy reports the fixed primary and specialist system/revision per language, speaker-grouped OOF threshold selection, per-language DEV quality and fallback rates, speaker-cluster bootstrap uncertainty, and an estimate of sequential inference latency.

The latency estimate is primary latency plus specialist latency on escalated clips. It excludes model loading, audio I/O, orchestration, queueing and memory-residency effects. End-to-end CPU latency must be measured separately.

This prototype optimizes the escalation threshold for TRAIN OOF WER. CER is reported as a secondary outcome; a CER-optimised policy would require a separately trained objective and a pre-registered threshold protocol. A threshold selected on DEV is not permitted.

The synthetic CI only verifies code, split isolation, privacy output and the decision boundary. It is not evidence of real-speech accuracy, latency, or a production win. Promotion requires a positive speaker-cluster confidence interval or a pre-registered accuracy/latency trade-off, per-language non-regression, a fresh locked final set, and target-CPU end-to-end measurements.

## Privacy

Input hypotheses JSONL contains gold references, transcripts, clip IDs and speaker HMACs. Never commit it, upload it as a CI artifact, or attach it to a pull request. The policy and evaluation report contain aggregate/model metadata only and do not export per-row records. CI uses synthetic fixtures.


## Timed segments inside shared source recordings

The matched-hypothesis generator now supports a segment manifest when one audio file contains multiple annotated utterances (for example, conversational corpora with start_seconds and end_seconds per segment).

The private source JSONL may include either audio_start_seconds / audio_end_seconds or the source's start_seconds / end_seconds fields. Both boundaries must be present, finite, non-negative, ordered and within the 60-minute reader limit. duration_seconds, when supplied with offsets, means the **segment duration** and must agree with end - start.

The generator:
- reads and resamples each source recording once per candidate pass through the pinned audio reader;
- sorts rows by local source path so adjacent segments reuse one decoded recording without caching the entire corpus;
- slices the 16 kHz mono waveform at the requested boundaries before invoking each recogniser;
- records the resulting segment duration in the matched-hypothesis manifest; and
- rejects any exact source audio path that appears in both TRAIN and DEV, even where the speakers differ.

For eQOURSE-style rows, map audio_file to a protected local audio_path, start_seconds and end_seconds to the matching offset fields, transcript to reference_gold, and speaker_id to a project HMAC scoped to the source recording when the publisher's IDs are only recording-local. Split by whole recording before generating hypotheses; do not randomly split utterances from one conversation across TRAIN and DEV.

This is a data-ingestion and segmentation capability, not an evaluation result. eQOURSE remains a tiny, simulated-call pipeline smoke source only. If its recording inventory does not provide multiple independent recordings per target language, it cannot support a speaker-disjoint TRAIN/DEV ASR experiment. Never export the source's speaker names, gender, age, region, dialect or free-form transcript values to GitHub or CI.
