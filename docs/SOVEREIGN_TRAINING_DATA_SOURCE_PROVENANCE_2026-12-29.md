# SOVEREIGN — training data source and provenance audit

**Date:** 29 December 2026  
**Registry:** data_sources_registry_2026-12-29.json  
**Purpose:** choose genuinely open training sources without bypassing upstream access gates or silently importing source-rights risk.

## Executive decision

Build the training pool in stages:

1. Common Voice 28 for four-language read speech, after the account holder reviews and accepts the current Mozilla Data Collective (MDC) terms and obtains official archives.
2. Shrutilipi as a bounded broadcast/news auxiliary source for Bengali, Hindi and Odia after the underlying All India Radio source-rights scope is reviewed.
3. IndicVoices as the priority natural/spontaneous 22-language source after its official gate is reviewed and accepted.
4. Do not use public mirrors as a workaround for a gated dataset. The public Indic Dialect ASR aggregator includes Assamese preview rows that identify gated IndicVoices as the source. NortheastBench-Speech identifies Vaani as source, and Vaani is gated. Neither source is cleared for SOVEREIGN use until the redistributor demonstrates source-level permission.

No new dataset was downloaded, no gate was accepted, and no audio was uploaded in this audit.

## Source inventory

| Dataset | Scope | Licence / access | Decision |
|---|---|---|---|
| Common Voice 28 | Assamese, Bengali, Hindi, Odia; current internal inventory reports approx. 2.87 / 49.31 / 15.33 / 2.82 validated hours | CC0-1.0; since version 23, exclusive access through MDC; current terms apply | Primary read-speech source after MDC terms/access review |
| Shrutilipi Full | 8 languages: Bengali, Hindi, Kannada, Malayalam, Marathi, Odia, Tamil, Telugu; approx. 5.03M rows / 983 GB | Public Hub repo, CC BY 4.0; broadcast-source rights caveat | Bounded broadcast auxiliary only after rights review |
| IndicVoices | 22 languages; 23.7K audio hours, 11.2K transcribed; approx. 51K speakers / 400+ districts | CC BY 4.0 metadata; gated | Highest priority natural-speech source after official access review |
| Numo Indic Speech | Bengali, Hindi, Tamil, Telugu; 353,349 recordings / 3,845.5 hours | CC BY 4.0 metadata; gated | Optional second read-speech source after gate review |
| Indic Dialect ASR aggregator | 30 Indic languages/dialects; approx. 3.1M rows | CC BY 4.0 aggregator metadata, but source-level lineage mixed | Block pending source-by-source rights; Assamese rows previewed with source ai4bharat/IndicVoices |
| NortheastBench-Speech | 8,099-utterance evaluation suite; includes Assamese and Northeast languages | CC BY 4.0 metadata; public preview source is Vaani | Evaluation-only candidate, pending proof of source-derived redistribution rights; never train on it |
| Assamese Single Female Speech | 20.53 hours; 11,318 train / 231 validation; one female speaker | CC BY 4.0 metadata; gated | Not a general multi-speaker ASR source; single-speaker/TTS-centred |
| IndicVoices-ST | Speech translation resource derived from BhasaAnuvaad/IndicVoices | CC BY 4.0 metadata; gated | Not plain ASR training data; source gate applies |
| IndicVoices-R | 1,704 hours / 10,496 speakers; TTS corpus derived from ASR | CC BY 4.0 metadata; gated | TTS-focused; verify transcript labels and rights before any ASR reuse |

## Source-specific constraints

### Common Voice 28

Official Mozilla documentation says datasets from Common Voice 23.0 onward are distributed exclusively through Mozilla Data Collective. Language datasets are CC0-1.0, but access and data-stewardship terms still apply.

The MDC legal terms effective 31 October 2025 state that users must not attempt to determine speaker identities. Mozilla also asks that complete or partial Common Voice datasets not be posted, mirrored or redistributed outside MDC. Keep all archives private; do not publish audio, contributor IDs, split maps or speaker-HMAC keys.

The SOVEREIGN staging contract remains: publisher TRAIN only; never read publisher DEV, TEST, validated.tsv or other.tsv for training. Create internal speaker-grouped TRAIN/DEV/held-out splits from publisher TRAIN, keeping cross-locale contributors in one split. A read-speech model must not be marketed as conversational without independent natural-speech evaluation.

Official references:
- https://common-voice.github.io/common-voice-docs/en/datasets/
- https://commonvoice.mozilla.org/ncx/terms
- https://common-voice.github.io/common-voice-docs/en/datasets/data-rights/

### Shrutilipi

The public Hub card lists eight language configurations and fields utterance_id, audio, text, score and language; it has only a TRAIN split. Its audio is automatically mined/aligned from All India Radio broadcast/news content. The card warns that some audio is empty and transcripts are not manually verified; it recommends score >=85.

The CC BY 4.0 declaration must be preserved, but underlying broadcast rights must be reviewed before redistribution or commercial deployment. This is broadcast/news auxiliary supervision, not conversational speech.

A bounded staging plan should:
- pin an immutable dataset commit before reading rows;
- use streaming mode and strict per-language caps;
- filter score >=85 and reject empty/corrupt audio, invalid transcripts, wrong sample rates and duplicate waveform hashes;
- derive a source-recording group from the stable utterance_id prefix before the final _sent_N suffix and keep each group in one internal split;
- label the result source-recording-group-disjoint, not speaker-disjoint;
- keep audio and private manifests outside GitHub.

Official reference: https://huggingface.co/datasets/skesiraju/Shrutilipi

### Gated and re-uploaded sources

A public CC BY badge on an aggregator does not automatically establish the rights to the underlying recordings. The public grushaaaaa/indic-dialect-asr viewer exposes a source column; Assamese examples identify ai4bharat/IndicVoices. This is a source-rights warning because IndicVoices itself is gated. Do not use that aggregator until the publisher supplies source-by-source rights and redistribution evidence.

NortheastBench-Speech is an evaluation-only suite with a single test split; public examples identify Vaani as source. It could be valuable for Assamese and Northeast speech, but do not use it as a workaround for the official Vaani gate. Keep it blocked until source-derived redistribution rights are verified. Even if cleared, it must remain evaluation-only.

Numo and Assamese Single Female Speech show CC BY 4.0 in metadata but are gated. Their licence labels do not replace the account holder's review and acceptance of the access conditions.

## Training-data architecture

Maintain distinct domain-specific manifests rather than flattening all sources into one pool:

- cv28_read: speaker-grouped, four-language CC0 scripted speech, subject to MDC terms.
- shrutilipi_broadcast: source-recording-grouped, eight-language broadcast/news auxiliary data, subject to source-rights review.
- indicvoices_natural: future natural/extempore/conversational speech after access gate review.
- public_eval_only: FLEURS, IndicContextEval, NortheastBench if provenance is cleared, and Indic DiarBench; never use for training or pseudo-labeling.

Every training row must preserve dataset ID, immutable dataset revision, licence identifier/source, audio SHA-256, language, transcript normalization version, source recording/group pseudonym, split and preprocessing version. A recording-group ID is not a speaker ID; never call a recording-group split speaker-disjoint.

Teacher reliability must be measured on a separate, verified speaker-disjoint DEV partition. Do not estimate teacher reliability from FLEURS samples without speaker IDs, the 41-clip eQOURSE pilot, or IndicContextEval evaluation rows.

## Compute and release implications

The current CPU environment can support validation, inference and small smoke tests, but not full 600M multilingual fine-tuning. A real GPU plan, cost visibility and an approved private data store are required before large training. Do not launch paid GPU jobs or multi-terabyte downloads on an unverified quota.

The release target is public code/configs, reproducible training, lawful model weights, offline CPU inference, explicit data/model provenance, and model cards that state exactly which languages and domains were trained and independently evaluated.

## Next actions

1. Keep data_sources_registry_2026-12-29.json as the central provenance inventory.
2. Build a bounded, streaming Shrutilipi audit/stager that requires an explicit source-rights attestation; never clone the 983 GB corpus.
3. Verify the current Common Voice MDC archive layout and keep the publisher-TRAIN-only rule; do not accept terms or download data on the user's behalf.
4. Prioritize official IndicVoices once its gate is reviewed.
5. Do not use the Indic Dialect aggregator or NortheastBench as gate workarounds; require source-level redistribution proof.
6. Do not start S0/S1/S2 student training until a rights-cleared, speaker-disjoint TRAIN/DEV manifest and a verified compatible foundation checkpoint exist.
