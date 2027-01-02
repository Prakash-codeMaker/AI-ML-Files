# SOVEREIGN — FLEURS benchmark schema correction

**Date:** 2 January 2027  
**Repository:** Prakash-codeMaker/AI-ML-Files  
**Branch:** sovereign-tinyasr-student-distill-2026-12-30  
**Scope:** Correct the public-data fallback comparison with IndicConformer-600M. This document supersedes any prior description of the public FLEURS fallback as speaker-disjoint.

## 1. What failed, exactly

GitHub Actions run [#53298523389](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53298523389) completed setup, contract tests, the native SOVEREIGN CPU build, TinyASR weight verification and the IndicConformer checkpoint download. The official checkpoint download completed at 2,519,951,360 bytes and matched SHA-256:

\`5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426\`

Inference did not start. The sampler attempted to select a \`speaker_id\` column, but the pinned \`google/fleurs\` revision exposed only \`id\`, \`num_samples\`, \`path\`, \`audio\`, \`transcription\`, \`raw_transcription\`, \`gender\`, \`lang_id\`, \`language\` and \`lang_group_id\`. The workflow failed before decoding FLEURS audio or running either model. No metrics artifact was generated.

This is a dataset-schema incompatibility, not a model-quality result.

## 2. Why the current pinned run cannot make a speaker-disjoint claim

The failed job's actual `datasets` runtime reported these columns for the pinned `google/fleurs` revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`:

`id`, `num_samples`, `path`, `audio`, `transcription`, `raw_transcription`, `gender`, `lang_id`, `language`, `lang_group_id`.

It did **not** expose `speaker_id`. That live runtime schema is the reason this benchmark cannot sample or bootstrap speakers. The correction is scoped to this exact pinned snapshot and does not assert that every FLEURS revision lacks speaker metadata.

There is a documentation discrepancy worth checking before any future repin: the historical [Google FLEURS discussion about speaker IDs](https://huggingface.co/datasets/google/fleurs/discussions/7) records the maintainers saying they did not plan to release individual speaker IDs, while a later [Hugging Face dataset-card revision](https://huggingface.co/datasets/google/fleurs/blob/dcf80160cd77977490a8d32b370c027107f2407b/README.md) now shows `speaker_id` in its example and data-field list. That later README is not proof that the pinned runtime revision exposes the column; the failed job's logged feature list proves it did not.

Before upgrading the pinned revision, a dedicated metadata-only schema probe should verify that the actual streamed examples include a stable, meaningful `speaker_id` and that the source identifiers remain consistent across the metadata and audio passes. If that validation succeeds, the benchmark can return to speaker-cluster sampling; until then, utterance-level sampling is the defensible fallback.

It would be methodologically incorrect to substitute an utterance ID, file path or gender label for speaker identity. None of those fields establishes whether two recordings came from the same person.

## 3. Corrected public fallback protocol

The updated implementation uses the pinned public FLEURS TEST split and makes no speaker-disjoint claim.

- Languages: Assamese (\`as_in\`), Bengali (\`bn_in\`), Hindi (\`hi_in\`) and Odia (\`or_in\`).
- Sample: 40 utterances per language, 160 total.
- Selection: deterministic selection by a hash of the pinned TEST stream's zero-based row ordinal, source sample ID and gender, stratified proportionally across the publisher's available gender labels. The pinned stream contains repeated values in its id field, so the row ordinal disambiguates records within this exact revision. The source ID and row ordinal remain local and are not exported. The second audio pass must match the selected ID and gender at each selected ordinal.
- Model comparison: SOVEREIGN's pinned upstream TinyASR INT4 native CPU runtime versus the official public IndicConformer-600M NeMo checkpoint using CTC on CPU.
- Matching: both models receive the same selected local audio and known language code. Each audio waveform is paired by its SHA-256.
- Uncertainty: paired utterance-level bootstrap, stratified within language by the publisher's gender label, with 2,000 replicates. It is not a speaker-cluster bootstrap.
- Outputs: aggregate WER/CER, per-language metrics, latency, real-time factor, model/checkpoint hashes, model load time and peak process RSS. No per-utterance reference, hypothesis, audio, local path or sample ID is written to the report.

The checkpoint download is bounded to 8 GiB and verified against its pinned SHA-256. TinyASR runtime and weights remain revision-pinned and checksum-verified. No paid APIs or hosted paid compute are used.

## 4. Interpretation limits

1. **No speaker independence guarantee.** Speaker IDs are not published, so repeat-speaker correlation may remain in the sample. Utterance-level confidence intervals may be narrower than speaker-cluster intervals would be.
2. **Read speech only.** FLEURS does not substitute for conversational, noisy, spontaneous or field speech. The previously observed natural-speech gap remains central to the product risk.
3. **Public TEST exposure.** This is a reproducible public benchmark sample, not a hidden benchmark. Its results are not blind-generalisation evidence.
4. **Known language label.** Both systems receive the language code; automatic language identification and code-switching are not assessed by this comparison.
5. **Not a reproduction of the AACL IndicVoices test.** A separate IndicVoices workflow is still required for a speaker-disjoint natural-speech evaluation. That workflow remains gated on the account holder accepting access and configuring the repository \`HF_TOKEN\` secret.
6. **No promotion.** This benchmark is diagnostic evidence only. It cannot alone authorize student training, production routing, a model claim or a release-quality assertion.

## 5. Updated code and rerun

Implementation:
- \`experiments/benchmark_sovereign_vs_indicconformer_fleurs.py\`
- \`experiments/test_sovereign_indicconformer_fleurs.py\`
- \`.github/workflows/sovereign-indicconformer-fleurs-public-checkpoint.yml\`

The new contract tests cover:
- the actual FLEURS metadata columns used by this protocol;
- deterministic sample selection and proportional gender-stratum quotas;
- deterministic row-ordinal disambiguation for repeated source IDs, fail-closed missing IDs, and cross-pass ID/gender consistency;
- paired utterance-level bootstrap and identical-audio matching;
- Hindi's separate TinyASR pack;
- audio conversion and NeMo hypothesis unwrapping.

**Status at this document revision:** the repeated-ID sampler fix passed contract tests. The subsequent full run passed setup, native runtime build, model-pack verification and checkpoint SHA-256 verification, selected the requested 40 clips in Assamese, Bengali and Hindi, then exposed an output-validation bug when an Odia gender stratum had a zero quota. The check is being corrected to normalize absent observed strata to zero; no inference or score was produced by that failed run.

