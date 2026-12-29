# SOVEREIGN — Indic DiarBench locked four-language evaluation protocol

**Status:** Metadata/Parquet-footer preflight passed; ASR evaluation has not been run and the publisher TEST rows remain unopened.  
**Dataset:** `sarvamai/indic-diarbench`  
**Immutable dataset revision:** `2edac741ebf5aa3b669dfef9a584ddb344d210e4`  
**Split:** `test` only, for each selected language configuration.  
**License declared by the dataset card:** CC BY 4.0.

## Why this is the next external benchmark

Indic DiarBench is a natural multi-speaker speech benchmark with human-corrected speaker-attributed, time-aligned transcripts. The public card declares 1,164 clips across 22 scheduled languages and about 108 hours. The 1,164 clips come from 590 source recordings; 47 recordings contribute more than one clip and one source contributes 21. Samples sharing a `recording_id` are therefore correlated and must be grouped for uncertainty estimates.

The target four-language coverage is approximately **27.9 hours**:

| Language | Near field | Far field | In the wild | Total | Reported overlap |
|---|---:|---:|---:|---:|---:|
| Assamese | 1.5 h | — | — | 1.5 h | 13.9% |
| Bengali | 4.4 h | 4.1 h | 4.1 h | 12.6 h | 7.8% |
| Hindi | 4.2 h | 4.0 h | 2.5 h | 10.7 h | 16.6% |
| Odia | 1.5 h | — | 1.6 h | 3.1 h | 11.1% |

Near-field covers all 22 languages; far-field covers the eight largest languages; in-the-wild covers ten. The in-the-wild annotations do not provide cross-recording speaker IDs in the paper, so they must not be treated as a speaker-disjoint identity graph. `recording_id` remains the safe grouping key for all conditions.

This is a stronger external conversational test than the two previous pilots:
- IndicContextEval provides useful speaker-cluster evidence in Bengali, Hindi and Odia but is not a four-language conversational benchmark and has no publisher-defined split.
- The Humyn sample covered Assamese, Bengali and Hindi but had only two source recordings per language and a single publisher split; it is diagnostic, not final held-out evidence.
- eQOURSE was a small natural-speech smoke test with one recording per language.

## Provenance and revision lock

The canonical repository is `sarvamai/indic-diarbench`. The dataset card's usage snippet refers to `sarvam/indic-diarbench-new`; that alternate dataset ID was not found by the connected Hub lookup. Do **not** silently switch to it. The preflight uses the canonical ID and the fixed commit above and fails closed if its configurations or schema do not load.

The pinned revision includes these four language test Parquet files:
- Assamese: approximately 161 MB.
- Bengali: approximately 1.38 GB.
- Hindi: approximately 1.22 GB.
- Odia: approximately 356 MB.

The four compressed Parquet shards total approximately 3.12 GB. The preflight uses streaming iteration and reads no more than three metadata rows per language by default. It sets the Audio feature to `decode=False`, and its artifact contains only schema names, counts and validation diagnostics.

The repository README at the pinned revision declares one `test` split per language configuration. Preserve the exact dataset ID, commit SHA, language config names, split, license and source attribution in every result.

## Evaluation contract — do not weaken

1. **Locked test only.** No training, fine-tuning, pseudo-labelling, calibration, prompt selection, decoding changes, threshold choice or route selection may use these test rows. Freeze the model revisions, language mappings, normalization, decoding settings and primary metric before launching the ASR evaluation. The test is a one-time external estimate, not a development set.
2. **Recording-level grouping.** Use `recording_id` as the paired sampling and bootstrap cluster. Never treat clips from one source recording as independent. Preserve the three `dataset_type` strata separately. Do not infer source identity from `sample_id`.
3. **Audio and annotation preflight.** Verify that `audio` is readable 16 kHz mono, `duration_seconds` matches the waveform within a documented tolerance, transcript turns have numeric or parseable `start_time` and `end_time`, and turn intervals lie within the clip. Confirm actual transcript keys and whether both native-script and normalized reference forms are present before selecting the reference field. The README documents both native-script and normalized transcription conventions; do not assume a second field name until the actual row is inspected.
4. **ASR-only primary track.** Current SOVEREIGN recognizers return text only and do not produce speaker labels. Therefore the initial evaluation may report turn-crop WER/CER only, with oracle reference turn boundaries. It must not claim DER, cpWER or WDER, which require diarization/speaker-attribution output.
5. **Overlap handling.** For the primary turn-crop track, exclude turns whose interval overlaps another speaker's turn. Where speaker identity is absent or ambiguous, treat any overlapping annotation interval as an overlap risk and exclude it from the primary score. Report counts and audio duration excluded for overlap. Keep overlap-heavy samples as a separately described stress set; do not combine them with the clean-turn WER until a defensible multi-speaker scoring method exists.
6. **No synthetic diarization.** Do not invent speaker labels, globally join speaker IDs across recordings, or claim speaker-attributed transcription from a text-only recognizer. For in-the-wild, do not use local speaker labels as cross-recording identities.
7. **Matched audio.** All candidate models must process exactly the same retained turn crops, with the same sample-rate, channel, boundary and normalization policy. Store a waveform hash for each crop and assert exact equality of crop sets across models.
8. **Metrics.** Report per-language and per-condition WER/CER; macro and micro aggregates only for the languages/conditions actually covered; paired confidence intervals clustered by recording within language and condition; segment count; unique recording clusters; overlap exclusion counts; model load time; p50/p90 latency; mean RTF; peak RSS where available; CPU provider and thread count. Never fill a missing language/condition with zero.
9. **Privacy.** Do not upload audio, transcript text, raw sample IDs, recording IDs, speaker IDs, demographics, file paths or decoded hypotheses. Artifact rows may contain opaque hashes, language/condition, error counts, lengths and timings only. Keep a local provenance manifest if needed; never place identifiers in GitHub artifacts.
10. **Attribution.** Preserve CC BY 4.0 attribution and cite Mehendale et al., *Indic DiarBench: A Multilingual Joint Diarization and ASR Benchmark for Indian Languages*, Interspeech 2026, DOI `10.21437/Interspeech.2026-2484`.

## Candidates to freeze for the first matched pass

- Pravega v1 beam + LM (current conservative full-context baseline).
- IndicConformer-600M public INT8 ONNX CTC.
- IndicConformer-600M public INT8 ONNX RNNT.
- SraVaani 1.5 community Q8_0 GGUF (speed/quality comparator, not an accuracy-leading expectation).

All model revisions and runtime commits must be copied from the competitive registry and pinned before the benchmark is dispatched. Each candidate must run offline after its public model files are cached. No hosted API, paid inference endpoint or gated checkpoint is involved in this protocol.

## Preflight implementation

- Runner: `experiments/indic_diarbench_preflight.py`.
- Tests: `experiments/test_indic_diarbench_preflight.py`.
- Workflow: `.github/workflows/sovereign-indic-diarbench-preflight.yml`.
- Preflight inspects only the immutable repository/config metadata and Parquet feature metadata via the dataset builder. It verifies all 22 language configuration names, the four target configurations, that the only declared split is `test`, the required top-level features, the nested speaker-attributed transcript fields and the audio feature metadata. It does **not** iterate the test split, read test rows, decode audio, or materialize transcript values.
- The preflight must pass before an evaluator is written or any model inference begins. The public card declares a test-only split; do not invent or fall back to a `train` split. If the pinned feature metadata differs from the documented card, update the protocol and tests first; do not read rows to patch around the mismatch or switch revisions.
- Unit tests use synthetic feature metadata and verify that no row values or identifiers are emitted. The GitHub artifact stores only configuration names, feature names/types, declared split names and metadata-level counts/bytes.
- Successful preflight: [GitHub Actions run 52566974313](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52566974313), artifact `18163564528`. All 22 language configs expose only a `test` split. The four target Parquet footers were checked using HTTP range reads; **zero row batches, audio payloads or transcript values were read**. All 12 synthetic unit tests passed.
- Target shard metadata from Parquet footers: Assamese 27 rows / 4 row groups; Bengali 104 / 11; Hindi 94 / 10; Odia 48 / 7. Total: **273 test clips across four Parquet files and 32 row groups**. These are footer counts, not row contents.
- Confirmed top-level Arrow fields: `audio`, `recording_id`, `language`, `annotated_transcript`, `dataset_type`, `sample_id`, `num_speakers`, `num_segments`, `duration_seconds`. The audio field is `struct<bytes: binary, path: string>`; the transcript field is `list<struct<speaker_id: string, transcript: string, start_time: double, end_time: double>>`. The actual annotation/time values have not been read.
- This preflight is complete. It confirms only schema and split declarations; evaluator correctness, crop alignment and ASR quality remain untested.

## Decision rule

A positive ASR finding is a lower paired WER on the same retained turn crops, with a recording-clustered confidence interval that excludes zero and no material CER regression. Results must be discussed separately by language and acoustic condition. An aggregate four-language score cannot hide an Odia or Assamese regression. No default CLI change follows directly from this locked test; it must be considered alongside the separate DEV evidence and the product's latency/memory budget.

## Sources

- Dataset card and pinned row schema: https://huggingface.co/datasets/sarvamai/indic-diarbench/blob/2edac741ebf5aa3b669dfef9a584ddb344d210e4/README.md
- Pinned Assamese test Parquet: https://huggingface.co/datasets/sarvamai/indic-diarbench/tree/2edac741ebf5aa3b669dfef9a584ddb344d210e4/Assamese
- Pinned Bengali test Parquet: https://huggingface.co/datasets/sarvamai/indic-diarbench/tree/2edac741ebf5aa3b669dfef9a584ddb344d210e4/Bengali
- Pinned Hindi test Parquet: https://huggingface.co/datasets/sarvamai/indic-diarbench/tree/2edac741ebf5aa3b669dfef9a584ddb344d210e4/Hindi
- Pinned Odia test Parquet: https://huggingface.co/datasets/sarvamai/indic-diarbench/tree/2edac741ebf5aa3b669dfef9a584ddb344d210e4/Odia
- Paper: https://arxiv.org/abs/2607.23808
