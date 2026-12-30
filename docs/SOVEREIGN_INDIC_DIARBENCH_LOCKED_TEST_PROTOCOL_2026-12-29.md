# SOVEREIGN — Indic DiarBench locked four-language evaluation protocol

**Status:** Metadata preflight passed; the one-time TEST evaluation was attempted on 30 December 2026 but stopped during annotation validation before ASR inference or metric generation. The test split has been opened and is not available for subsequent tuning or reruns of this candidate.  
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

The four compressed Parquet shards total approximately 3.12 GB. A metadata-only preflight inspected the four target Parquet footers with HTTP range reads. It did not iterate rows, download audio payloads or read transcript values. The footer reports Assamese 27 rows / 4 row groups, Bengali 104 / 11, Hindi 94 / 10, and Odia 48 / 7: **273 test clips across four Parquet files and 32 row groups**.

The verified Arrow schema is `audio: struct<bytes: binary, path: string>`; and `annotated_transcript: list<struct<speaker_id: string, transcript: string, start_time: double, end_time: double>>`, alongside `recording_id`, `language`, `dataset_type`, `sample_id`, `num_speakers`, `num_segments`, and `duration_seconds`. The time units/values themselves have not been inspected in the preflight; the frozen evaluator requires numeric seconds and will fail closed on incompatible values.

The repository README at the pinned revision declares one `test` split per language configuration. Preserve the exact dataset ID, commit SHA, language config names, split, license and source attribution in every result. This test is public and is a SOVEREIGN-held-out release check, not a secret or globally uncontaminated benchmark.

## Evaluation contract — do not weaken

1. **Locked test only.** No training, fine-tuning, pseudo-labelling, calibration, prompt selection, decoding changes, threshold choice or route selection may use these test rows. Freeze the model revisions, language mappings, normalization, decoding settings and primary metric before launching the ASR evaluation. The test is a one-time external estimate, not a development set.
2. **Recording-level grouping.** Use `recording_id` as the paired sampling and bootstrap cluster. Never treat clips from one source recording as independent. Preserve the three `dataset_type` strata separately. Do not infer source identity from `sample_id`.
3. **Audio and annotation contract.** Decode the encoded audio, downmix to mono and resample to 16 kHz. Verify that waveform duration agrees with `duration_seconds` within the documented tolerance. The nested segment contract is `speaker_id`, `transcript`, numeric `start_time`, and numeric `end_time`; fail closed for missing labels, empty text, non-finite times or invalid bounds. Preserve all annotated words, including English parenthetical material; do not transliterate. CER is computed over Unicode extended grapheme clusters (regex `\\X`), not raw code points, to avoid over-counting Indic conjuncts and combining sequences.
4. **Track A — non-overlapping ASR (primary).** Score turns that do not overlap a different speaker's turn. Crop each with a fixed **150 ms context margin on each side**, clipped to the clip bounds. Report native/mixed-script per-language macro/micro WER and CER, plus per-condition slices and coverage.
5. **Track B — overlap robustness (separate stress track).** Score turns that do overlap another speaker using the same 150 ms crop policy. Report this separately and never mix it into Track A's primary WER/CER.
6. **No synthetic diarization.** Do not invent speaker labels, globally join speaker IDs across recordings, or claim speaker-attributed transcription from a text-only recognizer. For in-the-wild, do not use local speaker labels as cross-recording identities.
7. **Matched audio.** All candidate models must process exactly the same retained turn crops, with the same sample-rate, channel, boundary and normalization policy. Store a waveform hash for each crop and assert exact equality of crop sets across models.
8. **Metrics.** Report per-language and per-condition WER/CER; macro and micro aggregates only for the languages/conditions actually covered; paired confidence intervals clustered by recording within language and condition; segment count; unique recording clusters; overlap exclusion counts; model load time; p50/p90 latency; mean RTF; peak RSS where available; CPU provider and thread count. Never fill a missing language/condition with zero.
9. **Privacy.** Do not upload audio, transcript text, raw sample IDs, recording IDs, speaker IDs, demographics, file paths or decoded hypotheses. Artifact rows may contain opaque hashes, language/condition, error counts, lengths and timings only. Keep a local provenance manifest if needed; never place identifiers in GitHub artifacts.
10. **Attribution.** Preserve CC BY 4.0 attribution and cite Mehendale et al., *Indic DiarBench: A Multilingual Joint Diarization and ASR Benchmark for Indian Languages*, Interspeech 2026, DOI `10.21437/Interspeech.2026-2484`.

## Candidates to freeze for the first matched pass

The first runnable local CPU matrix implemented in `experiments/indic_diarbench_evaluator.py` is deliberately narrower:

- Pravega v1 beam + LM (`dheeyantra/pravega-streaming-asr-v1`, pinned revision in the evaluator).
- IndicConformer-600M third-party public INT8 ONNX CTC and RNNT export (`yashwork-byte/indic-conformer-600m-int8-onnx`, pinned revision in the evaluator).

This is **not** the official gated SraVaani checkpoint, the original official IndicConformer NeMo checkpoint, or a full reproduction of the publisher comparator matrix. SraVaani Q8_0, Saaras/Gemini APIs and other systems are not included in this first pass. Do not label the third-party ONNX export as an official checkpoint. The exact repository IDs/revisions are recorded in the evaluator and competitive registry.

All local candidates must pass the synthetic-silence model-cache preflight, then run offline after assets are cached. No hosted API, paid inference endpoint or gated checkpoint is involved in this first pass.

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
- This preflight is complete. It confirms only config/split declarations and Parquet schema metadata; it does not verify waveform contents, row annotation values, crop alignment or ASR quality.

## Frozen evaluator implementation and execution gate

- Shared contract: `experiments/indic_diarbench_contract.py`; evaluator: `experiments/indic_diarbench_evaluator.py`; synthetic tests: `experiments/test_indic_diarbench_evaluator.py`.
- Track A and Track B use fixed 150 ms context padding, the same decoding/sample-rate policy, and identical crop hashes across candidates. Track B is always reported separately.
- The recording-cluster bootstrap resamples complete `recording_id` groups within language. All rows and all acoustic conditions from a selected recording remain together in each resample.
- The model preflight must run first and smoke-test every frozen backend on synthetic silence. Its manifest binds the model revisions, dataset revision, source commit and evaluator-script SHA-256. The locked evaluation requires that exact manifest and runs model loading offline.
- **Completed model-cache preflight:** [Actions run 52575295100](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52575295100), artifact `18168230772`, source commit `9262eab9c605a1ff4e602f844c59fdab7816d251`. The evaluator blob at that source commit matches the current branch version.
- Runtime: PyTorch `2.6.0+cpu`, 4 threads, CUDA not built and unavailable; all 27 active IndicConformer ONNX sessions reported exactly `CPUExecutionProvider`. The runtime’s available-provider list also contained Azure, but no model session attached to it.
- Synthetic-only timing: IndicConformer model load 8.98 s; mean one-second silence inference 0.212 s CTC, 0.219 s RNNT, and 0.414 s Pravega beam across the four languages. First/next Pravega model loads were 14.08 s (Assamese), 3.62 s (Bengali), 4.05 s (Hindi) and 3.51 s (Odia). Peak RSS was 2,812.71 MB. These are warmup/cache readiness measurements, **not real-speech latency or ASR accuracy**.
- Manifest confirms zero dataset rows read, no dataset audio downloaded, and no transcript values read. Publisher TEST remains unopened.
- The separate manual/commit-gated model-cache workflow is `.github/workflows/sovereign-indic-diarbench-model-preflight.yml`. It may be run with the manual `RUN_MODEL_PREFLIGHT` choice or by a commit whose exact message is `RUN SOVEREIGN DIARBENCH MODEL CACHE PREFLIGHT`. It installs no dataset-reader dependencies, reads no Parquet metadata/rows, and only uses synthetic silence for model inference. It pins PyTorch 2.6.0 to the official CPU wheel index, asserts `torch.version.cuda is None`, and installs `urllib3` plus Unicode `regex` explicitly. Its artifact is the model-preflight JSON only. This avoids PyPI's CUDA-default PyTorch wheels from 2.11 onward; see the [official PyTorch release notes](https://github.com/pytorch/pytorch/releases).
- Synthetic evaluator CI passed in [Actions run 52575114432](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52575114432): compilation, all **20 synthetic tests**, and the guard confirming no dataset rows or model assets were loaded.
- Full-length audio crops are spooled temporarily as float32 on local disk. Inference reads one crop at a time; the temporary directory is removed in a `finally` cleanup. The spool is not uploaded and does not contain transcript/reference text or row identifiers.
- Synthetic evaluator CI is isolated from the dataset: it uses generated waveforms/turn fixtures only. The official locked evaluator is a separate manual-only workflow, `.github/workflows/sovereign-indic-diarbench-locked-evaluation.yml`, and requires the explicit `RUN_ONCE` input. Do not start it until the evaluator tests and model preflight have passed and the account holder intentionally authorizes opening the publisher TEST rows.
- The evaluator writes only one aggregate `summary.json`; it does not export audio, transcripts, hypotheses, sample IDs, recording IDs, speaker IDs or demographics. Model preflight writes a separate manifest containing only pinned model/dataset revisions, timings and CPU/runtime metadata. The temporary crop spool is local-only and deleted in `finally`; no audio crops are included in the evaluation artifact. It reports Track A, Track B, per-language/per-condition WER/CER, recording-cluster intervals, model-load time, latency, RTF and peak RSS. CER is computed on Unicode extended grapheme clusters (regex `\X`) after NFC/casefold/punctuation normalization.
- The first pass is ASR-only and cannot claim DER, cpWER or WDER. No default CLI route is changed using these public test results.

## Decision rule

A positive ASR finding is a lower paired WER on the same retained turn crops, with a recording-clustered confidence interval that excludes zero and no material CER regression. Results must be discussed separately by language and acoustic condition. An aggregate four-language score cannot hide an Odia or Assamese regression. No default CLI change follows directly from this locked test; it must be considered alongside the separate DEV evidence and the product's latency/memory budget.

## Sources

- Dataset card and pinned row schema: https://huggingface.co/datasets/sarvamai/indic-diarbench/blob/2edac741ebf5aa3b669dfef9a584ddb344d210e4/README.md
- Pinned Assamese test Parquet: https://huggingface.co/datasets/sarvamai/indic-diarbench/tree/2edac741ebf5aa3b669dfef9a584ddb344d210e4/Assamese
- Pinned Bengali test Parquet: https://huggingface.co/datasets/sarvamai/indic-diarbench/tree/2edac741ebf5aa3b669dfef9a584ddb344d210e4/Bengali
- Pinned Hindi test Parquet: https://huggingface.co/datasets/sarvamai/indic-diarbench/tree/2edac741ebf5aa3b669dfef9a584ddb344d210e4/Hindi
- Pinned Odia test Parquet: https://huggingface.co/datasets/sarvamai/indic-diarbench/tree/2edac741ebf5aa3b669dfef9a584ddb344d210e4/Odia
- Paper: https://arxiv.org/abs/2607.23808


## TinyASR frozen-candidate addendum (30 December 2026)

The frozen model matrix now includes upstream TinyASR INT4 in addition to Pravega and IndicConformer CTC/RNNT. TinyASR provenance is pinned to runtime commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, model snapshot `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`, and native C API v10. The Hindi Zipformer pack is kept separate from the Assamese/Bengali/Odia Zapformer pack.

The workflow builds the native library from the exact runtime commit, downloads both pinned INT4 packs and VAD, and checksums the archives and decompressed assets. The synthetic-silence preflight verifies the runtime binary, Python binding, C bridge and asset fingerprints. It smoke-tests Hindi, Assamese, Bengali and Odia without accessing any dataset split. The locked test run rejects any mismatch against that preflight manifest.

At evaluation, TinyASR uses explicit language selection with full-context file mode and beam 4. It receives the exact same Track A and Track B turn crops and normalization as the other systems. This is ASR-only: no speaker diarization or automatic language identification is inferred from its output. Only the aggregate summary is uploaded.

The synthetic-only DiarBench evaluator suite passed in [Actions run 52687718102](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52687718102). The publisher TEST split remains unopened as of this addendum. The eventual locked run is a one-time final evaluation; results must not be reused to train, pseudo-label, tune, route or select a modified checkpoint. Any future candidate requires independent development data and a new declared release evaluation.

## One-time locked evaluation execution record (30 December 2026)

Workflow [run 52688505338](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52688505338) completed its pinned CPU model preflight successfully. TinyASR native runtime/API and both quantized pack groups passed their synthetic checks; the weight packs and VAD matched the generated hash/byte manifest. Pravega and IndicConformer loaded on CPU. PyTorch was CPU-only and CUDA was unavailable. The preflight manifest recorded zero dataset rows, audio or transcripts read during that preflight.

After preflight verification, the locked evaluator opened the pinned publisher TEST stream and stopped in annotation validation with an invalid segment time interval. This occurred before audio decoding, model scoring, crop spooling or metric generation. The job therefore produced no ASR metrics. The sole artifact [18215410731](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52688505338/artifacts/18215410731) is the synthetic-only model-preflight manifest; no evaluation summary was uploaded.

Because this is a one-time public-test gate and an annotation contract failure rather than an infrastructure interruption, this candidate is not rerun against the same TEST split. Do not modify the validator based on this test observation and then treat a second score as an untouched result. Future development must use a separate development corpus/split. This run is an execution failure, not evidence for or against TinyASR ASR quality.
