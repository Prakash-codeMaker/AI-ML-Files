# SOVEREIGN — IndicVoices natural-speech validation and speaker audit plan

**Status:** source identified and current public metadata inspected; access gate not accepted by the account holder; no dataset rows, audio or transcripts downloaded.  
**Dataset:** `ai4bharat/IndicVoices`  
**Metadata snapshot inspected:** README commit `c96f9088f138cf89d419da7e8e643e1f05c00a87` (pin this full dataset revision for the first approved audit; re-check the repository HEAD and metadata before execution).  
**Declared license:** CC BY 4.0.  
**Target:** Assamese, Bengali, Hindi and Odia.

## 1. Why this is the next source

IndicVoices is the strongest identified next source for SOVEREIGN's four-language natural-speech work. The current dataset card describes 23.7K hours across 22 languages and approximately 51K speakers, spanning read, extempore and conversational speech. It states that 11.2K hours have been transcribed. This is a materially better fit for natural speech than the small Humyn/eQOURSE pilots or read-speech-only FLEURS.

The dataset is gated. Its published use instructions require an authenticated Hugging Face access token. The connector currently identifies the repository as gated. The account holder must review and accept the current access conditions personally before any data access. Do not use mirrors or derivative public aggregators to bypass that gate.

## 2. Current public metadata snapshot

The README at the pinned revision exposes the following fields for the four target-language configurations:

- `audio_filepath` (Audio feature)
- `text`, `verbatim`, `normalized`
- `duration`, `lang`, `samples`
- `speaker_id`
- `scenario`, `task_name`
- additional demographic/geographic fields such as age group, gender, area, district, state and occupation
- `verification_report`, `unsanitized_verbatim`, `unsanitized_normalized`

Only the minimum fields needed for speech evaluation should be read. In particular, do not export raw `speaker_id`, demographic fields or unsanitized annotation columns to public artifacts. The speaker identifiers should be transformed locally using a private HMAC secret; raw values and the HMAC key must never leave the private evaluation environment.

### Publisher-declared row counts in the current README

| Language | Config | VALID rows | TRAIN rows |
|---|---|---:|---:|
| Assamese | `assamese` | 5,062 | 469,187 |
| Bengali | `bengali` | 4,009 | 335,367 |
| Hindi | `hindi` | 5,530 | 445,160 |
| Odia | `odia` | 5,245 | 394,263 |
| **Total** | | **19,846** | **1,643,977** |

These are metadata row counts, not measured hours or accepted/verified ASR clips. The README lists only publisher TRAIN and VALID splits for these configs. Do not assume an independent publisher TEST split exists. The 2024 IndicVoices paper describes a speaker-exclusive test set relative to training, but that does not prove the same held-out package is exposed by this current Hub snapshot. Until its availability and exact revision are verified, treat the paper's test set as unavailable rather than assuming that `valid` is the paper's test split.

## 3. Required gate and preflight sequence

1. The account holder reviews the current [official IndicVoices dataset page](https://huggingface.co/datasets/ai4bharat/IndicVoices) and accepts its gate conditions.
2. Confirm a permitted access credential in the private execution environment. Do not put the user's HF OAuth credential in GitHub, source files, logs or public artifacts.
3. Re-resolve the exact dataset repository HEAD and compare its README/schema to the pinned metadata commit above. If the repository or schema changed, create a new dated protocol and pin a new immutable revision before loading rows.
4. Preflight only the four target configurations and the expected fields. Confirm the split inventory and row counts. No audio decoding or transcription inference during this phase.
5. Verify that the speaker identifier is stable and meaningful across all four target language configs. If IDs are locale-scoped rather than global, do not infer cross-language speaker identity; record that limitation.
6. Stream/inspect only the minimal metadata needed to calculate speaker overlap and split coverage. Avoid downloading or materializing full audio merely to perform the overlap audit.
7. If a metadata-only projection is not supported by the gated dataset endpoint or requires downloading full audio shards, stop and ask for an approved private storage/compute plan instead of silently pulling large data.
8. Run a complete HMAC-based TRAIN↔VALID speaker-overlap audit per language. Report counts only. If any speaker crosses the split, VALID is not speaker-disjoint for that language and must not be used as a speaker-independent benchmark.
9. Check whether the original paper's speaker-exclusive test package is actually present in the approved release and can be accessed under the same terms. Pin it separately if available. If not, reserve speaker groups from publisher TRAIN into internal TRAIN/DEV/held-out partitions using a private HMAC split seed; call the result an internal speaker-held-out test, not the publisher's test.
10. Inspect the `scenario` and `task_name` distributions and durations by language. Confirm which examples are read, extempore, conversational or other source-defined tasks. Do not infer domains from filenames or demographic attributes.
11. Only after the metadata audit passes should the permitted audio subset be materialized for a locked DEV evaluation. Keep publisher VALID out of training and pseudo-labeling.

## 4. Benchmark design after access and split audit

- Primary readout: four-language macro and micro WER/CER, per-language WER/CER, exact matched clip coverage, duration-weighted metrics, and per-domain metrics by source-provided `scenario`/`task_name`.
- Uncertainty: paired bootstrap by speaker HMAC, with the same bootstrap draws across systems. If speaker IDs do not support global identity across languages, resample within language and report language-specific intervals plus a clearly defined unweighted macro.
- Baselines: Pravega beam+LM; the already-pinned IndicConformer CTC/RNNT candidates; the official SraVaani 1.5 only after its own gate is accepted. TinyASR remains research-only until its conflicting license metadata is resolved.
- Audio protocol: preserve the source-defined sampling rate/annotation timing; validate audio integrity, duration, transcript non-emptiness, Unicode/script, duplicates and speaker identity consistency before inference.
- Leakage policy: publisher VALID is DEV only. Do not tune on an internal held-out speaker partition. If a future final locked test is needed, create it from publisher TRAIN using speaker-HMAC partitioning only after official VALID is frozen and audited; do not reuse Indic DiarBench's consumed TEST.
- Privacy: keep all audio, transcripts, raw speaker IDs, HMAC keys and per-record hypotheses in private storage. GitHub artifacts may contain only approved aggregate counts/metrics, with no record IDs or speaker pseudonyms.

## 5. Why we are not choosing the alternatives as the main four-language track

- **eQOURSE/multilingual-speech:** covers all four languages and has speaker/recording annotations, but the existing SOVEREIGN pilot was only 41 segments / one source recording per language; it is already used as exploratory evidence and is too small for a fresh independent evaluation.
- **Humyn multi-speaker ASR:** has natural two-speaker conversations and CC BY 4.0 metadata, but its available release is a single TRAIN split with only 37 source recordings overall; the existing SOVEREIGN sample covered Assamese, Bengali and Hindi only, two recordings per language, and no Odia. It is not a publisher-held-out four-language benchmark.
- **Silencio spontaneous speech:** is non-commercially licensed, contains no Assamese or Odia, and human-validated transcripts are available on request rather than in the public row set.
- **Indic DiarBench:** its one-time locked TEST attempt failed annotation time-bound validation in every target language before ASR inference. The revision is consumed and the workflow is retired; do not rerun or repair the validator using that TEST data.

## 6. Decision

IndicVoices is the next priority natural-speech source, but execution remains blocked on the account holder's gate acceptance. After that, the first executable task is a metadata-only schema and speaker-overlap audit—not model training and not an accuracy claim. If speaker disjointness cannot be established without unsafe or oversized data access, stop and revise the data plan rather than label the split speaker-safe.

## References

- Official dataset page and current README: https://huggingface.co/datasets/ai4bharat/IndicVoices
- IndicVoices paper: https://arxiv.org/abs/2403.01926
- Repository metadata snapshot: `c96f9088f138cf89d419da7e8e643e1f05c00a87`


## 7. Implemented metadata-only audit runner

The repository now contains:

- `experiments/audit_indicvoices_speaker_overlap.py`
- `experiments/test_audit_indicvoices_speaker_overlap.py`
- `.github/workflows/sovereign-indicvoices-audit-tests.yml`
- `.github/workflows/sovereign-indicvoices-metadata-audit.yml`

The synthetic CI check passed in [Actions run 52807948389](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52807948389): all **6 tests** passed, including Parquet projection, HMAC handling, fail-closed file mapping and the access-review guard. The synthetic tests accessed no Hub data.

### Why the runner uses Parquet column projection

The Dataset Viewer `/rows` endpoint returns the contents of each selected row and all its columns, so it is deliberately not used for this audit. See the [official rows endpoint documentation](https://huggingface.co/docs/dataset-viewer/main/en/rows).

Instead, the runner resolves Parquet files at the immutable dataset commit and asks PyArrow to read only `speaker_id`, `scenario`, `task_name`, `duration` and `lang`. Parquet is columnar, so projection pushdown reads only the selected column chunks; the [official Parquet documentation](https://huggingface.co/docs/dataset-viewer/parquet) describes this behaviour. Before opening a Parquet file, the runner makes a one-byte HTTP Range request and aborts unless the server returns a valid partial-content response. It will not fall back to a full-file download or the unprojected `/rows` endpoint.

The output contains only per-language/per-split row counts, unique-speaker counts, TRAIN↔VALID overlap counts, duration totals and domain-category histograms. Raw speaker IDs and keyed HMAC values stay in memory for the comparison and are never written to the report. Audio and transcript fields are not projected, downloaded or decoded.

### Operator setup required before the gated run

The account holder must first review and accept the current conditions on the [official IndicVoices page](https://huggingface.co/datasets/ai4bharat/IndicVoices). The code does not accept terms or infer acceptance from the presence of an authenticated token.

Then, in the repository's GitHub Settings → Secrets and variables → Actions, create these private repository secrets:

- `HF_TOKEN`: a Hugging Face read token belonging to the account that has already been granted access to IndicVoices.
- `SOVEREIGN_SPEAKER_HMAC_KEY`: a random secret with at least 32 characters. Generate one locally, for example with `python -c "import secrets; print(secrets.token_hex(32))"`. Never paste this key into chat or commit it.

Once the gate has been accepted and both secrets are present, open Actions → **SOVEREIGN IndicVoices metadata-only speaker overlap audit** → Run workflow. Tick `confirm_access_reviewed` only after personally reviewing/accepting the current gate conditions. The workflow is manual-only and is not triggered by code pushes. It uploads only the aggregate metadata report.

If the pinned Parquet layout cannot be mapped unambiguously, if the file server does not honour byte-range reads, if the expected row counts/schema differ, or if the access token has not been granted, the run stops rather than switching revisions, downloading complete files or skipping columns.
