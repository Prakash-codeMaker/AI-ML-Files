# SOVEREIGN TinyASR distillation data contract

This contract governs `experiments/pseudo_label_tinyasr.py` and every future student-training manifest.

## One JSON object per recording/cut

Required fields:

| Field | Meaning |
|---|---|
| `audio_path` | Path relative to the supplied audio root, or an absolute path contained inside that root. |
| `audio_sha256` | SHA-256 of the exact source audio file bytes. |
| `language` | One of `assamese`, `bengali`, `hindi`, `odia`. |
| `speaker_hmac` | Stable 64-character HMAC-SHA256 identifier for the speaker, produced with a private project secret. |
| `split` | Exactly `train` for pseudo-labelling. `dev`, `valid`, `validation`, `test`, `eval` and unknown values are rejected. IndicVoices calls its held-out split `valid`; FLEURS calls its held-out split `validation`. |
| `dataset_id` | Exact upstream dataset repository/name. |
| `dataset_revision` | Immutable dataset commit or release revision; moving aliases such as `main`, `master`, `latest` are rejected. |
| `license` | License identifier of the dataset and recording. |
| `license_source` | URL or local provenance record supporting the license identifier. |

No reference transcript is needed to create teacher labels. When gold references exist, they should be kept in a separate gold-training manifest and never overwritten by pseudo labels.

## Teacher agreement

The first pass uses two independent sequence teachers:

- TinyASR INT4, correct native pack for the requested language.
- SOVEREIGN Pravega beam+LM, pinned to the revision in the student config.

Both are run on the same mono 16 kHz waveform. A pseudo-label is accepted only when both outputs are non-empty, the language is explicit, and normalized character-edit similarity is at least 0.88. TinyASR's text is used as the candidate target; both raw teacher outputs and the agreement score are retained in the local training manifest for audit.

This is a noise filter, not proof that the label is correct. Agreement can preserve shared systematic errors. Gold data remains the accuracy anchor, and dev/test data is never pseudo-labelled.

## Split and speaker isolation

- This script accepts TRAIN only. It fails closed on any non-TRAIN row. IndicVoices uses `train` / `valid`; FLEURS uses `train` / `validation`. Both held-out split names are forbidden for pseudo-labelling.
- Dataset revision, license and source audio hash are required per row.
- Duplicate audio hashes are rejected.
- Speaker HMACs are required. The secret used to generate them must not be committed or uploaded.
- When making DEV/TEST, split by speaker HMAC and recording group before generating teacher outputs.
- Do not reuse the exact same speaker across TRAIN/DEV/TEST.
- Publisher TEST is never loaded by the pseudo-labelling workflow.
- If the source does not provide speaker identity, mark it as unavailable in a separate dataset note; do not manufacture a speaker-disjoint claim.

## Output privacy

The JSONL output includes local paths, language, source metadata, teacher hypotheses and the accepted target transcript. It is training material and must stay in protected local storage. Do not upload it to GitHub Actions artifacts or public repository branches. CI may upload aggregate counts and error categories only; no audio, speaker identifiers, transcripts or per-record hypotheses.

## Dataset licensing

Every source dataset must be reviewed independently. Record the original dataset license and source URL; TinyASR's Apache-2.0 model/runtime license does not change the license of training data. Preserve attribution and any share-alike or other terms attached to each corpus. The initial candidate sources are FLEURS (CC-BY-4.0) and IndicVoices (CC-BY-4.0), subject to the exact revision and terms of the individual files used.

## Acceptance and audit

For each language, retain counts of:
- input TRAIN cuts
- duplicate/hash failures
- accepted consensus pseudo labels
- rejected low-agreement / empty / inference-failure rows
- accepted total audio hours

Report teacher revisions, TinyASR pack revision and checksums, Pravega model revision, agreement threshold, resampling policy and seed. Never report the acceptance rate alone as model quality.


## IndicVoices-specific split mapping

The gated `ai4bharat/IndicVoices` dataset exposes `train` and `valid` (not `dev`). The read-speech `google/fleurs` source exposes `train` and `validation`. Preserve these exact names in manifests and reports. Both `valid` and `validation` are development-only and must be rejected by `pseudo_label_tinyasr.py`. Never relabel either split as `train` or use it for pseudo-labelling. Compare HMACed speaker IDs across each source's train/development split before claiming speaker-disjoint evaluation.
