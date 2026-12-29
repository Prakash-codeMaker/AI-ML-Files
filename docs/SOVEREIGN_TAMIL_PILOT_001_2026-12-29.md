# SOVEREIGN Tamil Pilot 001 — Common Voice 28

**Status:** Controlled Tamil read-speech smoke track only. It is not the main SOVEREIGN data or model strategy; see [SOVEREIGN North Star](SOVEREIGN_NORTH_STAR_COMPETITIVE_PROGRAMME_2026-12-29.md). Intake code and safeguards are implemented and CI-tested. The real corpus has not been downloaded and training has not started. The account holder must review and accept the current dataset terms before downloading.

## Why retain Tamil as a controlled smoke track

Tamil is retained because it gives us a reproducible, well-defined read-speech track to test audio ingestion, transcript validation, teacher inference and CTC training. It is not sufficient as the main foundation for a model intended to lead across Indian languages and spontaneous speech. The main data strategy now prioritizes a licensed, balanced, speaker-disjoint IndicVoices mixture after access and schema review. Mozilla Common Voice Scripted Speech 28.0 Tamil lists 247,748 clips, 425.48 total hours, 233.98 validated hours and 989 contributors. It is useful complementary evidence, not the central training source.

Dataset page: https://mozilladatacollective.com/datasets/cmxnvx9ma00cr06mnmt6qopxz

The release name is `cv-corpus-28.0-2026-12-04`. The preparation script records this dataset snapshot and every clip's SHA-256. Mozilla Common Voice now distributes datasets via Mozilla Data Collective. Its API requires the account holder to create an API key and accept the dataset terms before download. This project must not accept those terms or create credentials on the user's behalf.

## Dataset intake and speaker separation

The new script is `experiments/prepare_common_voice28.py`.

It reads only:
- `train.tsv` — publisher-labelled training rows;
- `dev.tsv` — publisher-labelled rows used to construct a speaker-held-out DEV set;
- `other.tsv` — unlabelled audio candidates for teacher transcription.

It does **not** open `test.tsv`, `validated.tsv`, or `invalidated.tsv`. The `sentence` value from `other.tsv` is never copied, scored or used as a label. Only publisher-labelled rows in `train.tsv` and `dev.tsv` contribute human-reference text.

Speaker handling:
- The existing Common Voice `client_id` value is treated only as an opaque grouping value; the script does not attempt to identify a person.
- It is immediately transformed with HMAC-SHA256 using a private key from an environment variable. Raw `client_id` values and the key are never written to manifests or logs.
- Every publisher DEV speaker remains held out. A deterministic 10% of the remaining publisher TRAIN speakers is additionally held out to strengthen DEV. All labelled rows from held-out speakers form DEV; no publisher DEV row is moved into TRAIN.
- Unlabelled `other.tsv` clips from DEV speakers are excluded. Other unlabelled speakers are assigned to TRAIN.
- Train/dev speaker overlap is checked to be zero.
- Audio paths must remain within the extracted corpus directory, each file must exist, and its exact bytes are hashed.
- The script rejects a pilot if either labelled TRAIN, labelled DEV, or unlabeled TRAIN audio is missing.

This is an internal, speaker-disjoint development partition derived from the publisher's labelled train/dev rows; it is not the official Common Voice test set or an official speaker-disjoint test.

## Account-holder download steps

1. Sign in to Mozilla Data Collective: https://mozilladatacollective.com/
2. Open the Tamil Common Voice 28 dataset page above.
3. Review and accept its current terms in your account, only if you personally agree to them.
4. Create an API key from Profile → API, as described in Mozilla's API documentation: https://mozilladatacollective.com/api-reference
5. Download the Tamil `cv-corpus-28.0-2026-12-04` archive and extract it to a private local or approved compute directory. Do not upload or re-host source audio in this GitHub repository.

## Prepare the canonical manifest

Set a private random HMAC key in the shell. Do not put the key in source code, the command line, GitHub, issue comments or artifacts.

```bash
export SOVEREIGN_SPEAKER_HMAC_KEY="$(python -c 'import secrets; print(secrets.token_hex(32))')"

python experiments/prepare_common_voice28.py \
  --corpus-root /data/cv-corpus-28.0-2026-12-04/ta \
  --out-dir /data/sovereign/cv28-ta \
  --dev-percent 10 \
  --seed 29
```

Use the actual extracted directory name from the archive. The script writes:
- `canonical_manifest.jsonl` — paths, SHA-256 audio hashes, language, split, HMAC speaker keys, licence provenance and human transcripts only where provided by the labelled source buckets;
- `inventory.json` — counts and checks, with no raw speaker IDs or HMAC secret.

The HMAC key must be retained privately so future exports use the same pseudonyms for this dataset. Losing it means speaker pseudonyms cannot be reproduced; do not publish it.

## Teacher transcription and pseudo-label stage

The manifest is not yet a student-training target file. Before S1/S2:
1. Run at least two recognizers (for example, Pravega and SraVaani) on the TRAIN unlabelled clips and on the held-out labelled DEV clips. Keep model versions, inference settings and audio hashes.
2. Use only the held-out DEV references to export per-language teacher WER/CER reliability with `experiments/export_teacher_reliability.py`.
3. Use those DEV-only weights and TRAIN teacher hypotheses with `experiments/distillation_data.py` to build TRAIN targets. Human-labelled TRAIN transcripts take priority. The `other.tsv` rows can receive a teacher consensus only when two calibrated teachers are available and agreement/support thresholds pass; uncertain clips go to review.
4. Verify that no DEV audio or reference enters the TRAIN target set. Do not use FLEURS validation references or any test references to build Tamil pseudo-labels.

### Run the pinned CPU teachers

`experiments/run_teacher_inference_manifest.py` now bridges the manifest to the repository's existing, pinned Pravega and SraVaani CPU backends. It:
- emits separate TRAIN-unlabelled and DEV-labelled prediction JSONL files;
- refuses any TEST split and checks speaker separation;
- recomputes every audio SHA-256 immediately before inference;
- omits references, raw audio paths, speaker HMACs and audio itself from prediction outputs;
- records teacher model revisions, decoder choice and inference latency.

Run a small smoke subset first (the limit is deterministic for a fixed manifest ordering):

```bash
python experiments/run_teacher_inference_manifest.py \
  --manifest /data/sovereign/cv28-ta/canonical_manifest.jsonl \
  --audio-root /data/cv-corpus-28.0-2026-12-04/ta \
  --out-dir /data/sovereign/cv28-ta/teacher-smoke \
  --teachers pravega_beam sravaani_int8 \
  --splits train dev \
  --limit-per-split 20
```

Do not use a capped DEV run for final teacher calibration. For the full run, omit `--limit-per-split` and use a fresh output directory.

Once the full predictions exist, export DEV-only reliability:

```bash
python experiments/export_teacher_reliability.py \
  --manifest /data/sovereign/cv28-ta/canonical_manifest.jsonl \
  --predictions /data/sovereign/cv28-ta/teacher-full/teacher_predictions_dev.jsonl \
  --out /data/sovereign/cv28-ta/dev_teacher_reliability.json \
  --min-dev-clips 20
```

Then build TRAIN targets using only the TRAIN prediction file:

```bash
python experiments/distillation_data.py \
  --manifest /data/sovereign/cv28-ta/canonical_manifest.jsonl \
  --predictions /data/sovereign/cv28-ta/teacher-full/teacher_predictions_train.jsonl \
  --reliability /data/sovereign/cv28-ta/dev_teacher_reliability.json \
  --audio-root /data/cv-corpus-28.0-2026-12-04/ta \
  --out-dir /data/sovereign/cv28-ta/student-targets
```

The TRAIN prediction outputs are only hypotheses; ground-truth TRAIN transcripts still take priority. DEV predictions are used only to calibrate teacher weights and are never passed into target construction.

The existing teacher complementarity run on FLEURS is not a substitute for Common Voice Tamil DEV calibration: it is a different dataset, has no speaker IDs in the collected prediction artifact, and its validation references are not to be repurposed as training labels.

## Student architecture decision

There are two separate engineering paths, and they must not be conflated:

### Compact CTC candidate for the Tamil smoke track only

`0xanto/eg2-tamil` is an Apache-2.0 Tamil CTC model with about 70.6M trainable parameters. It is a Tamil-specialist reference, not the leading candidate for the full multilingual SOVEREIGN programme. Its published model card reports 31.6% WER / 13.8% CER on FLEURS Tamil with its 4-gram language model, and 21.7% WER / 3.8% CER on IISc-MILE with that LM. The author reports 11–16× real-time CPU inference on an 8-core laptop. These are publisher-reported results, not results independently reproduced by SOVEREIGN.

Model: https://huggingface.co/0xanto/eg2-tamil  
Training/inference code: https://github.com/0xAnto/eg2-tamil\n\nThe current model repository revision is pinned to `14c6f023d69ef33134993ff6b5a75b9cfffb6eb0`. The separate `google/embeddinggemma-2` base encoder revision must also be pinned and its compatibility checked before training.

Important compatibility note: this is a custom Gemma-audio-encoder + CTC-reader architecture. It is **not** a Hugging Face `AutoModelForCTC` checkpoint, so the current generic `train_ctc_student.py` / `run_student_ablation.py` cannot train it unchanged. Its upstream recipe uses a custom trainer, an EmbeddingGemma 2 encoder and one NVIDIA L4 with BF16. The sensible route is to benchmark it as a compact candidate and integrate its custom trainer deliberately if selected; do not pass it into the generic trainer and claim it is compatible.

### Generic AutoModelForCTC compatibility checkpoint

`Amrrs/wav2vec2-large-xlsr-53-tamil` exposes `AutoProcessor` and `AutoModelForCTC` and is tagged Apache-2.0, so it matches the existing generic trainer interface. Its model card reports a legacy Common Voice test WER of 82.94%, so it is not selected as the quality-leading SOVEREIGN warm start. It could be used only as a trainer compatibility/sanity checkpoint after its assets and tokenizer are independently verified.

Model: https://huggingface.co/Amrrs/wav2vec2-large-xlsr-53-tamil

A strong additional candidate is AI4Bharat's 120M IndicConformer Tamil hybrid CTC/RNNT. It is MIT-tagged and documents both CTC and RNNT decoding, but its Hugging Face files are gated and it uses the AI4Bharat NeMo codebase, not the current generic HF trainer. It remains an optional later comparison after the account holder reviews and accepts the model gate.

## Execution order

This Tamil-specific sequence is subordinate to the competitive programme. Run it as a narrow data-pipeline smoke when the account holder has accepted the current dataset conditions and downloaded the corpus. The main programme first compares the strongest Indian-language ASR candidates on matched speaker-disjoint audio, then prioritizes IndicVoices for licensed multi-domain training. Do not launch a long Tamil-only run ahead of the broader competitor and data audit.

## CI and current status

GitHub Actions run [52459163143](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52459163143) passed: six teacher-inference tests, four Common Voice intake tests, ten student-ablation tests, three DEV reliability exporter tests, nine distillation/CTC tests and seven teacher-complementarity tests (39 total), plus syntax compilation. A regression test now confirms that the canonical language label (for example, `Tamil`) survives inference and is accepted by the DEV calibration exporter. CI downloads no real corpus audio or model weights.

No Common Voice audio has been downloaded by this work, no terms have been accepted, and no student model has been trained. The next required action is the account-holder download/terms step above.


## Audio decoding note

Common Voice uses MP3 files. `sovereign_fast/transcribe.py` now checks that the active libsndfile version is at least 1.1.0 before decoding MP3 and gives an actionable error if it is older. The repository now requires `soundfile>=0.13.1` in its shared requirements. MP3 support depends on the libsndfile actually loaded by python-soundfile, so verify the installed version on the execution machine before starting a large teacher run. See the official python-soundfile documentation for its bundled-library behaviour and MP3 support.


## Relationship to the SOVEREIGN north star

This document now defines only a controlled Tamil benchmark and pipeline smoke track. The main model-quality objective, competitor list, IndicVoices-first data strategy, multi-domain evaluation and release gates are defined in [SOVEREIGN North Star — Competitive Speech Model Programme](SOVEREIGN_NORTH_STAR_COMPETITIVE_PROGRAMME_2026-12-29.md). The Tamil CTC candidate and existing generic trainer must not constrain the final SOVEREIGN architecture.
