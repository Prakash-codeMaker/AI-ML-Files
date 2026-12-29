# SOVEREIGN Multi-Teacher Distillation v1

**Status:** Implemented training/data pipeline and unit tests; model training is gated on a verified dataset manifest and selected student checkpoint.  
**Branch:** \`sovereign-frontier-research-2026-12-29\`  
**Scope:** Sequence-level pseudo-labeling, confidence-weighted CTC student baseline, and an optional strictly guarded factorized CTC posterior-KD loss.

## What changed

### 1. Leakage-safe target construction

\`experiments/distillation_data.py\` turns teacher hypotheses into training targets.

- Ground-truth transcripts in licensed TRAIN rows always take precedence.
- Teacher reliability is read only from a separate speaker-disjoint DEV partition with a pinned dataset revision.
- Per-language teacher weights are inversely proportional to DEV WER/CER, with a stabilizing floor.
- Weighted word-level ROVER forms a candidate sequence target.
- Low support, low pairwise teacher similarity, missing teacher coverage and empty consensus cause abstention into a human-review queue.
- The training target builder never reads the \`reference\` field from prediction artifacts.
- Dataset ID/revision, exact audio SHA-256, per-row licence provenance and a 64-character HMAC-SHA256 speaker pseudonym are mandatory.
- All speakers must belong to exactly one split across the supplied canonical manifest. Duplicate audio and path traversal are rejected.

Reliability JSON schema:

\`\`\`json
{
  "split": "dev",
  "speaker_disjoint": true,
  "dataset": "publisher/dataset",
  "dataset_revision": "immutable-dataset-commit",
  "test_accessed": false,
  "by_language": {
    "Hindi": {
      "teacher-a": {"wer": 0.12, "cer": 0.05, "n_clips": 500},
      "teacher-b": {"wer": 0.15, "cer": 0.06, "n_clips": 500}
    }
  }
}
\`\`\`

Error values are rates in the same normalization protocol used for all teachers. At least 20 DEV clips per language/model are required by default; raise this minimum for final experiments.

Canonical manifest rows must contain:

- \`audio_sha256\`, \`language\`, \`split\`
- \`speaker_hmac\` (private HMAC-SHA256 pseudonym; do not publish raw IDs or the secret)
- \`license\`, \`license_source\`
- \`dataset_id\`, \`dataset_revision\`
- \`audio_path\` relative to the supplied audio root
- optional \`transcript\` for labelled rows

### 2. Confidence-weighted student training

\`experiments/train_ctc_student.py\` provides an explicit, local Hugging Face \`AutoModelForCTC\` training baseline.

- Ground-truth and accepted teacher-consensus targets use the same tokenizer and CTC objective.
- Per-example loss weights use consensus confidence (ground-truth rows get weight 1).
- A separate DEV manifest is mandatory; speaker-HMAC and audio-SHA overlap between TRAIN and DEV causes failure.
- Checkpoints are selected by DEV micro-WER; per-language WER/CER are recorded.
- Fails on non-finite loss rather than silently accepting invalid examples.
- CPU is the default device. \`--max-steps\` supports quick smoke tests.
- \`--ground-truth-only\` gives the matched supervised-only control.
- \`--uniform-target-weights\` disables confidence weighting for an ablation.
- TEST is neither accepted nor read.

This is a sequence-level distillation/pseudo-label baseline. It does not pretend that different teacher vocabularies can share raw logits.

### 3. Factorized CTC posterior KD primitive

\`experiments/ctc_distillation.py\` provides:

- confidence-weighted per-example CTC loss;
- separate Bernoulli blank/nonblank and conditional nonblank KL terms;
- optional valid-frame masks and temperature scaling;
- a combined supervised/KD objective helper;
- a strict compatibility check requiring identical tokenizer SHA-256 and exact frame count.

The factorized posterior loss is **not yet wired into the generic trainer** because the current teacher checkpoints have different token inventories/temporal strides and no common aligned posterior artifact. It must not be enabled by resampling logits or averaging incompatible vocabularies. This is a generic new experiment primitive, not the missing original PRISM 0.2.6 kernel and not a faithful reproduction of PRISM.

## Commands

### Build targets

\`\`\`bash
python experiments/distillation_data.py \
  --manifest /data/manifest.jsonl \
  --predictions /data/train_teacher_predictions.jsonl \
  --reliability /data/dev_teacher_reliability.json \
  --audio-root /data \
  --out-dir /data/sovereign_student_targets
\`\`\`

Outputs:
- \`student_train_targets.jsonl\`
- \`teacher_disagreement_review.jsonl\`
- \`target_build_stats.json\`

Only TRAIN rows are written to the student target manifest. DEV/TEST rows are used for split integrity checks and never emitted as training targets.

### Train supervised-only baseline

\`\`\`bash
python experiments/train_ctc_student.py \
  --train-manifest /data/sovereign_student_targets/student_train_targets.jsonl \
  --dev-manifest /data/dev_manifest.jsonl \
  --model-id <selected-compatible-ctc-checkpoint> \
  --revision <immutable-model-commit> \
  --output-dir /data/runs/student-supervised \
  --ground-truth-only \
  --device cpu
\`\`\`

### Train confidence-weighted sequence-distilled student

\`\`\`bash
python experiments/train_ctc_student.py \
  --train-manifest /data/sovereign_student_targets/student_train_targets.jsonl \
  --dev-manifest /data/dev_manifest.jsonl \
  --model-id <same-selected-compatible-ctc-checkpoint> \
  --revision <same-immutable-model-commit> \
  --output-dir /data/runs/student-multiteacher \
  --epochs 3 --batch-size 2 --learning-rate 2e-5 \
  --device cpu
\`\`\`

For a valid comparison, keep the student checkpoint/revision, preprocessing, TRAIN/DEV speakers, optimizer, update budget and checkpoint rule fixed. Compare:
1. ground-truth-only;
2. ground-truth plus accepted teacher pseudo-labels with confidence weighting;
3. same pseudo-labels with uniform weights;
4. separate single-teacher pseudo-label controls;
5. ablations of support/similarity thresholds.

Use multiple seeds and report all language slices. Do not tune thresholds on TEST.

## Important constraints

- The current Run 10 FLEURS validation sample has no speaker IDs; it cannot provide the speaker-disjoint reliability file required here.
- The gated IndicVoices account terms have not been accepted and no gated audio was downloaded by this work.
- Training does not start until the canonical dataset export, exact revision, per-row rights, speaker-HMAC keys, and verified speaker-disjoint DEV reliability table are provided.
- Select a student checkpoint only after the expanded teacher benchmark. Model compatibility (CTC head, pad/blank ID and vocabulary size) is checked by the trainer.
- No model training has yet been run by this commit. Unit tests use synthetic metadata/audio placeholders and random logits only; they do not establish ASR quality.
- Never publish private HMAC keys, raw speaker IDs, source audio, or restricted model/dataset assets in CI artifacts.

## Reproducibility

Optional dependencies are in \`experiments/requirements-distillation.txt\`; install CPU/GPU PyTorch separately to match the execution machine.

Run static checks and tests:

\`\`\`bash
python -m py_compile experiments/distillation_data.py experiments/ctc_distillation.py experiments/train_ctc_student.py experiments/test_distillation_v1.py
python -m unittest discover -s experiments -p "test_distillation_v1.py" -v
\`\`\`

The tests cover:
- ground-truth priority and pseudo-label reference isolation;
- disagreement abstention;
- speaker split leakage and path traversal rejection;
- speaker-disjoint DEV reliability requirements;
- weighted CTC backpropagation;
- factorized-KD identity and vocabulary/frame compatibility;
- loss combination behavior.

## Next research gate

Before a first training job:
1. finish the exact teacher benchmark across the chosen natural-speech development corpus;
2. produce a speaker-disjoint DEV reliability JSON with at least 20 (preferably hundreds) of clips per teacher/language;
3. materialize a rights-checked canonical TRAIN manifest with HMAC speaker keys and exact audio paths;
4. select and pin one compatible CTC student checkpoint;
5. run a small CPU smoke training (for example, 20–50 updates) and verify loss/DEV output;
6. compare supervised-only and multi-teacher variants under matched update budgets;
7. only then scale the data or consider GPU training.

The goal is not to start training quickly at any cost. It is to make the first training run scientifically useful and prevent a large run on leaky or unsuitable pseudo-labels.


## DEV reliability export

Use `experiments/export_teacher_reliability.py` to compute the reliability JSON from canonical speaker-disjoint DEV rows and exact matched DEV predictions. The exporter verifies that each HMAC speaker pseudonym appears in only one of train/dev/test, requires one immutable dataset revision, reads transcript references only from DEV rows, and rejects any prediction associated with a TEST audio hash.

```bash
python experiments/export_teacher_reliability.py \
  --manifest /data/canonical_manifest.jsonl \
  --predictions /data/dev_teacher_predictions.jsonl \
  --out /data/dev_teacher_reliability.json \
  --min-dev-clips 20
```

The exporter requires at least two calibrated teacher systems for every emitted language. It writes WER, CER, clip count and unique-speaker count without exporting raw speaker identifiers. Do not set `speaker_disjoint=true` by hand or reuse Run 10's FLEURS clip-level validation results as if they were speaker-disjoint.


## Matched Student Experiment 001

The reproducible three-arm runner is now available at `experiments/run_student_ablation.py`. The full protocol, run commands, controls and decision criteria are documented in [SOVEREIGN Student Experiment 001](SOVEREIGN_STUDENT_EXPERIMENT_001_2026-12-29.md).

It compares:
- **S0:** ground-truth TRAIN rows only;
- **S1:** ground truth plus accepted multi-teacher targets, with uniform example weights;
- **S2:** the exact same rows as S1, with confidence-weighted pseudo-label loss.

The runner uses the same pinned CTC student and processor revision, seed, batch size, optimizer settings and exact update count for all arms. It checks speaker and audio disjointness, dataset revision consistency, audio-root containment and actual audio SHA-256 before training. It writes per-seed and per-language DEV metrics and paired differences. TEST is not accepted or read.

A 20-update, single-seed smoke comparison should precede the 100-update, three-seed comparison. **No model training has been launched:** the speaker-disjoint licensed manifest and pinned compatible student model are still required.
