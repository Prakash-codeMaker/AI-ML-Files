# SOVEREIGN Student Experiment 001 — Matched S0/S1/S2 Ablation

**Status:** This document specifies the generic Hugging Face CTC S0/S1/S2 multi-teacher ablation only. It is not the final SOVEREIGN architecture or the main competitive model path. The S0/S1/S2 ablation has not launched because its speaker-disjoint data export and selected, legally usable checkpoint are not available. A separate Whisper-Tiny CPU fine-tuning smoke test has completed; it does not satisfy this ablation's speaker-disjoint manifest or matched multi-teacher design. See the [Whisper-Tiny CPU pilot](SOVEREIGN_WHISPER_TINY_FOUR_LANGUAGE_CPU_PILOT_2026-12-29.md) and the [North Star competitive programme](SOVEREIGN_NORTH_STAR_COMPETITIVE_PROGRAMME_2026-12-29.md).

## Research question

Within a compatible generic CTC baseline, does adding accepted multi-teacher sequence targets improve supervised training, and does confidence weighting improve over treating all accepted targets equally? This result is one ablation input to the broader search, not proof that CTC is the winning architecture.

## Three matched arms

| Arm | Training rows | Example weighting | Purpose |
|---|---|---|---|
| S0 — supervised | Ground-truth TRAIN only | Uniform (all are weight 1) | Matched supervised control |
| S1 — multi-teacher uniform | Ground-truth + accepted teacher-consensus TRAIN rows | Uniform | Isolate the effect of adding teacher targets |
| S2 — multi-teacher confidence | Exactly the same rows as S1 | Ground-truth weight 1; pseudo-label confidence weights | Isolate the value of confidence weighting |

All three arms use the same student model and immutable checkpoint revision, processor/tokenizer revision, audio preprocessing, TRAIN/DEV data, optimizer, batch size, learning rate, weight decay, random seed, number of optimizer updates, and DEV checkpoint-selection rule. Each arm starts from the same pretrained checkpoint for a given seed. S1 and S2 receive the same pseudo-label text; only sample weighting changes between them.

S0 necessarily sees fewer distinct rows because it excludes the pseudo-label rows. The experiment therefore matches optimizer updates, not unique-example exposure. This limitation is stated in every generated report.

## Runner

`experiments/run_student_ablation.py` orchestrates all arms and seeds, calls the existing `train_ctc_student.py`, and writes:

- `experiment_config.json` — pinned revisions, input manifest hashes, trainer hash and fixed settings;
- `comparison.json` — per-run results, paired seed deltas, and per-language summaries;
- `comparison.md` — readable DEV-only comparison;
- `S0_supervised/`, `S1_multiteacher_uniform/`, `S2_multiteacher_confidence/` — checkpoints and raw training summaries;
- `runtime_manifests/` — normalized manifests with validated absolute paths inside the selected audio root.

Before starting any training, the runner verifies:

- TRAIN and DEV are non-empty and correctly labelled;
- every row carries the required dataset, licence and speaker provenance;
- every speaker HMAC appears in exactly one of TRAIN/DEV;
- no audio SHA-256 appears in both splits or more than once within a split;
- each audio file resolves inside `--audio-root`, exists, and hashes to the manifest's exact SHA-256;
- the same dataset ID and immutable dataset revision are used throughout;
- at least one ground-truth and one accepted teacher-consensus row are present;
- model and optional separate processor revisions are immutable 40-character commit SHAs.

The runner never accepts a TEST manifest. It only evaluates DEV and saves the best checkpoint by DEV micro-WER. TEST must remain sealed until the experiment protocol and model selection are frozen.

## First smoke comparison

After the manifest and model gates are satisfied, start with a small run:

```bash
python experiments/run_student_ablation.py \\
  --train-manifest /data/student_train_targets.jsonl \\
  --dev-manifest /data/dev_manifest.jsonl \\
  --audio-root /data/audio \\
  --model-id <compatible-CTC-student-model-id> \\
  --revision <40-character-model-commit-sha> \\
  --output-root /data/runs/sovereign-student-001-smoke \\
  --seeds 29 \\
  --max-steps 20 \\
  --batch-size 2 \\
  --device cpu
```

Then, only after checking that all three arms complete with finite losses and valid DEV metrics, run the small multi-seed comparison:

```bash
python experiments/run_student_ablation.py \\
  --train-manifest /data/student_train_targets.jsonl \\
  --dev-manifest /data/dev_manifest.jsonl \\
  --audio-root /data/audio \\
  --model-id <same-compatible-CTC-student-model-id> \\
  --revision <same-40-character-model-commit-sha> \\
  --output-root /data/runs/sovereign-student-001-three-seed \\
  --seeds 29 47 71 \\
  --max-steps 100 \\
  --batch-size 2 \\
  --device cpu
```

Use the same model ID and model revision for the optional processor unless a separately pinned processor is explicitly supplied using both `--processor-id` and `--processor-revision`. A new empty output directory is required for each experiment run; completed results are not overwritten.

## Analysis and decision criteria

Primary metrics are DEV micro-WER and micro-CER, plus per-language WER/CER. Report per-seed results, mean and standard deviation, and paired same-seed differences. Positive `S0 minus S1/S2` values mean error reduction. Do not claim statistical significance from three seeds alone.

Interpretation:

1. If S1 improves consistently over S0, teacher sequence targets may add useful coverage beyond the labelled subset.
2. If S2 improves over S1, the confidence heuristic may help prioritize stronger pseudo-labels.
3. If S1/S2 regress or gains are inconsistent across seeds/languages, inspect the review queue, calibration coverage, teacher disagreement and target thresholds before scaling.
4. A DEV gain is not deployment evidence. Freeze the protocol before opening a held-out TEST set.

## Current blockers

- The current FLEURS validation sample does not contain speaker IDs and cannot generate the required speaker-disjoint reliability file.
- The lawful canonical TRAIN/DEV manifest with speaker HMACs, exact audio hashes, licence provenance and immutable dataset revision is still required.
- Gated corpus terms must be accepted by the account holder before using any restricted corpus assets.
- The compatible CTC student model and immutable 40-character model revision must be selected and pinned.

No training metrics are claimed by this specification. The new tests validate orchestration, provenance checks, path/hash integrity, matched run arguments and paired metric calculations; they do not establish ASR quality.


## Position in the competitive programme

This experiment must not lock SOVEREIGN into the current generic `AutoModelForCTC` interface. The competitive search also includes multilingual hybrid CTC+RNNT/TDT Conformer systems and FastConformer encoder-decoder systems with language/script control. Select a legally usable backbone only after the same-audio, speaker-disjoint baseline sweep. Reuse this S0/S1/S2 protocol only where the selected model architecture and trainer support a fair matched ablation.
