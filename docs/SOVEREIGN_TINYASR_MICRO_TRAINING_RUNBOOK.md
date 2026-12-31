# SOVEREIGN Micro training runbook

This is a research runbook, not a statement that a student has already been trained.

## 1. CPU-only validation and pseudo-label preparation

Install the CPU requirements from the repository root after installing PyTorch from the official CPU wheel index:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0"
python -m pip install -r experiments/requirements-tinyasr-distill-cpu.txt
```

Run the native TinyASR four-language benchmark first. It validates both TinyASR packs and establishes same-audio baselines before creating new labels.

Then prepare a TRAIN-only manifest in the data contract format and invoke:

```bash
python experiments/pseudo_label_tinyasr.py \
  --manifest /path/to/train_manifest.jsonl \
  --audio-root /path/to/audio \
  --library /path/to/libsovereign_tinyasr.so \
  --models-dir /path/to/uncompressed-tinyasr-models \
  --output /private/work/sovereign-pseudo-train.jsonl \
  --summary /private/work/sovereign-pseudo-summary.json \
  --threads 4 \
  --min-agreement 0.88 \
  --languages assamese,bengali,odia
```

The script stores the TinyASR and Pravega hypotheses, agreement score, source hashes, license metadata, dataset revision and speaker HMAC locally. Do not upload its JSONL output or any transcript file to GitHub Actions artifacts.

The default pseudo-label eligibility is Assamese, Bengali and Odia only. Hindi is excluded from pseudo-labelling and remains gold-only until an independent Hindi natural-speech DEV qualification passes. The CLI makes the selected languages explicit with `--languages`; do not override this to include Hindi for the first IndicVoices run.

## 1B. Primary natural-speech source: IndicVoices

The preferred natural/extempore/conversational corpus candidate is gated `ai4bharat/IndicVoices` (CC BY 4.0). Obtain access through the Hugging Face account, review the dataset terms, and pass an approved token only through the local `HF_TOKEN` environment variable. Never put the token in a command committed to Git, workflow YAML, logs or artifacts.

The dataset card exposes audio, transcript, duration, `speaker_id`, `scenario` and `task_name`. It names its source splits `train` and `valid`. Use `train` only for gold training and TRAIN-only pseudo-labelling. Keep `valid` strictly for development; it must never enter pseudo-labelling or optimization. FLEURS keeps its own `train` / `validation` naming. Use the currently pinned IndicVoices revision `c96f9088f138cf89d419da7e8e643e1f05c00a87` for this experiment. It is the full commit behind the dataset card's current `main` README snapshot on 30 Dec 2026; re-check and update the pin deliberately before future refreshes. Do not use `main` or a short abbreviated UI commit.

The current dataset-card metadata lists these row counts (counts are examples, not hours):

| Language | TRAIN rows | VALID rows |
|---|---:|---:|
| Assamese | 469,187 | 5,062 |
| Bengali | 335,367 | 4,009 |
| Hindi | 445,160 | 5,530 |
| Odia | 394,263 | 5,245 |
| **Total** | **1,643,977** | **19,846** |

Before audio export, use metadata-only preflight to verify revision, schema, language counts, nonempty transcripts, duration distribution, task/scenario distribution, speaker uniqueness and any train/valid speaker overlap. HMAC `speaker_id` with a private key; never upload raw speaker IDs or demographics. Stage a capped, deterministic, speaker-balanced TRAIN sample first, and only then scale up on the GPU training machine. Preserve transcript fields and normalize audio to mono 16 kHz for the upstream pipeline. The dataset card reports 23.7K hours across 22 languages and 11.2K transcribed hours as of 23 December 2025; those overall totals must not be presented as per-language transcribed hours.

**Teacher caution:** the completed IndicContextEval benchmark showed TinyASR INT4 materially weaker than Pravega on Hindi contextual speech. Do not use TinyASR Hindi pseudo-labels for natural/conversational IndicVoices data until a separate Hindi DEV qualification passes. Use human gold for Hindi in the first corpus build. For Assamese, Bengali and Odia, keep pseudo-labelling opt-in and require language/domain-specific audits; teacher agreement alone is not correctness.

## 1C. IndicVoices metadata-only preflight (local, gated)

Install the optional local metadata-audit dependencies:

```bash
python -m pip install -r experiments/requirements-indicvoices-preflight.txt
```

Set the account-approved Hugging Face token and a private speaker-HMAC key in the current shell. The key must contain at least 32 UTF-8 bytes and must never be committed:

```bash
export HF_TOKEN="..."
export SOVEREIGN_SPEAKER_HMAC_KEY="..."
python experiments/audit_indicvoices_metadata.py \
  --revision c96f9088f138cf89d419da7e8e643e1f05c00a87 \
  --output /private/work/indicvoices-metadata-audit.json
```

This command streams only `text`, `duration`, `speaker_id`, `scenario` and `task_name` columns. It does not select or decode the audio column and writes neither transcript values nor raw speaker IDs. It reports per-language row counts, transcript non-emptiness, duration buckets, task/scenario counts and HMACed speaker overlap between IndicVoices `train` and `valid`. The full scan may take time; a bounded smoke scan can be run first with `--max-rows-per-language-split 5000`, but sampled counts/overlap are not complete and must not support a speaker-disjoint claim.

The tool refuses moving revisions such as `main`, requires a gated HF token and local HMAC secret, and refuses to overwrite an existing output. Keep the resulting JSON local; do not upload it to CI artifacts or the public repository.

### Deterministic, speaker-balanced TRAIN sample plan

Before downloading any recordings, build a small metadata-only sample plan:

```bash
python experiments/plan_indicvoices_train_sample.py \
  --revision c96f9088f138cf89d419da7e8e643e1f05c00a87 \
  --speakers-per-language 64 \
  --clips-per-speaker 8 \
  --min-duration 1.0 \
  --max-duration 30.5 \
  --output /private/work/indicvoices-train-sample-plan.json
```

This performs a full streaming pass over `train` for the four language configs, selecting only `text`, `duration`, `speaker_id`, `scenario` and `task_name`. It checks transcript non-emptiness but never writes transcript values. It does not select, decode, or download audio, and it never opens `valid` or publisher `test`. The default cap is at most 64 speakers × 8 clips per language (2,048 selected rows total); actual totals can be lower when rows fail the transcript, speaker or duration filters.

The output contains only language/config, row indexes, durations, scenario/task labels and keyed speaker HMACs—no transcript text or raw speaker IDs. Row indexes are tied to the exact immutable dataset revision, the unshuffled streaming order, and the `datasets` library version recorded in the plan. A later audio-materialization step must verify all three before using those indexes. This file is a **selection plan only**: it is not an audio manifest, does not create 16 kHz files or Lhotse cuts, and is not ready for training. Keep it private and do not upload it as a CI artifact.

## 1A. Use TinyASR directly through SOVEREIGN's CLI

The integration adds an explicit optional mode for the four target languages. It does not change the default backend or automatically route traffic to TinyASR.

```bash
python -m sovereign_fast.transcribe ./recording.wav \
  --language hindi \
  --mode tinyasr-int4 \
  --tinyasr-library /path/to/libsovereign_tinyasr.so \
  --tinyasr-models-dir /path/to/uncompressed-tinyasr-models \
  --threads 4 \
  --json
```

Use `assamese`, `bengali`, `hindi` or `odia` as the language. The models directory must contain both upstream pack files and `silero_vad.onnx`; the route selects the correct pack for the requested language. Model load and inference latency are reported separately.


## 1D. Full-length archive → mono 16 kHz WAV → TinyASR JSONL → Lhotse cuts

**Use this route for actual audio preparation.** The HF metadata-only row-index planner above is a separate diagnostic; its row indexes are not a mapping to the full-length archive filenames. The archive route below samples directly from the publisher's paired audio/JSON sidecars.

The publisher's dataset card says the full-length audio is distributed as incremental, non-overlapping `v1`–`v5` archives. Each extracted recording has a matching `.json` sidecar. AI4Bharat's own data-preparation source shows that each sidecar contains recording-level `speaker_id`, `scenario`, `task_name`, and paired `verbatim`/`normalized` segment arrays; the paired items carry start/end timestamps and transcript text. The official preparation code pairs each JSON sidecar with a same-basename `.wav` or `.flac` file. This project preserves the publisher's normalized segment string in `source_text`; the model target separately collapses CR/LF and repeated whitespace, then appends TinyASR v5's terminal double-quote EOU marker exactly once when absent.

Download and extract the language archives locally into a root whose layout is:

```text
INDICVOICES_ROOT/
  Assamese/v1/train/<recording>.wav
  Assamese/v1/train/<recording>.json
  Assamese/v2/train/...
  Bengali/v1/train/...
  Hindi/v1/train/...
  Odia/v1/train/...
```

Keep `valid` and `test` directories outside the intended source scan if convenient. The preparation program enumerates only `<Language>/v1..v5/train/`; it does not list or open publisher `valid`/`test` folders. For full source coverage use all five archive versions for each of the four target languages. A partial version set is acceptable only for an explicitly limited smoke sample; the program reports exactly which archive versions were present.

Set the same private HMAC key used for the metadata audit. No Hugging Face token is needed for this local archive-sidecar stage:

```bash
export SOVEREIGN_SPEAKER_HMAC_KEY='[private key of at least 32 UTF-8 bytes]'
python experiments/prepare_indicvoices_archive_sample.py \
  --archive-root /data/INDICVOICES_ROOT \
  --output-dir /private/work/sovereign-indicvoices-sample \
  --languages assamese,bengali,hindi,odia \
  --speakers-per-language 64 \
  --clips-per-speaker 8 \
  --min-duration 1.0 \
  --max-duration 30.0 \
  --require-all-archive-versions
```

Keep `--require-all-archive-versions` for the full four-language corpus sample after all five archive versions are present for each language. Omit it only for an explicitly partial smoke sample; `summary.json` records the versions actually scanned per language.

The script scans only TRAIN sidecars, filters invalid/empty segments and publisher-marked speaker segments, deterministically caps speakers/clips with keyed HMAC rankings, and transcodes only selected segments with FFmpeg. It verifies every output is mono 16 kHz, PCM16 WAV and within 150 ms of the source segment duration; it records output audio SHA-256 values in the local `summary.json`.

It emits two paired private manifests:

- `train_<language>.jsonl`: the exact pinned TinyASR `prepare_cuts.py` JSONL shape (`audio`, `text`, optional `id`/`duration`) plus `lang`, `samples`, pseudonymous `speaker_id`, `scenario` and `task_name`. Its `audio` path is relative to the manifest's own directory, exactly as the pinned converter resolves it. `speaker_id` contains only the HMAC, never the source ID.
- `gold_train_<language>.jsonl`: the SOVEREIGN gold-data contract (`audio_path`, `audio_sha256`, `language`, `speaker_hmac`, `split=train`, `dataset_id`, `dataset_revision=archive-vN`, license/provenance, duration, task/scenario, training `text`, original `source_text`, `eou_marker_added` and `cut_id`). The training `text` ends with the upstream v5 EOU quote token; `source_text` preserves the original normalized sidecar string exactly. This is the gold transcript source for independent training and future speaker-aware audits.

Validate both paired manifests and all selected audio before conversion:

```bash
python experiments/validate_indicvoices_archive_sample.py \
  --sample-dir /private/work/sovereign-indicvoices-sample \
  --require-all-archive-versions
```

The validator confirms row-for-row transcript/audio identity, split=TRAIN, archive release version, source license, SHA-256, speaker HMAC, exact-once EOU formatting, path containment, mono 16 kHz PCM16 format and sample/duration consistency. It prints aggregate counts only; it never prints transcript text, audio paths or speaker HMACs. The output is refused inside the Git repository, inside the source archive tree, or over an existing directory. No raw speaker IDs, demographics, or source archive paths are written.
Install the exact pinned TinyASR training-source snapshot and its data-prep requirements locally (do not use `main`):

```bash
hf download TelegramMessenger/TinyASR \
  --revision 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239 \
  --include 'train/*' \
  --local-dir /private/work/TinyASR
```

Then create per-language Lhotse cuts using the pinned upstream `train/prepare_cuts.py`. The source documents `{audio, text, optional id/start/duration}` rows, writes a `CutSet`, and can emit the exact one-language mix JSON via `--out-mix`:

```bash
DATA=/private/work/sovereign-indicvoices-sample
TINYASR=/private/work/TinyASR
mkdir -p "$DATA/cuts"
python "$TINYASR/train/prepare_cuts.py" --input "$DATA/train_assamese.jsonl" --lang as --min-duration 1.0 --max-duration 30.0 --out-cuts "$DATA/cuts/train_assamese.jsonl.gz" --out-mix "$DATA/cuts/mix_assamese.json"
python "$TINYASR/train/prepare_cuts.py" --input "$DATA/train_bengali.jsonl"  --lang bn --min-duration 1.0 --max-duration 30.0 --out-cuts "$DATA/cuts/train_bengali.jsonl.gz"  --out-mix "$DATA/cuts/mix_bengali.json"
python "$TINYASR/train/prepare_cuts.py" --input "$DATA/train_hindi.jsonl"    --lang hi --min-duration 1.0 --max-duration 30.0 --out-cuts "$DATA/cuts/train_hindi.jsonl.gz"    --out-mix "$DATA/cuts/mix_hindi.json"
python "$TINYASR/train/prepare_cuts.py" --input "$DATA/train_odia.jsonl"     --lang or --min-duration 1.0 --max-duration 30.0 --out-cuts "$DATA/cuts/train_odia.jsonl.gz"     --out-mix "$DATA/cuts/mix_odia.json"
python - "$DATA" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
mix = {}
for language in ('assamese', 'bengali', 'hindi', 'odia'):
    mix.update(json.loads((root / 'cuts' / f'mix_{language}.json').read_text()))
(root / 'cuts' / 'mix.json').write_text(json.dumps(mix, indent=2) + '\n')
PY
```

### Build the four gold TRAIN SentencePiece inputs

The pinned upstream `train/train_tokenizer.py` expects a UTF-8 text file with one TRAIN transcript per line. It trains SentencePiece BPE at `--size 1024`, writes `tokenizer.model` under `--output-dir`, uses identity normalization, no byte fallback, and split digits. The terminal `"` EOU marker is a user-defined symbol; keep it in the tokenizer text. The terminal `"` EOU marker is one of its user-defined symbols; keep it in the tokenizer text. Build the private per-language text files and train each tokenizer into its language subdirectory:

```bash
DATA=/private/work/sovereign-indicvoices-sample
TINYASR=/private/work/TinyASR
TEXT=/private/work/sovereign-indicvoices-tokenizer-text
TOK_DIR=/private/work/sovereign-indicvoices-tokenizers
python experiments/build_indicvoices_tokenizer_text.py --sample-dir "$DATA" --output-dir "$TEXT"
python "$TINYASR/train/train_tokenizer.py" --text "$TEXT/assamese.txt" --output-dir "$TOK_DIR/as" --size 1024
python "$TINYASR/train/train_tokenizer.py" --text "$TEXT/bengali.txt"  --output-dir "$TOK_DIR/bn" --size 1024
python "$TINYASR/train/train_tokenizer.py" --text "$TEXT/hindi.txt"    --output-dir "$TOK_DIR/hi" --size 1024
python "$TINYASR/train/train_tokenizer.py" --text "$TEXT/odia.txt"     --output-dir "$TOK_DIR/or" --size 1024
```

The tokenizer helper validates the private paired sample first and writes only `gold_train` transcript lines; it never includes pseudo labels or development/test text. Keep both the text files and tokenizer model files private. The exact tokenizer output layout is `TOK_DIR/LANGUAGE`, as described in the pinned upstream script.

### Validate the complete local training bundle

After the four language cutsets and four tokenizer models have been created, run the final artifact gate:

```bash
python experiments/validate_indicvoices_training_bundle.py \
  --sample-dir "$DATA" \
  --cuts-dir "$DATA/cuts" \
  --tokenizer-text-dir "$TEXT" \
  --tokenizer-dir "$TOK_DIR" \
  --output-manifest /private/work/indicvoices-training-bundle.json
```

The validator compares every Lhotse cut ID, supervision transcript, language and duration against the matching TinyASR gold TRAIN manifest. It verifies each per-language mix file points only to its intended cutset, then creates `cuts/mix.json` containing exactly the four verified cut manifests. It loads each tokenizer model with SentencePiece, checks the exact 1,024-piece size and defined EOU quote symbol, verifies the fixed `as,bn,hi,or` order, and records each tokenizer's SHA-256 hash in the private training-bundle manifest. The bundle summary contains no transcript values, speaker identifiers or audio paths. It does not launch training.

### Run the real-path upstream scratch dry-run

Choose a development cutset made only from IndicVoices `valid` or FLEURS `validation`. Do not use publisher `test`. The training-bundle check above covers TRAIN artifacts; the development cutset remains a separately prepared DEV-only input.

```bash
SOVEREIGN_ROOT=$(pwd)
TRAINING_ROOT="$TINYASR/train/support"
EXP_DIR=/private/work/sovereign-micro-dryrun
DEV_CUTS=/private/work/approved-dev-cuts.jsonl.gz
python "$TINYASR/train/run.py" \
  --training-root "$TRAINING_ROOT" \
  --config "$SOVEREIGN_ROOT/experiments/configs/sovereign_tinyasr_micro_v0_recipe.json" \
  --exp-dir "$EXP_DIR" \
  --tok-dir "$TOK_DIR" \
  --mix "$DATA/cuts/mix.json" \
  --dev "$DEV_CUTS" \
  --langs as,bn,hi,or \
  --gpus 0 \
  --start-step 0 \
  --end-step 8 \
  --cooldown 2 \
  --max-duration 600 \
  --dry-run
```

This invokes the pinned upstream launcher with the real local tokenizer, mixture and DEV paths, but `--dry-run` exits before dependency/file checks and before training. Therefore the output verifies exact command construction only; it does not establish that CUDA, k2, Lhotse or the actual cut data are usable. Do not remove `--dry-run` until the real DEV path, CUDA environment and compute authorization are independently ready.

### Multilingual v5 token-ID contract

The pinned `train/run.py` sets `V5_LANGS` directly from `--langs`, `V5_TOK_SIZE` from `tokenizer_size`, and `V5_TOK_DIR` from `--tok-dir`. The v5 tokenizer wrapper then loads `TOK_DIR/LANGUAGE/tokenizer.model` for each language and maps each language's 1,024 local SentencePiece IDs into a disjoint global ID block after the shared special-token block. **The language order is part of the checkpoint contract.** Keep `as,bn,hi,or` identical in the config, tokenizer creation, Lhotse `--lang` values and trainer `--langs`; never reorder a trained tokenizer set.

The upstream v5 tokenizer reserves shared token ID 12 for end-of-utterance. It recognizes a trailing double quote as that marker. The archive and pseudo-label builders append this marker exactly once; teacher agreement is measured before adding it. The gold manifest retains `source_text` and records `eou_marker_added` so the transformation is auditable.

### Optional Assamese/Bengali/Odia pseudo-label pass

Combine the four gold manifests into one TRAIN-only data-contract manifest, then pseudo-label only the three languages approved by the contextual evaluation. Hindi remains gold-only by default:

```bash
DATA=/private/work/sovereign-indicvoices-sample
python - "$DATA" <<'PY'
import pathlib, sys
root = pathlib.Path(sys.argv[1])
target = root / 'gold_train_all.jsonl'
if target.exists():
    raise SystemExit(f'Refusing to overwrite {target}')
with target.open('x', encoding='utf-8') as out:
    for language in ('assamese', 'bengali', 'hindi', 'odia'):
        out.write((root / f'gold_train_{language}.jsonl').read_text(encoding='utf-8'))
PY
python experiments/pseudo_label_tinyasr.py \
  --manifest "$DATA/gold_train_all.jsonl" \
  --audio-root "$DATA" \
  --library /path/to/libsovereign_tinyasr.so \
  --models-dir /path/to/uncompressed-tinyasr-models \
  --output /private/work/sovereign-pseudo-train.jsonl \
  --summary /private/work/sovereign-pseudo-summary.json \
  --threads 4 \
  --min-agreement 0.88 \
  --languages assamese,bengali,odia
```

The script's default is already `assamese,bengali,odia`; it will not load the Hindi TinyASR pack unless Hindi is explicitly added. Do not add Hindi before a separate Hindi natural-speech DEV qualification. Agreement filters noise but does not establish transcript correctness; use human gold as the reference target and retain per-language rejection counts.
Before training, inspect every cut manifest count, total hours, duration extrema, language label, audio existence and the four-path mixture. The per-language sample caps are for a small pipeline smoke test, not a final training corpus. The first real trainer check remains `train/run.py --dry-run` with the Micro-v0 overlay; actual training still requires the upstream CUDA/k2/icefall environment and explicit compute authorization.

## 2. Gold plus pseudo-label mixture

Keep human-transcribed gold data as a separate source of truth. For controlled runs, compare sampling weights:

- 90% gold / 10% accepted pseudo labels
- 70% gold / 30% accepted pseudo labels
- 50% gold / 50% accepted pseudo labels

Do not replace a gold transcript with a teacher transcript. Record the source of every target at cut level. Use broad-domain gold replay to reduce forgetting.

## 3. Model training

The official TinyASR training guide requires Linux with NVIDIA CUDA, matching PyTorch/torchaudio/k2, and stock upstream icefall. Reuse the TinyASR-specific Zapformer v10 trainer and TDT components at the pinned upstream revision; do not invent a generic CTC/Transformers trainer and claim it is equivalent. Convert mono 16 kHz JSONL audio/text into Lhotse cuts with upstream `train/prepare_cuts.py`; run `train/run.py --dry-run` first. Its guide recommends beginning with `--max-duration 600` and increasing only after a successful step.

- Train a full Zapformer C6-derived four-language control.
- Train the smaller Micro-v0 configuration in `experiments/configs/sovereign_tinyasr_zapformer_micro_v0.json`.
- Use sequence-level transducer/TDT supervision for the first distillation phase.
- Only add teacher-forced joiner KL after both FP32 teacher and student expose logits on matching token prefixes and pruned positions.
- Average 3–5 cooldown-tail checkpoints.
- Run INT4 group-64 QAT only after the float32 student passes quality checks.
- Use the upstream Zapformer exporter and validate that the resulting TZF pack loads with the exact pinned C API/runtime.

Hindi's published upstream checkpoint is a dequantized Zipformer, while the other Indian group checkpoint is a Zapformer. Never load the Hindi Zipformer state dict into the Zapformer student. Use its transcript outputs as the Hindi sequence teacher, or run a separate Zipformer control.

## 4. Acceptance gates

Use IndicVoices `valid` as development-only and FLEURS `validation` as read-speech development. Audit HMACed `speaker_id` overlap before claiming speaker-disjointness. Publisher TEST remains closed. Compare every language separately and do not use an aggregate score to conceal regressions.

Required measurements:
- Per-language WER and CER with paired speaker-cluster confidence intervals.
- Read-speech FLEURS validation and natural conversational/extempore speech.
- Actual INT4 TZF bytes, load-time peak RSS, steady-state RSS and CPU real-time factor.
- Full-context and streaming latency; chunk/partial behavior; no-speech false triggers.
- Language-ID confusion and code-switch robustness as separate tests.

The first target of 20 MiB is an engineering hypothesis, not a pass criterion that overrides accuracy. If the smallest model cannot stay within the predeclared accuracy margin, choose a larger Pareto point.

## 5. Compute and status

Free GitHub CPU runners can validate configs, data contracts, pseudo-label logic, native inference and small test suites. They cannot replace the upstream CUDA/TDT training environment. This repository does not authorize paid GPU jobs or any automatic training spend. No checkpoint promotion or protected-main mutation is part of this branch.

A trained model must only be claimed after a real training run, exported checkpoint, measured WER/CER and measured pack size are attached to the experiment record.


### Verified upstream snapshot — 30 December 2026

CPU preflight [#52752668287](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52752668287) passed against the exact pinned TinyASR model revision `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. It verified the C6 recipe `train/recipes/zapformer_c6.json`, run/prepare/tokenizer/export/training-requirement files, 22 Zapformer Python source files and 15 TDT-related source files. It downloaded no model weights, speech audio or transcripts. This is source availability/contract verification, not a training run.


## 3A. Micro-v0 upstream recipe overlay and scratch-run invocation

The verified Micro-v0 upstream recipe overlay is:

`experiments/configs/sovereign_tinyasr_micro_v0_recipe.json`

It uses the exact pinned C6 `zapformer_v10` recipe entrypoint and preserves tokenizer size (1024), the TDT durations `0,1,2,3,4`, chunk sizes `16,32,64,-1`, left contexts `64,128,256,-1`, C6 environment (`V5_MAX_CUTS=320`, `V5_MIXED_SPLIT=1`) and all other C6 arguments except five intended encoder fields:
- `num-encoder-layers=2,3,8,3`
- `encoder-dim=192,256,384,256`
- `encoder-unmasked-dim=192,256,384,256`
- `feedforward-dim=768,1024,1536,1024`
- `zap-feedforward-multiple=4,4,4,4`

**Encoder/head width invariant:** the pinned Zapformer-v10 implementation applies a final output downsampling factor of 2; this groups pairs of feature frames, making the output feature width (2 \times) the first-stage width. With first-stage width 192, the model emits 384 features. The CTC projection and TDT joiner are both built with `max(encoder-dim)`, so Micro-v0 must include a stage of width 384. The previous 320 maximum was incompatible and has been corrected to `192,256,384,256`; the third-stage feed-forward width is correspondingly 1536. The config validator now rejects a mismatch before training.

The CPU preflight [#52756111679](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52756111679) validated the Micro overlay against the pinned C6 template: exactly those five args changed; 42 other arguments, TDT settings, tokenizer size and C6 environment were preserved.

**Scratch-training path:** the pinned upstream `train/run.py` supports starting from scratch by omitting `--init` and setting `--start-step 0`. This is different from `train/finetune.sh`, which makes `INIT_CKPT` mandatory and defaults to a positive start step; do not use that wrapper for the scratch Micro student.

Example *dry-run only* (after checking out the exact pinned TinyASR revision and preparing the four-language tokenizer, Lhotse mix and development cuts locally):

```bash
python train/run.py \
  --training-root "$TRAINING_ROOT" \
  --icefall-root "$ICEFALL_ROOT" \
  --config "$SOVEREIGN_ROOT/experiments/configs/sovereign_tinyasr_micro_v0_recipe.json" \
  --exp-dir "$EXP_DIR" \
  --tok-dir "$TOK_DIR" \
  --mix "$MIX_JSON" \
  --dev "$DEV_CUTS" \
  --langs as,bn,hi,or \
  --gpus "$GPUS" \
  --start-step 0 \
  --end-step 6000 \
  --cooldown 1500 \
  --max-duration 600 \
  --dry-run
```

Do not set `--init`, `--partial-init` or `--qat` for the scratch float32 run. The first real run, once a CUDA/k2/icefall environment and authorized GPU budget are available, should begin with a one-GPU small-data smoke test and the upstream guide's conservative `--max-duration 600`; only then scale. The actual pinned `train/run.py --dry-run` command-construction path was exercised successfully in CPU preflight [#52757237178](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52757237178). It used an 8-step placeholder launch (`--start-step 0`, `--end-step 8`, `--cooldown 2`), confirmed `--start-batch 0`, emitted the four-language mix/dev wiring and did not include `--init` or `--v5-init`. The placeholder paths were not opened or consumed. This proves the upstream launcher accepts scratch-mode arguments; it is not a full dry-run against real manifests, a CUDA test, or training. The 6000-step command above is the documented future run shape, with the guide's conservative `--max-duration 600`; that longer command has not been executed.

## 1E. No-gate bootstrap route — public FLEURS four-language read-speech bundle

IndicVoices remains the preferred natural/extempore/conversational source, but its access gate must not block all independent student development. A separate FLEURS-only bootstrap route is now implemented:

- Source: pinned `google/fleurs` revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, declared CC BY 4.0.
- Targets: Assamese, Bengali, Hindi and Odia only.
- Default bounded starter: 512 publisher-TRAIN clips and 128 publisher-VALIDATION clips per language.
- Reuses `experiments/prepare_fleurs14_manifest.py` and the existing historical exposure ledger. Previously exposed validation and publisher-TEST audio hashes are excluded. Only publisher `train` and `validation` are opened; publisher `test` remains forbidden.
- Creates upstream TinyASR JSONL manifests with relative audio paths and the v5 EOU symbol, plus per-language 1,024-piece SentencePiece input text made from gold TRAIN transcripts only.
- Uses the pinned TinyASR source snapshot `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239` to prepare Lhotse cuts, train tokenizers and validate the four-language scratch-mode launch command. Model weights are not needed for this data-preparation stage.
- The preflight workflow uploads aggregate counts and tokenizer hashes only. It does not upload audio, transcripts, manifests, cutsets or tokenizer files and does not start model training.

Implementation:
- `experiments/prepare_fleurs_tinyasr_bundle.py`
- `experiments/test_prepare_fleurs_tinyasr_bundle.py`
- `.github/workflows/sovereign-fleurs-tinyasr-data-prep.yml`

The first CI attempts caught and corrected three integration issues before the successful run: PyArrow/NumPy compatibility, the newer Hugging Face audio decoder's TorchCodec dependency, and non-unique publisher row IDs in the TinyASR/Lhotse cut contract. The workflow now pins NumPy 1.26.4 + PyArrow 15.0.2 + datasets 3.3.2 + fsspec 2024.3.1 + librosa 0.10.2.post1, and creates deterministic cut IDs from staged audio SHA-256 instead of forwarding FLEURS row IDs. TRAIN/DEV separation is checked with exact source-file, waveform and staged-audio hashes.

**First completed real-data bundle:** [GitHub Actions run 52813764808](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52813764808) passed every stage on 30 December 2026. It materialized 512 TRAIN and 128 VALIDATION examples per language (2,048 TRAIN and 512 DEV total), prepared all four Lhotse TRAIN/DEV cutsets, trained four 1,024-piece SentencePiece tokenizers using TRAIN text only, and validated the upstream four-language scratch-mode command. Its logs confirm `training_performed=false` and `publisher_test_split_accessed=false`. The final upload step initially pointed at the wrong temporary directory, so GitHub did not retain its aggregate artifact even though validation passed. The corrected artifact-upload rerun [#52814524430](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52814524430) completed successfully and retained aggregate artifact [18266487956](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52814524430/artifacts/18266487956). Verified bundle counts: Assamese 1.926933 TRAIN h / 0.421383 DEV h; Bengali 1.834433 / 0.452350 h; Hindi 1.604467 / 0.391117 h; Odia 1.601989 / 0.419600 h. Totals: 6.967822 TRAIN hours and 1.684450 DEV hours, 2,048 TRAIN clips and 512 DEV clips. The artifact confirms four tokenizer models at 1,024 pieces, 512 development Lhotse cuts, four training-mix entries, `upstream_scratch_command=validated`, `training_performed=false`, and `publisher_test_split_accessed=false`. Only aggregate counts, source revisions and tokenizer SHA-256 hashes were uploaded; audio and transcripts were not uploaded.

The bundle is a read-speech starter only. It does not prove conversational robustness, SOVEREIGN model training, or ASR quality improvement. The upstream scratch-command check uses the real prepared manifest/tokenizer paths but still passes `--dry-run`, so no CUDA/k2 optimizer update occurs in this workflow.

**Scientific boundary:** FLEURS is read speech. Its card says publisher TRAIN speakers differ from DEV/TEST speakers, but this converted schema does not expose usable row-level speaker IDs, so no speaker-HMAC audit or conversational-robustness claim is possible from this route. This is a bootstrap path for the first four-language TDT student and must be followed by natural-speech training/evaluation once a rights-cleared corpus becomes available.

**Training boundary:** the bundle workflow only stages data, builds cuts/tokenizers and performs an upstream scratch-mode dry-run. It does not run a CUDA optimizer step. The real Micro-v0 Zapformer/TDT training still requires the pinned upstream CUDA/k2/icefall environment and an actually available no-charge GPU session. Do not start a metered Hugging Face Job or paid GPU as a fallback.

### Pinned upstream license check

The exact `TelegramMessenger/TinyASR` source revision used by this runbook is `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. Its `LICENSE` file was fetched directly at that immutable revision and contains the Apache License 2.0 text; the current Hugging Face repo metadata also declares `apache-2.0`. Preserve the upstream license and copyright/NOTICE material if any upstream source files are redistributed. The student and export still require their own dataset/model provenance record; do not infer that every upstream checkpoint or third-party corpus has the same license solely from this source-repository file.

## 1F. Free Kaggle T4 Micro-v0 scratch-training smoke (prepared, not yet executed)

A T4-specific notebook is now committed at:

`experiments/kaggle_free_gpu_tinyasr_micro_v0_t4_smoke.ipynb`

Direct GitHub link:
https://github.com/Prakash-codeMaker/AI-ML-Files/blob/sovereign-tinyasr-student-distill-2026-12-30/experiments/kaggle_free_gpu_tinyasr_micro_v0_t4_smoke.ipynb

It has a separate precision overlay:
`experiments/configs/sovereign_tinyasr_micro_v0_kaggle_t4_recipe.json`

The overlay preserves the exact Micro-v0 Zapformer/TDT architecture and C6 recipe settings but switches from BF16 to FP16 for a T4. Its initial experiment is bounded to 100 optimizer updates, one GPU (device 0 only), max-duration 120 seconds, and 512 TRAIN / 128 DEV examples per language. The notebook checks Python 3.11/3.12, GPU name, at least 14 GiB VRAM, CUDA, k2, Numba CUDA, and the **actual pruned-TDT CUDA module import** before training. If the T4 or custom kernel is unavailable, it stops rather than silently changing the objective or falling back to CPU.

The notebook re-materializes the pinned FLEURS sample from publisher TRAIN/VALIDATION using the committed exposure ledger; downloads only the pinned TinyASR source code (not teacher/model weights); builds the four Lhotse cutsets and 1,024-piece TRAIN-only tokenizers; performs a real-path scratch-mode dry-run; and then requests 100 scratch TDT optimizer updates. The output is restricted to the trained checkpoint, tokenizer files, source license files, and aggregate summary. Audio, transcript manifests, development references and hypotheses are excluded.

**Validation:** CPU-only notebook/recipe contract workflow [#52819547366](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52819547366) completed successfully. It compiled every notebook code cell and passed both the notebook contract suite and T4 recipe suite. This workflow accessed no Kaggle session, GPU quota, real model weights, audio or transcripts.

**Execution state:** the Kaggle notebook itself has **not been run**. The available connected Kaggle browser profile is not signed in and no free T4 session is attached. The user/account holder must be signed into Kaggle and select the free T4x2 accelerator to execute it. No paid job is an acceptable fallback. A successful 100-step run would be a training-engineering smoke only; a separate native TDT WER/CER evaluator and a stronger untouched DEV/final test are required before any quality statement.

**Final code pin:** the notebook clones `AI-ML-Files` then checks out the immutable source revision `74750fb37b21d0964e37248f90943c7f24c7e73c` before using the FLEURS bundle preparation script and exclusion ledger. This avoids training against a moving branch head. The T4 notebook and its recipe/tests are separately committed to this Micro research branch.

**Final contract validation:** workflow [#52819861096](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52819861096) passed all 7 notebook contract tests and all 3 FP16/TDT recipe tests. It compiled every notebook code cell and checked T4 fail-closed guards, pinned FLEURS/TinyASR/icefall revisions, scratch initialization, FP16 precision, actual pruned-TDT import, and the no-audio/no-transcript package boundary. This is synthetic CPU-only validation; it did not start Kaggle, access any GPU, or materialize audio.

## 1G. Official IndicVoices v1 TRAIN archives — public natural-speech route and current sample limits

The current IndicVoices Hugging Face table/Parquet endpoint is gated; this project has not used that endpoint in the bounded archive experiment. Separately, the official AI4Bharat IndicVoices README explicitly publishes direct full-length audio archive links in the E2E Networks object store and states that these full-length recordings are separately available for users who require original audio. It lists incremental, non-overlapping v1–v5 TRAIN archives. This is the source route used by the private prefix sampler below, not a mirror or third-party rehosting route. The dataset card declares CC BY 4.0; cite AI4Bharat and preserve the license terms. See the official README: https://huggingface.co/datasets/ai4bharat/IndicVoices

Completed aggregate-only sample runs:
- First bounded sample / whole-speaker internal split / audit: [run #52819705316](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52819705316), DEV readiness `blocked`.
- Odia-weighted sample: [run #52820024797](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52820024797), DEV readiness `pilot_ready`, but not promotion-ready.
- Follow-up split/readiness checks: [run #52820324406](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52820324406) and [run #52820582951](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52820582951); all integrity audits passed, but promotion remains blocked.

The Odia-weighted v1 sample included 2,575 source segments, 1,994 TRAIN clips and 581 internal DEV clips, with 126 selected speakers. Approximate TRAIN hours: Assamese 0.6756, Bengali 0.7101, Hindi 0.6344 and Odia 0.1872. Internal DEV speakers were Assamese 9, Bengali 7, Hindi 6 and Odia 4; each language remains below the 10-speaker promotion threshold, and the 100-clip / 0.5-hour per-language DEV thresholds are also not met. It is only a **pilot-ready** sample (minimums: 3 speakers / 25 clips / 0.05 h per language), not a final model-selection set. TRAIN/DEV speaker, recording and source-audio path overlap were all zero.

The workflow generated private audio clips and transcript manifests only in the ephemeral GitHub runner directory, applied a randomly generated HMAC key, and deleted the private directory on job exit. GitHub retained only aggregate reports without row-level identifiers, paths, audio or transcript text. No publisher VALID/TEST archive was requested. No ASR training was started.

This source route is useful for a next natural-speech TRAIN pilot, but v1 prefixes alone are too small and too uneven—especially Odia—for a promotion decision. Expand the bounded sample across additional officially documented v2–v5 archive versions and improve Odia speaker coverage before relying on IndicVoices as the main four-language training/evaluation corpus.


## 1E. Corrected Micro-v0 CPU architecture smoke — 31 Dec 2026

A bounded CPU-only diagnostic has now exercised the corrected four-stage Micro-v0 encoder through the pinned upstream training loop:

- Workflow: [#52905639959](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52905639959)
- Aggregate-only summary: [artifact #18306150259](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52905639959/artifacts/18306150259)
- Result: exactly 8 optimizer updates completed and the checkpoint recorded `batch_idx_train=8`.
- Device/objective: CPU, CTC-only diagnostic; this is not the intended TDT transducer objective.
- Sample: 256 FLEURS TRAIN clips and 64 DEV clips total (64/16 per language) across Assamese, Bengali, Hindi and Odia. FLEURS publisher TEST was not accessed.
- Corrected encoder: blocks `2,3,8,3`; dimensions `192,256,384,256`; output width 384; feedforward dimensions `768,1024,1536,1024`.
- The local 432,155,578-byte checkpoint was not uploaded. The artifact contains aggregate metadata only. `promotion_eligible=false`.

This confirms the encoder's feature width is aligned with the CTC diagnostic head and that a real CPU optimizer step/checkpoint path works. It does **not** establish TDT loss/kernel execution, recognition quality, WER/CER, streaming behavior, deployment size or competitive performance. Do not use this CTC checkpoint as a substitute for the TDT student.

The free Kaggle T4 notebook was separately pinned to the corrected SOVEREIGN source commit `b2b3f159cbfa0bd3751c06137455e6dab95a0caf`. The notebook contract workflow [#52906734271](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52906734271) passed 12 tests, including explicit assertions for the corrected encoder/feedforward dimensions and `max(encoder_dims) == 2 * first_stage_dim`. Those were static/synthetic CI tests only; they did not open a Kaggle GPU session or start training.

### Next actual training gate

Run `experiments/kaggle_free_gpu_tinyasr_micro_v0_t4_smoke.ipynb` in a user-owned free Kaggle T4 session. It retains the intended FP16 TDT objective, scratch initialization, a 100-update cap and no publisher TEST access. If the free T4 is unavailable or the GPU memory gate fails, stop; do not silently fall back to CTC or use paid compute. After a TDT checkpoint exists, build and validate the native TDT decoder/evaluator against the untouched DEV references before making any quality claim.


## 1H. Natural-speech IndicVoices → Micro-v0 T4 TDT smoke — 31 Dec 2026

A separate Kaggle notebook is now available for the first bounded natural-speech TDT training attempt:

`experiments/kaggle_indicvoices_micro_v0_t4_tdt_smoke.ipynb`

Notebook URL:
https://github.com/Prakash-codeMaker/AI-ML-Files/blob/sovereign-tinyasr-student-distill-2026-12-30/experiments/kaggle_indicvoices_micro_v0_t4_tdt_smoke.ipynb

### What this route does

1. Checks for a Kaggle T4 GPU, at least 14 GiB device memory and at least 8 GiB free working disk. It restricts CUDA to GPU 0, uses FP16, and stops if the free T4 or actual pruned-TDT CUDA kernel is unavailable. No paid fallback is permitted.
2. Clones the Micro-v0 code at the corrected-encoder revision `b2b3f159cbfa0bd3751c06137455e6dab95a0caf`, the natural-speech adapter from PR20 at `84a6a9f9ccc80f7c52a4cda216d6a4d3c5485593`, TinyASR source at `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`, and icefall at `e22bc78f9827ce4059cd4598c19ad08415802c0a`.
3. Uses an ephemeral HMAC key to create a fresh 20% whole-speaker DEV holdout from bounded official IndicVoices v1 TRAIN prefixes (maximum 6,144 MiB compressed; 384/384/256/5,120 MiB for Assamese/Bengali/Hindi/Odia). It audits clip hashes, speaker/recording/path separation and DEV readiness before building the TinyASR bundle.
4. Runs the PR20 `prepare_indicvoices_tinyasr_bundle.py` adapter to verify audited source rows, normalize selected audio to mono 16-kHz PCM16 when necessary, create language-specific TRAIN/DEV manifests and TRAIN-only tokenizer text, and add the pinned v5 EOU marker exactly once.
5. Builds four Lhotse TRAIN cutsets, four DEV cutsets, the combined training mix and four 1,024-piece tokenizers. It validates audio format, cutset presence, tokenizer sizes and the fixed language order `as,bn,hi,or`.
6. Runs the pinned upstream scratch launcher in dry-run mode, verifies the FP16 configuration and actual pruned-TDT CUDA import, then attempts exactly 100 real TDT optimizer updates from random initialization.

### Privacy and result boundary

All raw speech, transcript rows, local manifests, HMAC values and training logs stay in Kaggle's private working directory. The output tarball contains only the checkpoint, tokenizers, recipe, required license/attribution files and aggregate training summary. Publisher VALID and TEST are not loaded. The notebook does not use TinyASR weights as an initialization checkpoint.

A completed 100-update smoke would prove only that the intended TDT training stack can execute on this bounded natural-speech bundle. It is not an ASR-quality or promotion result. A native TDT decoder and a speaker-clustered, untouched DEV evaluation with per-language WER/CER are still required. Do not export/promote INT4 until the float student clears the quality gates.

### Static validation and execution state

The PR18 Kaggle notebook contract workflow [#52909098963](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52909098963) passed all suites: the existing FLEURS T4 notebook tests, nine IndicVoices TDT notebook checks (JSON/code-cell compilation, bounded-data and HMAC/privacy contract, pinned sources, Lhotse/tokenizer handoff, scratch FP16/TDT flags and output-package exclusion checks), and T4 recipe tests. This run used static/synthetic checks only; it did not open Kaggle, access a GPU quota, download speech audio/model weights, or perform training.

The PR20 adapter's synthetic CI [#52908363720](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52908363720) also passed its five adapter-specific tests with the existing natural-speech tests. The latest verified real bounded sample is [run #52908363768](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52908363768), with 9,982 unique gold clips, 11.3889 TRAIN hours and 3.4174 whole-speaker DEV hours (a fresh ephemeral HMAC key changed the DEV assignment).

**Execution state:** the new IndicVoices TDT notebook has not been run in Kaggle. The account holder must open it while signed in, select the free Kaggle T4 ×2 accelerator, enable Internet and execute all cells. No paid GPU or background run is launched by this workflow.


## 1I. Micro-v0 CPU TDT one-update end-to-end verification — 31 Dec 2026

The first end-to-end **TDT transducer** optimizer update has now completed on the free GitHub Actions CPU runner, using a diagnostic pure-PyTorch implementation of the pinned pruned-TDT dynamic program for CPU tensors.

- Workflow: [#52910374628](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52910374628) — completed successfully.
- Aggregate-only result: [artifact #18307476487](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52910374628/artifacts/18307476487).
- Training objective: TDT transducer; CTC disabled; FP32 CPU diagnostic.
- Data: 256 TRAIN and 64 DEV clips from pinned public FLEURS across Assamese, Bengali, Hindi and Odia. Publisher TEST was not accessed.
- Micro-v0 encoder: dimensions `192,256,384,256`, output width 384; feedforward dimensions `768,1024,1536,1024`.
- Verified optimizer updates: exactly **1**, read back from the saved checkpoint's `batch_idx_train`.
- Checkpoint: `epoch-1.pt`, 459,399,924 bytes; SHA-256 `80b7bd1e170e2776c5fd074ef94ea955f88ed78ff7876874b1911e3900b56e00`.
- The checkpoint remained in the ephemeral runner and was **not uploaded**. The artifact contains aggregate metadata only (`checkpoint_uploaded=false`); the hash is a verification record, not a download link.

The CPU fallback's synthetic path-enumeration test and finite-gradient checks passed. The pinned upstream Numba CUDA path was left unchanged. The real CPU update demonstrates that the pinned source, FLEURS materialization, tokenizers, Lhotse cuts, TDT loss/backpropagation, optimizer and checkpoint serialization can work together for one bounded update.

**Interpretation boundary:** this is training-engineering evidence only. It is not a CUDA/T4 execution, throughput result, WER/CER result, conversational-speech result, deployment test or model-promotion gate. The CPU fallback is intentionally diagnostic and is not a replacement for the upstream CUDA kernel.

### Next actual training/evaluation gates

1. Run the existing [IndicVoices T4 TDT notebook](https://github.com/Prakash-codeMaker/AI-ML-Files/blob/sovereign-tinyasr-student-distill-2026-12-30/experiments/kaggle_indicvoices_micro_v0_t4_tdt_smoke.ipynb) or [FLEURS T4 one-step notebook](https://github.com/Prakash-codeMaker/AI-ML-Files/blob/sovereign-tinyasr-student-distill-2026-12-30/experiments/kaggle_free_gpu_tinyasr_micro_v0_t4_smoke.ipynb) in the account owner's free Kaggle T4 session. The CPU fallback must not be used to claim CUDA-kernel validation.
2. Verify the original pruned-TDT CUDA kernel, FP16 execution, optimizer-step counter and packaged checkpoint in the actual T4 session.
3. Build and validate the native TDT decoder and untouched speaker-clustered DEV evaluator; report per-language WER/CER before considering any model-quality or promotion claim.

No paid GPU compute was launched.


## 1J. Google Colab Free T4 route for IndicVoices TDT — 31 Dec 2026

A Colab-compatible copy of the natural-speech TDT notebook is available as an alternative to Kaggle:

- Notebook: [`experiments/colab_indicvoices_micro_v0_t4_tdt_smoke.ipynb`](https://github.com/Prakash-codeMaker/AI-ML-Files/blob/sovereign-tinyasr-student-distill-2026-12-30/experiments/colab_indicvoices_micro_v0_t4_tdt_smoke.ipynb)
- Contract tests: [`experiments/test_colab_indicvoices_micro_v0_t4_notebook.py`](https://github.com/Prakash-codeMaker/AI-ML-Files/blob/sovereign-tinyasr-student-distill-2026-12-30/experiments/test_colab_indicvoices_micro_v0_t4_notebook.py)
- CI: [#52913297137](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52913297137)

The Colab copy retains the same pinned code, data-pipeline, TinyASR and icefall revisions; bounded official IndicVoices v1 TRAIN archive-prefix sample; ephemeral whole-speaker HMAC split; TEST/VALID exclusion; four TRAIN-only 1,024-piece tokenizers; Lhotse cuts; scratch initialization; FP16 TDT objective; original pruned-TDT CUDA kernel; and 100-update cap. Runtime-specific changes are limited to the Colab runtime guard, `/content` workspace and browser download of the privacy-safe package.

The six Colab contract tests pass, including code-cell compilation and the privacy/package boundary. CI did not start a Colab session, allocate a GPU, materialize speech data or perform training.

**Important free-tier limitation:** Google's Colab documentation says free GPU access and hardware availability vary dynamically and are not guaranteed; free runtimes can run for up to 12 hours subject to usage and availability. The notebook fails closed unless it receives an NVIDIA T4 with at least 14 GiB VRAM and the pinned CUDA TDT kernel works. Do not switch to paid plans or billing to bypass unavailable free resources.

The Colab route is a backup execution option, not a claim that Colab has been tested with this recipe. The user must open and run it in their own Colab account. A real 100-update TDT checkpoint and untouched speaker-clustered DEV WER/CER evaluation remain outstanding.


## 1K. Eight-update CPU TDT checkpoint retained — 31 Dec 2026

A subsequent eight-update scratch Micro-v0 TDT run completed on the free GitHub Actions CPU runner and successfully retained the checkpoint as a downloadable Actions artifact.

- Workflow: [#52925301099](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52925301099) — completed successfully.
- Checkpoint artifact: [sovereign-micro-v0-cpu-tdt-checkpoint-8steps](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52925301099/artifacts/18312788454), artifact ID 18312788454; 459,402,102-byte uploaded ZIP; retention through 30 January 2027.
- Checkpoint file: epoch-1.pt, 459,400,691 bytes; SHA-256 581e9936afd22b6bd10ab9e9e4ba8f87adec14c4a6ee5fad19998c244cd532b0.
- The checkpoint records batch_idx_train=8. The bounded run reported training TDT loss 1.333 and validation TDT loss 1.344.
- TDT transducer objective; CTC disabled; FP32 CPU; scratch initialization; pinned TinyASR revision 0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239; stock icefall revision b7d623af542d6100cbe0e982bf69ca36dbc5fe83.
- Data contract: 256 TRAIN / 64 DEV FLEURS examples across Assamese, Bengali, Hindi and Odia; publisher TEST was not accessed.
- The CPU TDT forward/backward self-test requires finite, nonzero gradients for blank, token and duration logits. The pinned CUDA kernel source remains unchanged.

**Sampling evidence and limitation:** each language-specific TinyASR cut-mixture file assigns its one source manifest weight 1.0, and the merged run therefore passes four equal-weight repeated sources to the upstream `CutSet.mux` sampler (see the pinned [`prepare_cuts.py`](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train/prepare_cuts.py) and [Zapformer trainer](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train/zapformer_v10/train.py)). The upstream `lang_mix` diagnostic accumulates sampled audio hours but logs and resets only every 50 batch indices. Because this smoke ran for just 8 updates, its `hi=100.0%` observation was the first batch at batch index 0 (rounded to `0.0 h`), not a summary of all eight updates. It does **not** establish that the run was Hindi-only; it also does not give enough observed batches to prove the realized four-language distribution. The configured sampler is equal-weight, but a per-batch trace is still required before claiming balanced optimizer updates.

**Interpretation:** this is a small training-engineering smoke only. It is not a converged ASR model, balanced four-language result, native decoding result, WER/CER qualification, CUDA/T4 validation, throughput result or promotion claim. The CPU fallback is diagnostic and does not replace the pinned upstream CUDA TDT kernel.

A native greedy TDT inference smoke has since been added to the workflow. It uses the pinned stateless decoder, token joiner, duration head and language-specific vocabulary mask; the planned first pass is two DEV clips per language with aggregate-only WER/CER output. Its result must be read separately from this training result.

An independent CPU rerun also completed eight TDT updates and retained a second checkpoint:

- Workflow: [#52942006421](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52942006421) — training/checkpoint steps succeeded.
- Checkpoint artifact: [artifact #18320646948](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52942006421/artifacts/18320646948), 459,400,825-byte ZIP; expires 30 January 2027.
- Checkpoint file: `epoch-1.pt`, 459,400,691 bytes; SHA-256 `976bfd3a2b8d8e1716e0d0698c3d80d7abc85df6b6ff3c82f103b68090a48100`.
- The integrated decoder step in this rerun did not produce metrics: its script had the three head-dimension conversions but still omitted the trainer's CLI defaults, so model construction stopped at missing `decoder_dim`. The standalone decoder setup has since been changed to merge the pinned trainer's parser defaults before applying the recipe; that corrected path is being validated separately.


## 1L. Earlier native TDT decode smoke — metrics superseded after evaluator bug found — 31 Dec 2026

The earlier eight-clip greedy TDT smoke was executable but is **not valid ASR-quality evidence**. A later reference comparison against the pinned upstream TinyASR implementation found that the Python evaluator called `Joiner.forward_tdt(..., project_input=False)` after projecting only the encoder input. The predictor output was passed without `joiner.decoder_proj`, although the upstream joiner requires both inputs to be projected when `project_input=False`. The previous greedy duration-action constraints also differed from the native runtime. As a result, all WER, CER, output-length, token-count and blank-output metrics produced by this evaluator version are withdrawn as model-quality measurements.

The faulty evaluator versions ran in:
- [#52942878594](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52942878594) — initial eight-clip smoke.
- [#52943636419](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52943636419) — aggregate output-length diagnostic.
- [#52945114347](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52945114347) and [#52945739615](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52945739615) — 128-update scratch checkpoints evaluated with the same faulty decoder.
- [#52949692987](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52949692987) — pretrained 32-update warm-start and baseline evaluated with the faulty decoder.

The evaluator has since been corrected to apply both joiner projections, independently argmax the token and duration heads, prohibit zero-duration blanks, and force a one-frame advance after five consecutive zero-duration tokens, matching the pinned native greedy TDT runtime. See [corrected decoder source](../experiments/tinyasr_tdt_greedy_decode_smoke.py) and PR discussion [#18](https://github.com/Prakash-codeMaker/AI-ML-Files/pull/18#issuecomment-8251940756).

No earlier WER/CER numbers from this section or the next section should be quoted, compared, used for model selection, or described as recognition quality. The corrected paired evaluation is recorded separately once it completes. Publisher TEST remains untouched.

## 1M. 128-update CPU TDT training and decode smoke completed — 31 Dec 2026

A longer 128-update CPU run completed end to end, retained the checkpoint, and ran the same aggregate-only native greedy decoder on two FLEURS DEV clips per language:

- Workflow: [#52945114347](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52945114347) — completed successfully.
- Checkpoint artifact: [`sovereign-micro-v0-cpu-tdt-checkpoint-128steps`](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52945114347/artifacts/18322795663), artifact ID 18322795663; expires 30 January 2027.
- Checkpoint file: `epoch-1.pt`, 459,400,755 bytes; SHA-256 `e78594a08927c974189e6989fe26e6bb78a990f36026bffebef2bc594c614bc8`.
- Aggregate decoder artifact: [`sovereign-micro-v0-cpu-tdt-decode-smoke-128steps-8clips`](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52945114347/artifacts/18321368697), artifact ID 18321368697; 1,221-byte ZIP; expires 30 January 2027. Boundary summary artifact: [#18321994051](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52945114347/artifacts/18321994051).
- Training: exactly 128 optimizer updates recorded in the saved checkpoint; CPU FP32; TDT transducer objective; CTC disabled; pure-PyTorch diagnostic fallback for the pinned pruned-TDT dynamic program; the original upstream CUDA kernel source was not changed.
- Data: 256 FLEURS TRAIN / 64 DEV examples across Assamese, Bengali, Hindi and Odia. Decode sample: 8 DEV clips, exactly 2 per language. Publisher TEST was not accessed. Per-utterance hypotheses and raw audio were not retained in the artifacts.
- Blank outputs: 0 / 8; emitted tokens: 2,010.
- Macro WER: 3.158952 (315.90%); macro CER: 2.966051 (296.61%). Micro WER: 3.578431 (357.84%); micro CER: 2.806391 (280.64%).
- Per-language WER / CER: Assamese 107.84% / 347.31% (55 word errors / 51 reference words; 969 character errors / 279 reference characters); Bengali 100.00% / 434.01% (35 / 35 words; 855 / 197 characters); Hindi 100.00% / 223.56% (57 / 57 words; 503 / 225 characters); Odia 955.74% / 181.54% (583 / 61 words; 659 / 363 characters).
- Output-length diagnostic: 694 hypothesis words versus 204 reference words (3.40×); 3,115 hypothesis characters versus 1,064 reference characters (2.93×). Word-count ratios by language: Assamese 1.08×, Bengali 0.06×, Hindi 0.95×, Odia 9.56×. Character-count ratios: 3.66×, 4.40×, 2.50× and 1.83×, respectively.
- Relative to the same eight-clip smoke on the retained eight-update checkpoint, macro and micro WER improved modestly (332.17% → 315.90%; 377.45% → 357.84%). Macro and micro CER changed only slightly (297.40% → 296.61%; 285.34% → 280.64%). These are descriptive comparisons on eight clips only, not statistically powered quality evidence.
- The configured four-source sampler uses equal source weights; realized per-update language balance remains unmeasured.
- Independent rerun: [workflow #52945739615](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52945739615) also completed exactly 128 CPU optimizer updates. Its checkpoint artifact is [#18322956758](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52945739615/artifacts/18322956758), 459,400,755 bytes; SHA-256 `eaa57e6ff36689e61961635911d70bccd0df632561d1d701484b78fad8bd7185`. Decoder artifact [#18321669663](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52945739615/artifacts/18321669663) reproduced the same aggregate WER/CER and per-language metrics, 0/8 blank outputs, and the same aggregate word/character counts. Checkpoint hashes differed, but the small-sample decode metrics matched. This is an independent workflow rerun, not evidence of quality.

**Interpretation:** exactly 128 CPU TDT optimizer updates and checkpoint retention are verified training-engineering milestones. However, the decoder used for the historical WER/CER and output-length diagnostics was later found to omit the predictor-side joiner projection and to differ from the pinned native greedy TDT rules. Those decoding metrics are withdrawn and must not be used to claim either failure or success of the model. The training run itself remains valid; model quality is undetermined until corrected decoding is completed. This was CPU-only with a pure-PyTorch diagnostic TDT DP fallback, not CUDA/T4. The sample was small, publisher TEST remained untouched, and no promotion claim is supported.

## 1N. Corrected native TDT evaluation of pretrained Indic Zapformer and 32-update adaptation — 31 Dec 2026

The corrected evaluator was run against the exact same 24 FLEURS DEV clips (8 each for Assamese, Bengali and Odia), comparing the untouched upstream pretrained Zapformer checkpoint against the retained 32-update warm-start checkpoint:

- Workflow: [#52951339397](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52951339397) — completed successfully.
- Aggregate artifact: [#18324936041](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52951339397/artifacts/18324936041), name `sovereign-indic-zapformer-32updates-corrected-decode-comparison`; expires 30 January 2027.
- Upstream pretrained model file SHA-256: `0e2d6a68ca6d34952ba386274ded85308a6514c9a0b5f9b2a12678d54898fbc6`.
- Adapted checkpoint SHA-256: `640aa2d187855082351280fbe7b5221ab66317d97cb9662bc706d1a064d60bfd`.
- Evaluation: same 24 FLEURS DEV clips, 8 per language; no raw audio or per-utterance hypotheses retained; publisher TEST was not accessed.
- Decoder: corrected to match pinned native TinyASR greedy TDT rules and joiner projections. The earlier evaluator omitted `joiner.decoder_proj()` when `forward_tdt(project_input=False)` was used, so all earlier WER/CER reports are invalid and superseded.

| Metric | Untouched pretrained baseline | 32-update fine-tune |
|---|---:|---:|
| Macro WER | 37.56% | 100.60% |
| Macro CER | 20.47% | 75.77% |
| Micro WER | 37.39% | 100.43% |
| Micro CER | 20.28% | 76.11% |
| Blank DEV outputs | 0 / 24 | 0 / 24 |

Per-language WER / CER:
- Assamese: 36.11% / 19.34% → 96.11% / 79.20%.
- Bengali: 39.23% / 22.73% → 100.00% / 72.80%.
- Odia: 37.34% / 19.34% → 105.70% / 75.30%.

The 32-update adaptation is substantially worse on this paired sample (macro WER +63.04 percentage points; macro CER +55.30 points). This is a small engineering evaluation, not a statistically powered benchmark, but the direction is severe enough to reject this adapted checkpoint for quality selection or promotion.
- Separate eight-update lower-rate smoke: workflows [#52951282452](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52951282452) and [#52951192677](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52951192677) each saved an eight-update pretrained checkpoint and evaluated the same six DEV clips (two/language) with the corrected decoder. Both aggregate comparisons matched: macro WER 29.13% → 31.96%, macro CER 10.82% → 11.22%. Per-language WER/CER changes: Assamese 21.57%/5.73% → 23.53%/6.09%; Bengali 42.86%/19.29% → 42.86%/19.29%; Odia 22.95%/7.44% → 29.51%/8.26%. This is a very small directional smoke only; it suggests that even eight updates at `lr-scale=0.01` and `max-duration=6` slightly damaged the baseline on this sample, not that all fine-tuning is unsuitable. Artifacts: [#18324414144](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52951282452/artifacts/18324414144) and [#18323734833](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52951192677/artifacts/18323734833).

**Training diagnostic:** workflow [#52949692987](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52949692987) did complete 32 optimizer updates from `batch_idx_train=1000` to 1032, but its fine-tune invocation used `--max-duration 6`; the trainer logged a batch size of 1 and a learning rate of `7.43e-03`. The pinned upstream `train/README.md` recommends starting with `--max-duration 600` and general-domain speech replay when adapting a narrow domain. Its `finetune.sh` defaults are 5,000 total steps and 1,500 cooldown steps. Therefore the 32-step / 6-second-batch run was only a bounded engineering smoke and does not establish that the pretrained foundation is unsuitable. The small data volume, extreme under-batching, and high effective update magnitude are plausible contributors; the logs do not isolate a single cause.

**Decision after 32-update run:** that checkpoint remains rejected for quality selection. The 64-update cautious experiment below is a materially better direction and becomes the current SOVEREIGN adaptation candidate on this small DEV sample, but it is not promotion-eligible. Keep the untouched upstream pretrained checkpoint as the rollback/reference model; do not overwrite it or continue the degraded 32-update checkpoint.

## 1O. 64-update cautious low-rate CPU adaptation — 31 Dec 2026

A second adaptation was restarted from the untouched upstream six-language C6 Zapformer checkpoint, using the corrected native TDT evaluator. It completed 64 actual CPU optimizer updates and evaluated the same 24 DEV clips (8 each for Assamese, Bengali and Odia) as the 32-update comparison.

- Workflow: [#52953262037](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52953262037) — training, checkpoint verification, upload and DEV decode succeeded.
- Checkpoint artifact: [#18326120775](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52953262037/artifacts/18326120775), `sovereign-indic-zapformer-cautious-lr003-maxdur30-64updates`; 1,115,441,306 bytes; artifact digest SHA-256 `52f87ee578f79f995bec5806aa55b4a610d1a35dbd111b309367ba31f43565a1`.
- Aggregate diagnostics: [#18325731820](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52953262037/artifacts/18325731820).
- Model checkpoint file SHA-256: `21222a44b3b41719bf25dc64b48f4b74f655e23bd6f37957f98667d31d193a82`.
- Strict preflight: passed; original C6 architecture, 69,681,249 parameters, six-language order `gu,bn,pa,si,or,as`, and shared 3,584-piece SentencePiece / 3,616 global-token layout retained.
- Training: exactly 64 optimizer updates, batch index 1000 → 1064; CPU FP32; TDT transducer; CTC disabled; pure-PyTorch diagnostic TDT DP fallback; `lr-scale=0.03`; `max-duration=30` seconds; 32-update cooldown; checkpoint save every 16 updates. The training subset remained 64 FLEURS examples each for Assamese, Bengali and Odia (192 total). Gujarati and Punjabi were not added to this target-only adaptation.
- Training-log spot checks at batch indices 0 and 50 still reported `batch size: 1` (learning rates `7.48e-4` and `3.09e-4`, respectively), despite the 30-second max-duration target. Therefore this run must not be characterized as demonstrated multi-example batching; the logs show the configured duration cap did not translate into batches larger than one at those checkpoints.
- Evaluation: same 24 clips as the corrected 32-update paired comparison; 8/language; zero blank outputs for both baseline and adapted checkpoint; publisher TEST untouched.

| Metric | Untouched pretrained baseline | 64-update cautious adaptation |
|---|---:|---:|
| Macro WER | 37.56% | **25.24%** |
| Macro CER | 20.47% | **6.54%** |
| Micro WER | 37.39% | **25.64%** |
| Micro CER | 20.28% | **6.67%** |
| Blank outputs | 0 / 24 | 0 / 24 |

Per-language WER / CER:
- Assamese: 36.11% / 19.34% → 26.11% / 7.00%.
- Bengali: 39.23% / 22.73% → 19.23% / 4.87%.
- Odia: 37.34% / 19.34% → 30.38% / 7.76%.

On this paired sample, macro WER improved by 12.32 percentage points and macro CER by 13.93 points. Micro WER improved by 11.75 points and micro CER by 13.60 points. All three languages improved on both WER and CER; output lengths were close to reference lengths (aggregate hypothesis/reference word ratio 1.004; character ratio 0.991).

**Interpretation:** this is the best SOVEREIGN fine-tuning signal so far and justifies a larger, independent validation. It is still only a 24-clip read-speech diagnostic with a tiny 192-example training subset. It does not establish speaker-disjoint generalization, conversational robustness, Hindi performance, or competitive ASR quality. No promotion claim is supported. Preserve both this checkpoint and the untouched pretrained baseline as separate artifacts.

**Parallel follow-ups:** replay-balanced five-language adaptation [#52953425452](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52953425452) completed with 32 CPU updates from the untouched pretrained checkpoint, using Assamese/Bengali/Odia target data with Gujarati/Punjabi replay. On the same 40 DEV clips (8/language), baseline → replay-adapted macro WER was 37.14% → 37.65% and macro CER 21.94% → 21.85%; target/replay language details are recorded in the aggregate artifact [#18326120925](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52953425452/artifacts/18326120925). This is not selected because overall WER did not improve. Replay-balanced checkpoint artifact [#18326340517](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52953425452/artifacts/18326340517).

## 1P. Native TZF7 CPU export benchmark — 31 Dec 2026

The corrected native benchmark [workflow #52956920656](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52956920656) completed successfully. It evaluated five model packs through the native TinyASR CPU C API (beam 4, two threads) on the exact same 90 held-out FLEURS validation clips (30 each Assamese, Bengali, Odia):

| Pack | Model size | Macro WER | Macro CER | Micro WER | Micro CER | Mean latency |
|---|---:|---:|---:|---:|---:|---:|
| Official upstream INT4 | 42.79 MB | **18.83%** | **4.64%** | 18.90% | 4.66% | 0.422 s |
| Pretrained exported INT4 | 42.79 MB | **18.83%** | **4.64%** | 18.90% | 4.66% | 0.421 s |
| Pretrained exported INT8 | 72.41 MB | 19.44% | 4.76% | 19.49% | 4.80% | 0.434 s |
| 64-update live-weight INT8 export | 72.41 MB | 21.77% | 5.64% | 21.85% | 5.68% | 0.429 s |
| 64-update live-weight INT4 export | 42.79 MB | 23.67% | 6.43% | 23.80% | 6.49% | **0.411 s** |

- Full aggregate report and all four exported TZF7 files: artifact [#18327236476](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52956920656/artifacts/18327236476), sovereign-tinyasr-tzf7-cpu-pretrained-vs-adapted-int8-int4, 214,003,402 bytes; artifact digest SHA-256 466c09e9457b214e238796532ca3507aa42874c48e123d95e28466c81f1c85f9; expires 30 January 2027.
- Strict preflight confirmed the upstream Zapformer C6 checkpoint has 69,681,249 parameters, 3,584 SentencePiece pieces and 3,616 global IDs. The exporter was patched at runtime to emit the correct shared-token header for six language aliases: shared=3616, lang_size=0, first_block_all=1. Pretrained and adapted TZF7 files were all accepted by the native runtime.
- Pretrained exported INT4 exactly reproduced the official INT4 baseline metrics to every reported decimal; this validates the exporter/quantizer path for this architecture. Pretrained INT8 was slightly worse on WER/CER and 2.8% slower, with a 69% larger file.
- Adapted exports in this run were generated from the live model state in epoch-1.pt, not model_avg. They were inferior to the official INT4 reference on this 90-clip native sample. The corrected Python DEV evaluator selected model_avg when present; a separate repeat [workflow #52957687592](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52957687592) is now exporting and testing that exact averaged state. Do not interpret this live-weight native result as the final assessment of the averaged checkpoint.
- Native C API normalization/decoding differs from the Python TDT evaluator. Its absolute WER/CER values must not be compared directly with the corrected 24-clip Python DEV figures. Comparisons within this five-pack C API run are same-data, same-runtime and valid.
- FLEURS validation manifest summary: 90 unique clips, 0.30405 hours total, 30/lang; previous validation and publisher TEST source hashes were excluded using ledger SHA-256 3179ac6262ea7b195bb33a642c70e57166baddacf79396a6623064396ee90253. Publisher TEST audio or text was not materialized or read.

**Decision:** official INT4 remains the strongest validated CPU deployment pack. Pretrained INT8 offers no accuracy or latency advantage; exported pretrained INT4 is a benchmark-equivalent reproduction with virtually identical size and latency. The live-weight adaptation exports did not beat the official INT4 reference. Keep the 64-update adaptation as a research candidate only pending the averaged-weight comparison and a larger, independent gold evaluation. No promotion.

### Next engineering priorities

1. Preserve the untouched pretrained C6 checkpoint and official INT4 pack as deployment baselines. Keep the 64-update checkpoint as a research candidate, not a release candidate; the first native adaptation export used live weights and underperformed the baseline.
2. Finish the averaged-weight native comparison [#52957687592], which uses model_avg to match the corrected Python DEV evaluation. Only change the candidate decision after that same-90-clip C API result is verified.
3. Before adding many more updates, make the CPU trainer form and log genuinely multi-example batches (the 64-update run logged batch size 1 at indices 0 and 50); compare a measured larger-batch restart against the same fixed DEV clips.
4. Keep the completed replay-balanced five-language experiment as a retention control; it did not improve macro WER on its 40 fixed DEV clips. Do not select that checkpoint.
5. Expand evaluation with a larger, speaker-disjoint and conversational gold set. Do not start a multi-thousand-step CPU adaptation on 192 read-speech examples alone.
6. Retain publisher TEST isolation, strict tokenizer/architecture checks, realized language-mix evidence, speaker-disjoint evaluation, and every existing promotion gate. Hindi remains a separate Zipformer expert.
