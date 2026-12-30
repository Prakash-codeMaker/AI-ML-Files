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
  --min-agreement 0.88
```

The script stores the TinyASR and Pravega hypotheses, agreement score, source hashes, license metadata, dataset revision and speaker HMAC locally. Do not upload its JSONL output or any transcript file to GitHub Actions artifacts.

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

## 2. Gold plus pseudo-label mixture

Keep human-transcribed gold data as a separate source of truth. For controlled runs, compare sampling weights:

- 90% gold / 10% accepted pseudo labels
- 70% gold / 30% accepted pseudo labels
- 50% gold / 50% accepted pseudo labels

Do not replace a gold transcript with a teacher transcript. Record the source of every target at cut level. Use broad-domain gold replay to reduce forgetting.

## 3. Model training

The official TinyASR recipes use their custom Zapformer/Zipformer training stack, TDT components, k2/icefall tooling and NVIDIA CUDA. Reuse that stack at the pinned upstream revision for the first real student run; do not invent a generic CTC/Transformers trainer and claim it is equivalent.

- Train a full Zapformer C6-derived four-language control.
- Train the smaller Micro-v0 configuration in `experiments/configs/sovereign_tinyasr_zapformer_micro_v0.json`.
- Use sequence-level transducer/TDT supervision for the first distillation phase.
- Only add teacher-forced joiner KL after both FP32 teacher and student expose logits on matching token prefixes and pruned positions.
- Average 3–5 cooldown-tail checkpoints.
- Run INT4 group-64 QAT only after the float32 student passes quality checks.
- Use the upstream Zapformer exporter and validate that the resulting TZF pack loads with the exact pinned C API/runtime.

Hindi's published upstream checkpoint is a dequantized Zipformer, while the other Indian group checkpoint is a Zapformer. Never load the Hindi Zipformer state dict into the Zapformer student. Use its transcript outputs as the Hindi sequence teacher, or run a separate Zipformer control.

## 4. Acceptance gates

Freeze a speaker-disjoint natural-speech DEV split before training. Publisher TEST remains closed. Compare every language separately and do not use an aggregate score to conceal regressions.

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
