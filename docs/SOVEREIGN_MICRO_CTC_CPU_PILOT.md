# SOVEREIGN Micro — free CPU CTC distillation pilot

**Status:** isolated feasibility branch; separate from the Zapformer-v10/TDT Micro-v0 target.

## Why this branch exists

The intended Micro-v0 student uses the upstream TinyASR Zapformer/TDT training stack. That stack expects CUDA, k2/icefall and upstream custom training components. A free GitHub CPU runner cannot honestly be described as executing that recipe.

This branch therefore adds a small, executable CTC baseline to test the data path and produce a genuine trained student artifact without paid compute. It is not a substitute for Micro-v0 and will not replace it.

## Experiment

- Source: pinned google/fleurs revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd, CC-BY-4.0.
- Training: TRAIN split only, Assamese, Bengali, Hindi and Odia.
- Gold pool: 48 human-transcribed clips per language.
- Pseudo pool: a separate 48 TRAIN clips per language. Their references are withheld from the teacher routine and optimizer.
- Teachers: pinned TinyASR INT4 pack and SOVEREIGN Pravega beam+LM.
- Pseudo acceptance: normalized character edit similarity of at least 0.88.
- Gold/pseudo sampling weight: 70:30.
- Development: 24 clips per language from VALIDATION only.
- Publisher TEST is never loaded.
- Architecture: 80-bin log-mel front end, two-layer bidirectional GRU and character CTC head.
- Compute: free public GitHub CPU runner only.

The FLEURS dataset description states that TRAIN speakers differ from DEV/TEST speakers. The converted schema used here does not expose stable speaker IDs, so no speaker-cluster bootstrap claim is made. This is a small scripted-speech feasibility test, not conversational evaluation.

## Outputs and privacy

The workflow uploads only:
- The actual trained CPU CTC checkpoint.
- Aggregate metrics, training loss, parameter count and actual checkpoint bytes.
- Per-language counts and pseudo-label quality measured against hidden TRAIN references after teacher inference.

Audio, transcripts, per-record predictions and source manifests remain on the ephemeral runner and are not uploaded. The protected IndicConformer checkpoint and default SOVEREIGN route are not touched.

## Promotion boundary

This pilot does not produce a TinyASR-compatible TZF export or an INT4 model. Its purpose is to answer:
1. Can the public CPU path execute the complete teacher-consensus-to-student-training loop?
2. How noisy are teacher-consensus labels on hidden TRAIN references?
3. What are the actual CTC student WER/CER results on the separate FLEURS VALIDATION split?
4. What are the measured parameter count and checkpoint bytes?

A poor result is still a useful feasibility result. No claim that it beats TinyASR is made in advance. The Zapformer/TDT Micro-v0 still requires its upstream CUDA training environment and a larger speaker-diverse gold/unlabelled speech source.
