# Assamese-first cross-lingual adaptation: SeqStack and task-informed PEFT

**Date:** 29 December 2026  
**Status:** research design and architecture audit only. No SeqStack or FCCA model has been trained by SOVEREIGN.

## Why this direction deserves a controlled test

Our four-language frozen OmniASR/FLEURS pilot showed the largest error rates in Odia and Assamese. A September 2026 study directly tested cross-lingual transfer into Assamese and selected Bengali as the closest source language. In its Whisper experiment, a frozen Bengali adapter followed by a trainable Assamese adapter reached 34.1% WER, compared with 40.5% for target-only adapter tuning and 36.3% for full fine-tuning. These are the paper authors' results on their own Whisper setup, not SOVEREIGN measurements.

Primary study: https://arxiv.org/abs/2609.15758

The valuable hypothesis is not simply “train another Assamese adapter”. It is: first learn a useful Bengali acoustic transformation, freeze it, then train a small Assamese-specific adapter on top. This could reuse phonetic and acoustic structure shared by related languages while preserving target-language capacity.

## What the SeqStack paper does

The study uses bottleneck residual adapters on feed-forward outputs in Whisper encoder and decoder layers. Each adapter has a down-projection, nonlinearity and up-projection. Its up-projection is initialized near zero so insertion initially preserves the pretrained function.

The sequential procedure is:

1. Train a source-language adapter on source-language TRAIN data.
2. Freeze the source adapter.
3. Insert a target-language adapter after the source adapter.
4. Train only the target adapter on target-language TRAIN data.
5. Keep both adapters in the inference path.

For an encoder feed-forward output h, the sequential mapping is:

    h_source = h + Phi_source(h)
    h_stack  = h_source + Phi_target(h_source)

The source adapter is not overwritten by target fine-tuning. This differs from simply initializing the target adapter with the source weights.

The paper ranks source candidates using encoder representation similarity, token coverage, and genealogical similarity. For Assamese it selected Bengali as closest, Hindi as a medium-related control, and Mandarin as distant. Those ranks are a strong prior for our investigation, not a replacement for model-specific measurement.

## How it maps to OmniASR CTC

OmniASR CTC is an encoder-only model with a CTC output head. It has no autoregressive text decoder, so the paper's decoder-side adapter component cannot be ported.

The official Transformers source was inspected:
- https://github.com/huggingface/transformers/blob/main/src/transformers/models/omniasr_ctc/modeling_omniasr_ctc.py
- https://github.com/huggingface/transformers/blob/main/src/transformers/models/omniasr/modeling_omniasr.py

The audio encoder has 24 OmniASREncoderLayer blocks. Each block runs pre-normalized self-attention followed by dropout and residual addition, then pre-normalized feed-forward processing followed by dropout and residual addition. The feed-forward component contains an intermediate projection, activation, and output projection.

The candidate OmniASR insertion point is the output of each block's feed-forward module, immediately before the block's existing dropout and outer residual addition. In the loaded checkpoint, the corresponding path is expected to be under the audio tower's layer list and feed-forward submodule. This path must be verified against the pinned loaded object in a smoke test before any adapter is applied.

A CTC port should use:
- a frozen source bottleneck adapter;
- a zero-initialized target bottleneck adapter stacked after it;
- a frozen backbone, source adapter, CTC head and subsampling stack during target training;
- a report that records adapter order, dimensions, exact parameter counts, source/target revisions and state hashes.

This is a **SeqStack-inspired OmniASR CTC adaptation**, not a faithful reproduction of the Whisper paper. The source paper's decoder and model topology are absent here.

## Source-language ranking: measure it, do not assume it

For Assamese, candidates should initially include Bengali, Hindi and a more distant control. Source ranking must be computed on TRAIN/DEV only and frozen before TEST is opened.

### 1. Encoder representation similarity

Use approximately 100 recordings per candidate language from publisher TRAIN or a reserved source-selection subset of TRAIN. Extract hidden states from the pinned OmniASR encoder and mean-pool only non-padding frames. L2-normalize recording vectors, then compute language centroids. Report cosine similarity by four depth bands: layers 0–5, 6–11, 12–17 and 18–23. Remove the across-language centroid mean before cosine comparison to reduce anisotropy.

A single global cosine score is insufficient: source similarity may vary substantially by depth.

### 2. CTC vocabulary and script-aware coverage

Do not reuse Whisper decoder BPE token coverage. OmniASR CTC has its own output vocabulary. Inspect its exact tokenizer/vocabulary revision and calculate:
- target grapheme coverage;
- script-class coverage;
- full code-point and combining-mark coverage;
- character-sequence coverage as a secondary measure.

Do not treat shared byte fragments or common punctuation as evidence of phonetic relatedness.

### 3. Genealogical similarity

Use a revision-pinned Glottolog or URIEL family representation. Record the source-data version, the encoded family vectors and the similarity values. Do not invent a numeric family score from a language's name or geographic proximity.

The paper's Bengali-to-Assamese result is a useful starting hypothesis, but this CTC-specific ranking must be independently calculated.

## First controlled experiment matrix

All arms must use the same pinned OmniASR base, training audio, target DEV split, optimizer-update budget, transcript normalization and held-out recordings.

| Arm | Source stage | Target stage | What it tests |
|---|---|---|---|
| Frozen base | None | None | Reference baseline |
| Target-only adapter | None | Assamese adapter | Monolingual adaptation |
| Bengali-only adapter | Bengali adapter | None | Source-only transfer |
| Warm-start control | Bengali adapter weights initialize target adapter | Train Assamese adapter | Initialization transfer only |
| Bengali-to-Assamese SeqStack | Train Bengali source adapter and freeze it | Train Assamese adapter above it | Main cross-lingual transfer hypothesis |
| Hindi-to-Assamese stack | Train Hindi source adapter and freeze it | Train Assamese adapter above it | Medium-related source control |
| Distant-source stack | Train an independently selected distant-language source adapter and freeze it | Train Assamese adapter above it | Negative transfer control |

### Parameter accounting

For a 1024-dimensional hidden state and a bias-free bottleneck adapter of width 32, one adapter contains two matrices of size 1024 by 32 per layer. Across 24 layers that is 1,572,864 stored parameters. Two stacked width-32 adapters therefore store the same number of adapter weights as one width-64 target-only adapter.

This is a storage-matched example only. Before execution, inspect the pinned checkpoint dimensions and calculate counts from actual modules. Report separately:
- trainable target-adapter parameters;
- frozen source-adapter parameters;
- total stored adapter bytes;
- one-time source-adapter training cost;
- amortized source-adapter cost across target languages.

Use two comparison views:
1. Equal target-trainable budget: target-only versus SeqStack target stage.
2. Equal total stored-parameter budget: source-plus-target stack versus wider target-only adapter.

The source adapter may be reused across more than one target language. This amortization should be reported rather than hidden.

### Data and evaluation contract

- Source adapter training uses source-language TRAIN only.
- Target adapter training uses Assamese TRAIN only.
- Source choice, layer placement, rank, learning rate and checkpoint selection use TRAIN/DEV only.
- Run at least three seeds for a meaningful study (13, 29, 47), with equal sample exposure and update budgets across arms.
- A 40-update smoke run may verify code and shapes but is not a performance study.
- Do not use the previously opened FLEURS TEST sample for source selection or hyperparameter tuning. It can only support a labelled paired follow-up, not a new untouched final-test claim.
- A final result requires a new test source with verified speaker grouping. Common Voice 28 offers a public read-speech route once the account holder accepts the exact Mozilla Data Collective conditions. IndicVoices remains preferable for natural/spontaneous speech but is gated and requires the account holder's explicit acceptance.
- Keep source audio, HMAC keys and private manifests local. Reports may include audio hashes and aggregate metrics but must not upload audio or contributor identifiers.

## A second task-informed PEFT direction: FCCA and AR-FCCA

A second recent preprint, Adaptive Fisher-Whitened Cross-Covariance for Low-Resource Speech Recognition (arXiv:2609.29800, 24 September 2026), proposes a task-informed subspace rather than deriving the basis from the backbone weights alone.

Paper: https://arxiv.org/abs/2609.29800

The method collects layer inputs x and back-propagated output errors delta, estimates input, error and cross-covariance statistics, and constructs a Fisher-whitened cross-covariance matrix:

    G_tilde = D^(-1/2) G A^(-1/2)

An SVD of this matrix defines left and right low-rank bases. After inverse whitening and orthogonalization, the weight update is:

    W' = W + scale * P * R * Q^T

The P and Q bases are frozen; the small core R is trainable. Adaptive-Rank FCCA allocates per-matrix ranks to maximize retained task-informed spectral energy under a global core budget:

    maximize sum_l E_l(r_l), subject to sum_l r_l^2 = B

The paper evaluates Whisper-medium and Qwen3-ASR, not OmniASR CTC. Its reported results are the authors' results and must not be treated as evidence for SOVEREIGN.

Potential OmniASR experiment:
1. Collect encoder projection activations and CTC-loss gradients from a dedicated calibration subset of TRAIN.
2. Estimate covariance matrices with documented shrinkage/stability controls.
3. Build exact P/Q bases and train R.
4. Compare standard FCCA and adaptive rank against parameter-matched LoRA and SumRA.
5. Report trainable core parameters **and** stored frozen P/Q bytes. Core parameters alone understate total adapter storage.

The preprint uses a much larger calibration setup than our 64-example Odia smoke pilot. Do not reuse that tiny pilot as a definitive FCCA calibration set. This method should come after a stable SeqStack pilot and the current SumRA-versus-LoRA experiment.

## A third research lead: gradient-driven sharing

The IWSLT 2026 CUHKSZ system describes gradient-driven parameter sharing and curriculum distillation in multilingual speech translation/recognition research. It uses inter-language gradient behaviour to guide shared versus language-specific parameters. This motivates measuring per-language gradient cosine similarity and rank allocation on OmniASR rather than assuming every language needs identical private capacity.

It is a separate hypothesis, not a recipe to copy directly: the paper's architecture, task and BLEU-based evaluations differ from this OmniASR CTC WER/CER setting.

## Recommended order

1. Finish and audit the current Odia matched SumRA/LoRA pilot; inspect gradient norms, clipping frequency and DEV behavior.
2. Implement a small OmniASR FFN bottleneck adapter with exact zero-init identity tests.
3. Recompute Assamese source ranking from OmniASR TRAIN/DEV activations, script-aware CTC vocabulary coverage and version-pinned genealogical data.
4. Run Bengali-to-Assamese SeqStack with target-only, source-only, warm-start and Hindi/distant-source controls.
5. Only after that transfer route is validated, implement FCCA/AR-FCCA as a new, separately named PEFT arm.
6. Repeat on licensed speaker-grouped read speech and then natural/spontaneous IndicVoices if account-holder access is granted.

## Claim boundaries

- This document is a research design and architecture audit; no SeqStack or FCCA code, adapter, training run or performance improvement is claimed.
- The cited papers use Whisper or Qwen model families and their own datasets. Any OmniASR CTC port requires independent verification.
- The current FLEURS baseline is read speech and its converted schema has no speaker ID. Sentence-group confidence intervals are not speaker-cluster intervals.
- The original SOVEREIGN PRISM 0.2.6 source archive remains unrecovered. SeqStack, FCCA, SumRA, LoRA and DAMA-inspired methods remain separately named experiments, never aliases for original PRISM.
- No gated data access, paid compute, or main-branch modification is part of this proposal.
