# OmniASR four-language frozen-base FLEURS pilot — 29 December 2026

## Result classification

**Completed:** real frozen-base ASR inference on 200 public FLEURS TEST recordings.
**Not done:** model fine-tuning, LoRA training, SumRA training, DAMA adaptation, original PRISM execution, teacher distillation or Edge quantization.

This is a small engineering pilot, not a leaderboard benchmark and not a speaker-disjoint evaluation. It gives us a real baseline and shows where adaptation effort should be concentrated.

## Immutable inputs

| Item | Pinned value |
|---|---|
| Model | hf-audio/omniasr-ctc-300m-v2 |
| Model revision | fb9c4942543c9f3dbfa09df7d448618dd47cd1b5 |
| Loaded model parameter count | 325,982,768 |
| Architecture | OmniASRForCTC |
| Dataset | google/fleurs |
| Dataset revision | 70bb2e84b976b7e960aa89f1c648e09c59f894dd |
| Publisher split | test only |
| Configurations | as_in, bn_in, hi_in, or_in |
| Sample | 50 recordings per language; 200 total |
| Sampling seed | 20261229 (per-language offset for independent reservoir samples) |
| Dataset licence | CC-BY-4.0 |
| Device | CPU only; torch.cuda.is_available() == False |
| CPU threads | 4 |

The workflow streamed only the official FLEURS TEST configurations. It did not use train or validation data and did not send audio to external teachers. The report contains predictions and metrics, not audio files.

## Main results

Text normalization was NFC + casefolding + punctuation removal while preserving native script/diacritics. WER uses whitespace-delimited words. Grapheme CER uses Unicode extended grapheme clusters (regex \X). Code-point CER is retained separately; grapheme CER is the more useful primary character metric for these scripts.

| Language | Clips | Sentence-ID groups | Micro WER | Grapheme CER |
|---|---:|---:|---:|---:|
| Assamese | 50 | 45 | 47.88% | 17.26% |
| Bengali | 50 | 48 | 35.55% | 12.50% |
| Hindi | 50 | 45 | 25.90% | 12.01% |
| Odia | 50 | 46 | 54.30% | 20.68% |
| **Pooled micro** | **200** | — | **40.07%** | **15.65%** |
| **Macro across languages** | — | — | **40.91%** | **15.61%** |

Word-level totals: 1,636 edits over 4,083 reference words. Grapheme-level totals: 2,463 edits over 15,742 reference graphemes.

A reproducible sentence-group bootstrap utility was added at scripts/bootstrap_fleurs_sentence_groups.py. The fixed-language analysis uses 5,000 resamples, resampling publisher sentence-ID groups with replacement within each language and keeping all sampled recordings from a selected sentence group together. It reports two distinct estimands:

| Language | WER 95% interval | Grapheme CER 95% interval |
|---|---:|---:|
| Assamese | 44.34–51.55% | 15.50–19.09% |
| Bengali | 31.92–38.89% | 11.03–13.92% |
| Hindi | 22.93–28.98% | 10.18–14.07% |
| Odia | 48.28–60.11% | 17.34–24.39% |
| **Fixed-four-language macro** | **38.83–42.97%** | **14.48–16.78%** |
| **Pooled micro** | **37.99–42.20%** | **14.52–16.83%** |

The fixed-four-language macro interval conditions on these four target languages; it does not resample the languages themselves. The pooled micro interval weights by reference units. These estimates supersede the earlier macro interval in this document, which used a different macro resampling estimand. The point estimates are unchanged.

These are **sentence-group** intervals, not speaker-cluster intervals. The current converted FLEURS schema used here has no row-level speaker ID. Do not present these intervals as evidence of speaker-independent generalization.

## Reproducible uncertainty analysis added to the research branch

The report-only bootstrap utility recomputes WER and Unicode extended grapheme CER directly from saved references and hypotheses, groups repeated FLEURS metadata IDs, checks source-audio hash uniqueness, and reports pooled-micro and fixed-language-macro intervals. It does not load audio, rerun ASR, read train/validation rows, or tune a model.

- Utility path: scripts/bootstrap_fleurs_sentence_groups.py
- Synthetic regression tests: sovereign_speech_lab/test_indicvoices_fleurs_bootstrap.py
- Protocol CI with the grapheme package pinned: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52460123982

After downloading and extracting the compact four-language pilot artifact, run the utility against its JSON report with 5,000 resamples and seed 20261229. The input is the metadata/prediction report only; audio is not required.

## Why sentence-group resampling matters

FLEURS contains multiple recordings for some sentences. In this sampled set, repeated publisher sample IDs corresponded to repeated recordings with the same reference transcript: 45/48/45/46 distinct sentence-ID groups from 50 recordings per language. The confidence-interval code therefore resampled all recordings belonging to a selected sentence ID together rather than incorrectly treating every recording as independent.

The FLEURS dataset card describes one to three recordings per sentence and sentence-based train/dev/test construction:
- https://huggingface.co/datasets/google/fleurs/blob/5da6429124ce683631bb39124db5b5fd5257b94a/README.md

The currently pinned converted FLEURS schema lists id, num_samples, path, audio, transcription, raw_transcription, gender, lang_id, language and lang_group_id; it does not expose speaker_id:
- https://huggingface.co/datasets/google/fleurs/blob/70bb2e84b976b7e960aa89f1c648e09c59f894dd/README.md

## Runtime and efficiency

| Metric | Result |
|---|---:|
| Evaluated audio | 0.7042 hours |
| Median model inference time | 2.270 s/recording |
| P95 model inference time | 3.810 s/recording |
| Model-only real-time factor | 0.1875 |

Model-only RTF excludes dataset streaming, audio decoding and preprocessing. This is not end-to-end client latency. All measurements were on a standard CPU-only runner using torch 2.16.0+cpu, Transformers 5.27.1 and four CPU threads.

## First diagnosis

The frozen open backbone is not yet close to the target quality on these four Indic read-speech samples. The largest error areas are:

1. **Odia: 54.30% WER / 20.68% grapheme CER.**
2. **Assamese: 47.88% WER / 17.26% grapheme CER.**
3. Bengali: 35.55% WER / 12.50% grapheme CER.
4. Hindi: 25.90% WER / 12.01% grapheme CER.

This suggests prioritizing low-resource language adaptation and transcript normalization/error analysis rather than treating all four languages as equally solved. It does not prove that model adaptation will fix the gap. A larger speaker-aware evaluation is still required.

## OmniASR structure observed

The loaded checkpoint exposes 146 nn.Linear modules:
- 24 transformer blocks, indices 0–23, each with six linear modules (q_proj, k_proj, v_proj, out_proj, intermediate_dense, output_dense): 144 modules.
- One model.audio_tower.subsampling.projection.
- One ctc_head.

The complete module names and weight dimensions were inventoried from the loaded checkpoint. The CTC output head and subsampling projection should remain frozen in the first matched adapter controls. The initial target is the 144 transformer-block linears.

### Matched parameter-budget design

For a linear layer with dimensions out × in:
- SumRA trains only B with shape out × rank; A is a frozen buffer.
- Standard LoRA trains A with shape rank × in and B with shape out × rank.

On this backbone, a matched pair is:
- SumRA rank 16 versus LoRA rank 8 for the same transformer-block linears.
- Both have identical trainable parameter counts on these module shapes.

Two schedules are defined from the observed 24-layer layout:

1. **Uniform control:** layers 0–10 and 13–23; SumRA rank 16 versus LoRA rank 8. The planned trainable budget is 3,244,032 parameters, approximately 0.995% of the loaded model.
2. **DAMA-inspired U schedule:** layers 0–8 and 14–23 use SumRA rank 16 / LoRA rank 8; central layers 9–13 use SumRA rank 8 / LoRA rank 4. The planned trainable budget is 3,170,304 parameters, approximately 0.972% of the loaded model.

Both counts are calculated over the 144 transformer-block linears only; the CTC head and subsampling projection remain frozen. The second schedule is a **DAMA-inspired OmniASR adaptation**, not a paper-faithful DAMA reproduction. DAMA's paper-faithful study used Whisper-large-v2; cross-architecture results must be labelled separately. These are parameter-plan calculations, not evidence that full adapters have been injected or trained.

## Verification links

- Four-language 50-recording-per-language pilot (successful): https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52450495634
- Earlier 12-recording-per-language smoke pilot: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52449903380
- SumRA synthetic self-check and Hindi smoke run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52449344607
- Protocol CI (38 tests, matrix structural validation): https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52454504369

## Limitations and next required evidence

- 50 recordings per language are too few for a publication claim.
- FLEURS is read speech and cannot substitute for IndicVoices spontaneous/conversational speech.
- No speaker ID in the current converted schema; sentence-group bootstrap is not speaker bootstrap.
- No PRISM, SumRA, LoRA or DAMA model was trained.
- A full-model SVD adapter injection has not yet been performed; the next test uses one copied real checkpoint projection.
- No real WER/CER improvement has been demonstrated.
- Original SOVEREIGN PRISM 0.2.6 source remains unrecovered; the SumRA component is separately labelled.
- No paid GPU, model API or gated dataset access was used.

Next: finish source-audio uniqueness and loaded-module budget verification; test one exact SumRA SVD on a loaded OmniASR projection; then run a strictly matched LoRA-versus-SumRA adaptation pilot on training data with this test sample held out.


## Additional provenance and adapter verification — 29 December 2026

### Source recording uniqueness and full module inventory

A follow-up run (52453723151) repeated the same 200-clip sample and passed with a compact metadata/prediction artifact. It verified:
- 200 unique SHA-256 hashes of the actual selected source audio bytes.
- 200 unique hashed publisher audio paths.
- No audio bytes or original paths were written to the artifact.
- Full publisher TEST stream counts observed: Assamese 984, Bengali 920, Hindi 418, Odia 883.
- The model module tree contains 24 transformer blocks, exactly six target linears per block (144 block projections), one audio subsampling projection and one CTC head.
- Exact matched schedule calculations from actual loaded module dimensions: 3,244,032 parameters for the uniform SumRA-16/LoRA-8 control and 3,170,304 for the U-schedule SumRA-16/8 and LoRA-8/4 control.

Verification run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52453723151

The inference results matched the original 50-per-language pilot. The second run had a different CPU-time profile (median 3.302 s/clip; model-only RTF 0.279) while calculating the inventory and provenance hashes; treat timing variation as runner/runtime variability, not an ASR quality difference. The initial run's latency figures remain the quoted reference measurement in the main table.

### Real pretrained-weight SumRA/LoRA integration

A separate CPU-only smoke test (52454916339) loaded the pinned 325,982,768-parameter OmniASR checkpoint and tested copied wrappers against the real pretrained projection: model.audio_tower.layers.0.attention.q_proj, shape 1024×1024.

| Check | SumRA | LoRA |
|---|---:|---:|
| Rank | 16 | 8 |
| Trainable parameters | 16,384 | 16,384 |
| Zero-init preserves original layer output | PASS | PASS |
| Base layer remains frozen | PASS | PASS |
| Trainable factor receives nonzero gradient | B: PASS | B: PASS |
| Basis/parameter constraints | frozen A; row orthogonality max off-diagonal 5.84e-6 | A and B trainable |

The exact SumRA SVD took 0.1443 seconds on this single 1024×1024 projection using the free CPU runner. The report also records the source weight SHA-256. The original loaded model was not modified.

Verification run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52454916339

**Boundary:** this is a single copied projection wrapper check, not a full block/model adapter injection, no optimizer training, no audio inference with adapters, and no WER/CER improvement. A subsequent test is expanding this same integration check to all six linears in one actual transformer block, including the 4096×1024 and 1024×4096 feed-forward projections.



## All six real transformer-block projections: matched control verification

The next test (run 52455898621) expanded the single-q_proj check to all six actual pretrained linear modules in OmniASR transformer block 0:

| Projection | Shape (out × in) | SumRA rank 16 params | LoRA rank 8 params | Individually matched? |
|---|---:|---:|---:|---|
| q_proj | 1024×1024 | 16,384 | 16,384 | Yes |
| k_proj | 1024×1024 | 16,384 | 16,384 | Yes |
| v_proj | 1024×1024 | 16,384 | 16,384 | Yes |
| out_proj | 1024×1024 | 16,384 | 16,384 | Yes |
| intermediate_dense | 4096×1024 | 65,536 | 40,960 | No — FFN pair balances |
| output_dense | 1024×4096 | 16,384 | 40,960 | No — FFN pair balances |
| **Block 0 aggregate** | — | **147,456** | **147,456** | **Yes** |

This corrects the matched-budget interpretation: on rectangular feed-forward layers, SumRA rank 16 and LoRA rank 8 do not match individually. They match exactly over the paired FFN up/down projections and the whole transformer block. Attention projections match individually.

All six modules passed zero-initialization output equivalence, base-weight freezing, trainable-factor gradient checks and SumRA row-basis orthogonality. The maximum off-diagonal Gram value across the six SumRA bases was 2.51e-5, below the 1e-4 test threshold. The exact SVDs completed in about 2.47 seconds total on this block's six copied matrices.

Verification run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52455898621

The original model was not modified. No optimizer step, fine-tuning, full-model injection, audio loading or ASR quality evaluation was performed in this six-projection test. The next job checks full 22-layer uniform adapter injection and the unchanged-logit guarantee for both controls.


## Full-model uniform adapter injection verification

Run 52456122639 loaded the pinned OmniASR checkpoint twice and applied the uniform matched schedule across all 22 selected transformer blocks. The model has 24 blocks; layers 11 and 12 are deliberately excluded in this initial uniform control. Each method wraps 132 linear projections.

| Verification | SumRA | LoRA |
|---|---:|---:|
| Method rank | 16 | 8 |
| Wrapped modules | 132 | 132 |
| Runtime trainable parameters | 3,244,032 | 3,244,032 |
| Percent of 325,982,768-parameter model | 0.9952% | 0.9952% |
| Max absolute full-model logit change at initialization | 0.0 | 0.0 |
| CTC head frozen | PASS | PASS |
| Subsampling projection frozen | PASS | PASS |
| All non-adapter parameters frozen | PASS | PASS |
| Unexpected trainable tensors | 0 | 0 |

SumRA injection took 47.46 seconds on the standard CPU runner; LoRA wrapping took 0.017 seconds. The full model's logits remained bit-identical on a deterministic synthetic 16 kHz waveform before and after each zero-initialized injection. The artifact contains module paths, shapes, rank assignments and the runtime count checks.

Verification run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52456122639

**Boundary:** full-model module replacement and zero-init equivalence are now verified. No optimizer step, gradient update, real audio inference, WER/CER comparison, or adapter quality benefit has been measured. The current follow-up is verifying the separately labelled DAMA-inspired U schedule under the same conditions.


## Full-model verification of both matched schedules

A second full-model workflow run (52456569389) checked the uniform and DAMA-inspired U schedules on separate loads of the same pinned OmniASR checkpoint. Both SumRA and LoRA were injected across the complete selected target-module sets; the model's CTC head, subsampling projection and all non-adapter parameters remained frozen.

| Schedule | Method | Wrapped projections | Trainable parameters | Share of full model | Max logit difference at zero init |
|---|---|---:|---:|---:|---:|
| Uniform (layers 0–10, 13–23) | SumRA-16 | 132 | 3,244,032 | 0.9952% | 0.0 |
| Uniform (layers 0–10, 13–23) | LoRA-8 | 132 | 3,244,032 | 0.9952% | 0.0 |
| U-shaped (outer 19 layers rank 16; middle 5 rank 8) | SumRA | 144 | 3,170,304 | 0.9725% | 0.0 |
| U-shaped (outer 19 layers rank 8; middle 5 rank 4) | LoRA | 144 | 3,170,304 | 0.9725% | 0.0 |

Both matched schedules passed live module-shape checks and exact runtime trainable-parameter accounting. SumRA's full injection completed in 28.14 seconds for the uniform schedule and 30.81 seconds for the U schedule on the standard CPU runner; LoRA wrapping took about 0.02 seconds for either. These times measure initialization/injection only, not training or inference latency.

The full-model forward comparison used a deterministic synthetic 3-second waveform fixture. With zero-initialized trainable factors, both methods produced bit-identical logits to the unwrapped frozen base model for both schedules. The artifact also verifies there were no unexpected trainable tensors.

Verification run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52456569389
Research matrix now records both full-model injection results; protocol validator and tests pass at [run 118](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52457033790).

**Boundary:** neither schedule has been trained. No optimizer updates, real-audio adaptation, WER/CER gain, Edge compression result or spontaneous-speech improvement is claimed. The U schedule is DAMA-inspired on OmniASR; it is not a paper-faithful reproduction of DAMA's Whisper-large-v2 setup.
