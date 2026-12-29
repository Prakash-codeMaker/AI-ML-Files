# SOVEREIGN — official IndicConformer 600M checkpoint inspection

**Date:** 29 December 2026  
**Scope:** NeMo archive metadata inspection only. No tensors were loaded, no audio was read, no inference ran, and no training ran.

## Source

- Official AI4Bharat model repository: https://github.com/AI4Bharat/IndicConformerASR
- Direct public checkpoint URL: https://objectstore.e2enetworks.net/indicconformer/models/indicconformer_stt_multi_hybrid_rnnt_600m.nemo
- Upstream fine-tuning repository: https://github.com/AI4Bharat/indicConformer-finetuning
- Upstream code revision inspected: 71e782a6baef6b1e63b7f617687b645984877ac3 (MIT).

## Checkpoint integrity

The checkpoint was downloaded to ephemeral GitHub Actions runner storage by bounded, metadata-only workflow run [52555949724](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52555949724). The successful run used a hard 8 GiB streaming download cap, ran synthetic archive tests, verified the public endpoint, then inspected only the YAML config/member inventory and SHA-256. Its metadata-only artifact is [18159456777](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52555949724).

| Property | Observed value |
|---|---|
| File | indicconformer_600m.nemo |
| File size | 2,519,951,360 bytes |
| SHA-256 | 5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426 |
| NeMo archive regular-file members | 68 |
| Model config member | ./model_config.yaml |
| Weight member | ./model_weights.ckpt (2,514,188,111 bytes) |

## Embedded model configuration

| Property | Observed value |
|---|---|
| NeMo class | nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models.EncDecHybridRNNTCTCBPEModel |
| Encoder | nemo.collections.asr.modules.ConformerEncoder |
| Encoder depth | 24 layers |
| Encoder dimension | 1024 |
| Subsampling | dw_striding |
| Main decoder | nemo.collections.asr.modules.RNNTDecoder |
| Multilingual decoder | multisoftmax: true |
| Joint | nemo.collections.asr.modules.RNNTJoint, multilingual |
| Auxiliary CTC | nemo.collections.asr.modules.ConvASRDecoder |
| Auxiliary CTC loss weight | 0.3 |
| Tokenizer | multilingual |
| Language keys | as, bn, brx, doi, kok, gu, hi, kn, ks, mai, ml, mr, mni, ne, or, pa, sa, sat, sd, ta, te, ur |

The 22 embedded language keys match the 22 scheduled Indian languages. This is a genuinely multilingual hybrid CTC/RNNT recogniser, not merely an encoder-only self-supervised model.

## Training compatibility assessment

The pinned AI4Bharat NeMo fork at `8dce88cf8e94963e2033c3137f7b9993b51db88a` contains the same multilingual hybrid model class and language/tokenizer configuration as the official 600M checkpoint. The official checkpoint has now passed an actual restore and synthetic forward smoke under the pinned environment.

### Restore and RNNT/CTC forward — passed

- Workflow: [52579206741](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52579206741)
- Aggregate-only artifact: [18169703413](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52579206741/artifacts/18169703413)
- Source commit: `35eb2fb5335c3e5540ed69bc02b1d99c58e3a897`
- Checkpoint SHA-256: `5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426`
- Environment: Python 3.10.22, NeMo 1.23.0rc0, PyTorch 2.2.2+cpu.
- Actual parameter count: **628,382,359**.
- All **22** multilingual tokenizer routes were loaded.
- Restore time: **18.601 seconds**; two-second synthetic forward: **0.383 seconds**.
- Peak process RSS: **5,689.7 MB**.
- Conformer encoder output: `[1, 1024, 26]`.
- RNNT joint logits: `[1, 26, 4, 257]`, all finite.
- CTC logits: `[1, 26, 257]`, all finite.
- The smoke temporarily selected the non-fused inference joint path and verified the original `_fuse_loss_wer` setting was restored afterward.

The workflow accessed no dataset, real audio or publisher TEST row. It created no transcript and performed **no optimizer step or model training**. It validates checkpoint restore plus both inference heads, not fine-tuning compatibility or recognition quality.

## Remaining training gates

1. Finish the strict FLEURS14 TRAIN/DEV materialization and current manifest-guard CI. Publisher TEST remains excluded; the historical exposure ledger is hash-only.
2. Execute the prepared bounded FLEURS14 notebook on an available no-cost Kaggle T4x2 slot. The notebook is capped at 100 optimizer updates, freezes the encoder, uses one GPU, and writes a candidate only; no paid compute or external API is used.
3. Verify the saved checkpoint and numerical training summary. Then compare frozen base versus adapted candidate on the exact same DEV recordings and per-language metrics before deciding whether to scale.
4. Only after the smoke is reproducible should we request or approve more compute/data access. A 14-language read-speech pilot cannot establish all-22 or conversational superiority.

**Current status:** official 600M restore and synthetic RNNT/CTC forward passed; actual training has not started.