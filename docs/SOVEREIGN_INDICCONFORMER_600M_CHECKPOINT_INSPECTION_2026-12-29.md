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

The upstream AI4Bharat training source at the pinned revision:

- Defines a 600M multilingual hybrid FastConformer RNNT+CTC training configuration.
- Uses the same EncDecHybridRNNTCTCBPEModel model class.
- Provides a training entry point that constructs the hybrid model, calls NeMo's pretrained-checkpoint initialization path, then invokes Lightning training.
- Supplies multilingual 22-language tokenizer and language-key configs.

**Assessment:** the official checkpoint's embedded class/configuration is consistent with the upstream hybrid training framework. This is strong compatibility evidence, but it is not proof that the checkpoint restores successfully under the exact pinned training environment. The latest bounded inspection [run 52555949724](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52555949724) completed successfully and uploaded metadata artifact **18159456777**. The report confirms 22 per-language BPE entries and matching language keys, but does not load weights or perform inference.

## Next compatibility gate

1. Pin the NeMo/PyTorch/CUDA dependency matrix from the upstream recipe and validate it in a clean GPU-capable environment.
2. Attempt EncDecHybridRNNTCTCBPEModel.restore_from(..., map_location='cpu') or the exact supported initialization path; confirm tokenizer files and all 22 language mappings resolve.
3. Run a single synthetic forward/loss batch with synthetic tensors only, then verify finite RNNT and CTC losses and gradients. Do not use any test benchmark audio.
4. Load a rights-cleared TRAIN sample only after dataset terms and provenance are verified.
5. Run a bounded smoke fine-tune on GPU with a logged cost ceiling; compare against the frozen checkpoint on the same speaker-disjoint DEV partition.
6. Run at least three matched seeds before scaling.

No model training is claimed. The 600M checkpoint is now a verified archive/config candidate, not yet a verified runnable training environment or a SOVEREIGN model improvement.
## Actual NeMo restore and encoder/prediction smoke — partial pass

Workflow [52559564993](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52559564993) used the pinned AI4Bharat NeMo fork and CPU PyTorch 2.2.2. The official checkpoint restored successfully as `EncDecHybridRNNTCTCBPEModel`; the runtime constructed all **22 tokenizer/language routes**, encoded a synthetic two-second zero waveform through the Conformer encoder, tokenized a synthetic Hindi target, and ran the RNNT prediction network.

The smoke then failed in the harness when calling the joint with the checkpoint's configured fused loss/WER mode but without the transcript-length/loss inputs that mode requires. This is an invocation-mode error, not a checkpoint restore, shape or weight-loading error. The CTC head and ordinary joint logits were not yet reached/verified in that attempt. No dataset audio or model training was used.

A corrected rerun ([workflow 52561403954](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52561403954)) temporarily switches only the in-memory joint module to NeMo's documented non-fused inference path for the synthetic logits smoke and restores the original fused-mode flag in a `finally` block. The model checkpoint/config on disk is unchanged. This rerun is currently queued.