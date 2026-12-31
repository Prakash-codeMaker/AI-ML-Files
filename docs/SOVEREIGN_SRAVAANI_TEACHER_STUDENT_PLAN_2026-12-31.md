# SOVEREIGN SraVaani teacher → compact student plan
**Date:** 31 December 2026  
**Branch:** `sovereign-sravaani-student-track-2026-12-31`  
**Status:** research plan and benchmark contract; no SraVaani checkpoint downloaded, no fine-tuning run launched, no provider API audio uploaded, and no paid compute used.

## Decision

Use SraVaani as the next high-accuracy teacher candidate, not as the final CPU release model. Retain the already validated upstream TinyASR INT4 runtime as the deployable baseline while the SOVEREIGN adaptation/export mismatch is debugged. A 430M-parameter SraVaani checkpoint is not, by itself, the compact/fast endpoint we are trying to build; it is a promising teacher and fine-tuning base.

SraVaani is **not itself the fast compact endpoint**: the official page lists about 430M parameters and roughly 900 MB FP16. The reason to investigate it is as a high-accuracy teacher. The compact student remains the product target. The existing Micro-v0 design has a 20 MiB package-size goal, but that remains a target, not a measured achievement; the accepted student must meet accuracy, quantization and native CPU latency gates before the size target matters.

The intended path is:

1. Secure lawful model/checkpoint access and prepare a reproducible four-language gold dataset.
2. Benchmark the untouched teacher and current baselines on exactly the same DEV audio.
3. Fine-tune SraVaani conservatively on gold-only speech as an ablation, keeping its encoder frozen initially.
4. Use qualified SraVaani hypotheses as one sequence-level teacher for a separate compact student. Keep gold-only student training as a control.
5. Evaluate every candidate through the official native runtime before selection or export. Do not use the current Python-only TDT improvement as a promotion result.

## Verified teacher facts and access

The Project Vaani model page describes SraVaani 1.0 as a roughly 430M-parameter FastConformer with a hybrid TDT–CTC decoder, about 900 MB in FP16, 65 supported Indian languages/dialects and MIT model licensing. The project reports 31,255 hours of pretraining speech, an 11-million audio–image alignment stage and approximately 31,270 hours of supervised fine-tuning. Its published FLEURS WER entries are Assamese 18.8, Bengali 15.2, Hindi 10.9 and Odia 20.3. These are project-published numbers across that project's evaluation protocol; do not compare them directly with SOVEREIGN numbers from a different sample/normalizer/runtime.

Official references:
- Project Vaani SraVaani model page: https://vaani.iisc.ac.in/models/sravaani
- Model repository: https://huggingface.co/ARTPARK-IISc/SraVaani-1.0
- Fine-tuning helper repository: https://github.com/ARTPARK-Speech-Models/SraVaani
- Model paper listed by the model card: https://arxiv.org/abs/2608.08235

The current Project Vaani page's scheduled-language table reports these per-language values (WER %, lower is better):

| Language | FLEURS WER | Average across the listed evaluation sets |
|---|---:|---:|
| Hindi | 10.9 | 12.4 |
| Assamese | 18.8 | 19.4 |
| Bengali | 15.2 | 19.8 |
| Odia | 20.3 | 25.7 |

These are SraVaani's published model-card results, not matched SOVEREIGN measurements. The particularly higher Odia average is a signal to preserve per-language gates and not rely on the aggregate. The page says a dash means a language is absent from that benchmark; it lists FLEURS and the other sets separately.

**Access is a real blocker, not a code issue.** The Hugging Face model repository requires the user to accept its access conditions while signed in. The Vaani audio dataset, Vaani transcription subset and Vaani-Benchmark dataset are also gated on Hugging Face; their dataset metadata declares CC-BY-4.0. The fine-tuning helper README additionally points to a roughly 1.7 GB NeMo checkpoint on Google Drive and a separate access-request form. Current connector inspection confirms the account is authenticated but the checkpoint repository remains gated. Do not scrape the gate, borrow credentials, or substitute an unverified mirror.

The model card offers an ONNX export link, but it points to a Google Drive asset; the released model is not shown as an openly downloadable ONNX artifact in the gated HF repo. Treat that export as access-controlled until its files and licence are actually obtained.

## Fine-tuning recipe: reconcile README and code

The public ARTPARK-Speech-Models/SraVaani helper repository currently contains a NeMo/PyTorch Lightning `finetune.py`. Its actual code defaults differ from the prose in that repository's README. The script values, not the stale README prose, are the executable contract observed during this inspection:

| Setting | Current `finetune.py` value |
|---|---:|
| Model class | `EncDecHybridRNNTCTCBPEModel` |
| Encoder | Frozen |
| Batch size | 4 |
| Gradient accumulation | 8 (effective batch 32) |
| Epochs | 2 |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 1e-3 |
| Scheduler | CosineAnnealing |
| Warmup | 10 steps in script |
| Compute | One CUDA GPU |
| Data | Tarred FLAC/WAV, 16 kHz mono, paired JSON manifests |

The README describes 30 epochs, batch size 8 and accumulation 4; this does not match the checked-in script's current constants. Resolve this discrepancy explicitly before any run. The helper README recommends at least 16 GB VRAM for its usual batch settings. The separate resume script is for a raw full-training-state checkpoint and requires optimizer/scheduler/parameter-group compatibility; do not use it as a generic fine-tuning recipe.

First experiment should use the frozen encoder and a gold-only small run with a pinned checkpoint, data manifest, script revision and environment. Only unfreeze the final encoder blocks in a separate experiment after the frozen-head control passes. Do not perform a 30-epoch run on a tiny pilot sample.

## Student design

### Keep model-family boundaries intact

The current TinyASR family split is material: Assamese/Bengali/Odia use the Zapformer pack while Hindi uses a separate Zipformer checkpoint. Do not copy Hindi Zipformer tensors into a Zapformer student or claim one shared checkpoint without a compatible architecture/tokenizer. For the first SOVEREIGN release target, a small router with two compact model families is safer than forcing a cross-family weight merge:

- Zapformer/TDT student route: Assamese, Bengali and Odia.
- Zipformer student route: Hindi.

A single four-language student architecture can be considered later, but it needs its own tokenizer, training recipe and checkpoint from scratch. It is not a weight-conversion exercise.

### Teacher labels

Start with sequence-level distillation only. The SraVaani model and TinyASR student use different tokenizers, so do not attempt direct token-logit KL across their vocabularies without a formally aligned shared token space. Preserve each teacher hypothesis locally, calibrate agreement thresholds on a gold-only TRAIN calibration partition, and accept pseudo targets only when the predeclared agreement policy is met. Agreement is a noise filter, not ground truth.

Run these controls separately:
- Gold-only student training.
- Gold plus 10% accepted pseudo examples.
- Gold plus 30% accepted pseudo examples.
- Gold plus 50% accepted pseudo examples.

Keep the same optimizer schedule, data mix, seed and training budget for comparisons. Hindi pseudo labels from TinyASR remain disabled until a Hindi-specific contextual DEV test qualifies them; SraVaani can be independently evaluated as a Hindi teacher. Keep human gold in every training condition.

All pseudo-labelling must read TRAIN only. DEV is for model/threshold selection and never enters training manifests. Publisher TEST and previously exposed test hashes remain permanently excluded.

### Preparing a private NeMo fine-tuning bundle

The new `experiments/pack_sravaani_nemo_data.py` converts local gold-only manifests into the exact tar + JSON manifest pair expected by the helper repository. It enforces the four target language codes, immutable dataset revisions, CC/licence provenance, SHA-256 audio integrity, mono 16 kHz PCM16 WAV, and zero speaker/audio-hash overlap between TRAIN and validation. It refuses pseudo-labelled rows in this first bundle. Its summary contains only aggregate counts, hours and provenance; the tarred audio and text manifests remain private.

Create two local JSONL files, one with `split="train"` and one with `split="validation"`. Each row must contain `audio_path` (relative to the audio root), `audio_sha256`, `speaker_hmac` (64-hex HMAC, never a raw speaker ID), `language` (`as`, `bn`, `hi`, `or`), `split`, human-gold `text`, `duration_seconds`, `dataset_id`, immutable `dataset_revision`, `license`, `license_source`, and `label_type="gold"`. Do not reuse the TinyASR training target if it contains TinyASR's appended EOU marker; create a separate SraVaani/NeMo gold text field.

Example local command (the manifests/audio paths are private and must not be committed):

```bash
python experiments/pack_sravaani_nemo_data.py \
  --train-manifest /private/asr/train.jsonl \
  --validation-manifest /private/asr/validation.jsonl \
  --audio-root /private/asr/audio \
  --output-dir /private/asr/sravaani-nemo-data
```

The output has `train/shard_0000.tar`, `train/shard_0000.json`, `validation/shard_0000.tar`, `validation/shard_0000.json` and an aggregate-only `summary.json`. It does not start training or transfer data anywhere. Copy the private folder into the SraVaani helper's `data/` directory only on the machine/session where the gated checkpoint is lawfully available.

## Competitive benchmark: actual overlap matters

| System | Relevant public specification | Coverage against the four target languages |
|---|---|---|
| SraVaani 1.0 | 430M FastConformer, hybrid TDT–CTC, project reports FLEURS WER: as 18.8, bn 15.2, hi 10.9, or 20.3 | All four |
| Sarvam Saaras v4 | Current official API model ID `saaras:v4`; five output modes, 22 Indian languages + English, auto language identification, 8 kHz telephony support, REST/batch/realtime | All four |
| Gnani Prisma v3.0 | Official launch reports 16.9% macro WER on Vistaar across nine Indian languages; current API docs enumerate the ten total speech languages (nine Indian + English); telephony/code-mix focus; 8 kHz input | Hindi and Bengali overlap; not Assamese or Odia |
| TinyASR INT4 | Current validated native CPU package; small on-device model family | All four via separate packs/routes |
| IndicConformer/Pravega | Existing in-repo CPU baselines | Use only where exact pack, language coverage and same audio are confirmed |

The Sarvam and Gnani figures are provider-reported on their own benchmarks, not independent matched results. Gnani's published target-language list does not include Assamese or Odia; do not present a four-language Gnani score. Use a two-language direct comparison for Hindi/Bengali, and Sarvam/SraVaani/TinyASR for all four.

Official provider references:
- [SraVaani model specification, benchmark table and gated-access notice](https://vaani.iisc.ac.in/models/sravaani)
- [Sarvam Saaras v4 model/API and 23-language coverage](https://docs.sarvam.ai/api/api-guides-tutorials/models/saaras)
- [Gnani Prisma v3.0 API language list](https://docs.gnani.ai/resources/indian-languages)
- Saaras v4 API documentation: https://docs.sarvam.ai/api/api-guides-tutorials/models/saaras
- Prisma v3.0 launch and Vistaar result: https://www.gnani.ai/press-releases/gnani-ai-launches-prisma-v3-0-speech-to-text-model
- Prisma v3.0 API product page: https://www.gnani.ai/resources/prisma-v3

## Matched evaluation contract

Use the new `experiments/compare_asr_systems.py` harness for local, aggregate-only comparisons. It expects one local DEV JSONL row per clip with a shared audio hash, HMAC speaker key, language, domain, human reference and a hypothesis from every system. It rejects TEST rows, incomplete system coverage, duplicate audio, and non-paired clip identities. It computes native-script WER/CER and paired, language-stratified speaker-cluster bootstrap intervals. It never writes references or hypotheses into the aggregate report.

Required slices:
- Read speech: FLEURS and a fresh natural-speech read DEV.
- Spontaneous/conversational speech: speaker-disjoint IndicVoices DEV.
- Telephony: native 8 kHz and transcoded 16 kHz views of the same underlying source where appropriate.
- Code-switching: native-script word-by-word references and a separate code-switch score.
- Noise/channel: separate noisy and clean conditions with paired original recordings.

Run `transcribe`/clean native-script mode first. Do not give one provider keyterms, previous context, language hints or a text-normalization advantage that the other systems do not receive. Run a separate feature ablation for keyterm prompting, language identification and output modes. Pin the exact endpoint generation (`saaras:v4`, `Prisma v3.0`), API options, timestamp, region and response metadata.

Report per-language, per-domain, macro and micro WER/CER; paired speaker-cluster 95% intervals; language-ID accuracy; blank/no-speech false accepts; P50/P95 latency; real-time factor; RAM; model/package size; CPU thread count; and API cost per audio minute. Use at least 2,000 paired speaker-cluster bootstrap replicates for DEV. Keep the final speaker-disjoint set locked until the candidate is frozen.

External API calls require a usable key and transmit audio to the provider; they may be billed. No Sarvam/Gnani requests have been made, no audio has been uploaded to either provider, and no paid inference is authorized by this branch. Use public licensed DEV audio only after the owner explicitly chooses to enable those comparisons.

## Current SOVEREIGN blocker and stop conditions

The 64-update TinyASR adaptation produced a favourable result under the Python TDT DEV decoder, but the same selected `model_avg` checkpoint exported to native INT8/INT4 packs produced catastrophic native C API WER on the same 90 FLEURS DEV clips, including with greedy beam 1. The pretrained exports reproduced their baseline. This means the candidate is rejected; do not promote it, route traffic to it, or resume its training until the decoder/export mismatch is understood.

The immediate debugging order is:
1. Compare the exact `model_avg` tensor hashes and tokenizer IDs used by the Python evaluator and exporter.
2. Decode identical waveform bytes through Python and native runtime, logging only private local intermediate tensor/token diagnostics.
3. Verify native script-specific token masks, language IDs, EOU handling and TDT duration semantics.
4. Re-run the official runtime benchmark before modifying weights.
5. Only after parity passes, restart gold-only fine-tuning from untouched pretrained weights with a smaller learning-rate scale and a speaker-diverse data mix.

No student checkpoint is promotion-eligible until the native runtime, fresh speaker-disjoint four-language DEV and locked final gates pass. Never claim superiority over Saaras or Prisma from different datasets or the current Python-only result.
