# SOVEREIGN — feasible 22-language foundation and data programme

**Date:** 29 December 2026  
**Status:** foundation/data execution plan; a separate 37.8M Whisper-Tiny CPU smoke-training pilot has completed, but no 22-language foundation-model fine-tuning or multi-teacher S0/S1/S2 student ablation has launched  
**Main branch:** unchanged; all work remains on the isolated frontier branch

## Executive decision

Do not train a 600M–1.2B model from scratch. The best feasible path is to begin from the official AI4Bharat IndicConformer 600M multilingual hybrid CTC/RNNT NeMo checkpoint, verify its exact model/config assets, and fine-tune controlled candidate variants. Keep the MahaDhwani 120M self-supervised encoder as a separate transfer-learning candidate: it produces acoustic embeddings, not transcripts, and its weights must not be assumed plug-compatible with the 600M recognizer.

The first genuinely trainable candidate is therefore the public 600M NeMo hybrid model, subject to verifying the exact artifact hash, model class, tokenizer, decoder heads, configuration and MIT attribution. Its official repository publishes a 600M multilingual hybrid checkpoint and instructions to load/train/fine-tune with AI4Bharat NeMo:
- https://github.com/AI4Bharat/IndicConformerASR
- https://ai4bharat.iitm.ac.in/areas/model/ASR/IndicConformer/

A CPU-only prototype is not a substitute for a proper GPU fine-tuning run. Do not start a large job until the execution environment can complete it reliably and its cost is known.

## Foundation candidates

### Candidate A — official IndicConformer 600M hybrid

- Official AI4Bharat NeMo `.nemo` checkpoint, multilingual hybrid CTC/RNNT.
- Published 22 scheduled-language coverage.
- Repository code/documentation uses the MIT license; retain attribution and validate the exact checkpoint artifact and any included third-party assets.
- Download URL from the official repository README: `https://objectstore.e2enetworks.net/indicconformer/models/indicconformer_stt_multi_hybrid_rnnt_600m.nemo`.
- Before training: compute SHA-256; inspect NeMo model class, number of parameters, tokenizer and decoder vocabulary, supported language IDs, preprocessing, train/validation config, and checkpoint provenance.
- Baseline the unchanged checkpoint before any fine-tuning.

### Candidate B — MahaDhwani self-supervised Conformer encoder

- HF model: `ai4bharat/MahaDhwani_pretrained_conformer`.
- Published model card: MIT; self-supervised encoder trained on MahaDhwani audio from all 22 scheduled languages.
- Published size: 120M parameters, 17 Conformer blocks, 512-dimensional model.
- Output is encoder embeddings, not speech transcripts.
- It may be useful for low-resource acoustic transfer, but it is not a drop-in ASR model. Inspect layer names/shapes and implement a controlled transfer path before using it. Do not copy weights into the 600M model just because both use Conformer blocks.

Model card: https://huggingface.co/ai4bharat/MahaDhwani_pretrained_conformer  
MahaDhwani corpus/project: https://github.com/AI4Bharat/MahaDhwani

## Training data: lawful, feasible tiers

### Tier 1 — Shrutilipi full public copy (auxiliary only)

Dataset: `skesiraju/Shrutilipi`  
Card: https://huggingface.co/datasets/skesiraju/Shrutilipi  
Declared license: CC BY 4.0  
Current published scope: eight languages — Bengali, Hindi, Kannada, Malayalam, Marathi, Odia, Tamil, Telugu; around 5.03M rows and 983 GB; one publisher `train` split.

Important limits:
- The corpus consists of automatically mined/aligned All India Radio broadcast/news audio, not natural conversational speech.
- The card warns that some audio samples are empty and transcripts are not all perfectly accurate.
- It exposes alignment quality `score` from 0–100 and recommends filtering at `score >= 85`.
- It has no publisher DEV or TEST split and no speaker IDs.
- `utterance_id` follows a source pattern like `bengali_Regional-Silchar-Bengali-0735-201873103357_sent_1`; group utterances by the stable prefix before the final `_sent_<n>` suffix to avoid splitting one source recording across internal splits.
- A source-recording split is **not** speaker-disjoint. Do not fabricate speaker IDs or call it a speaker-safe benchmark.
- The public card's CC BY 4.0 declaration must be preserved, but because audio/text were mined from broadcasts, verify underlying rights and the intended scope of use before redistribution or commercial deployment. Never claim the dataset has no rights risk simply because a card displays CC BY 4.0.

Usage guidance: https://huggingface.co/datasets/skesiraju/Shrutilipi/blob/main/README.md

Recommended use:
1. Resolve and record the current immutable dataset commit using the Hub API at staging time; then load every config at that exact SHA.
2. Stream, do not clone/download the full 983 GB repository.
3. Start with a bounded data-quality pilot: score threshold >=85, inspect empty/corrupt audio, script validity, duration, duplicate hashes and transcript distributions.
4. Split by source-recording group using a stable seed (80/10/10 TRAIN/DEV/internal-heldout), not by individual sentence.
5. Cap segments per recording; balance all eight languages during training.
6. Keep source, score, dataset SHA, row ID, recording-group hash, audio SHA, text normalization and preprocessing version in a private manifest.
7. Never use the public Indic DiarBench test, FLEURS evaluation rows, IndicContextEval rows or the existing eQOURSE pilot as training/pseudo-label data.
8. Treat this as broadcast-domain auxiliary supervision. It cannot substantiate conversational or all-22 claims.

### Tier 2 — natural/spontaneous speech (priority access target)

IndicVoices is the desired central source: the published card describes approximately 23.7K hours across 22 languages, 51K speakers and 400+ districts, with 11.2K hours transcribed. It is gated. No gate acceptance or download is performed by this programme until the account holder has reviewed the conditions.

https://huggingface.co/datasets/ai4bharat/IndicVoices

Vaani is another important target: its card describes 31,278 hours of spontaneous, image-prompted speech by 156K speakers across 105 languages and 2,122 transcribed hours. The data and transcription parts are gated. It must not be accessed by bypassing the gate.

https://huggingface.co/datasets/ARTPARK-IISc/Vaani  
https://huggingface.co/datasets/ARTPARK-IISc/Vaani-transcription-part

Kathbath and official `ai4bharat/Shrutilipi` are also gated. Nirantar's rights could not be verified from the inspected public repository. Do not use these sources until their terms are resolved.

### Additional Hugging Face corpus audit (29 December 2026)

A current Hub metadata check found two further CC BY 4.0 datasets that are **not currently usable without account-holder review**:

- `ai4bharat/Rasa`: the Hub marks it gated and tags it for text-to-speech rather than ASR. Its current language metadata lists 13 Indic codes. It may contain paired speech/text useful for a future separately labelled expressive-speech robustness track, but it is not a substitute for natural, spontaneous ASR training data and must not be downloaded until its access conditions are reviewed. [Dataset card](https://huggingface.co/datasets/ai4bharat/Rasa).
- `ai4bharat/indicvoices_r`: the Hub marks it gated and tags it as a TTS corpus. Its summary describes 1,704 hours and 10,496 speakers across 22 languages, while the current repository metadata advertises a narrower 15-language list. Treat exact coverage, configs and row-level provenance as unresolved until the account holder reviews the gate and the dataset structure is inspected. It is derived from an ASR dataset but is not automatically equivalent to the original transcribed ASR corpus. [Dataset card](https://huggingface.co/datasets/ai4bharat/indicvoices_r).

Mozilla Common Voice is no longer a direct public-download fallback: as of Common Voice 23.0, official downloads are exclusively through Mozilla Data Collective. The language datasets are CC0, but the account holder must review and agree to the current Data Collective conditions before staging. [Official dataset access documentation](https://common-voice.github.io/common-voice-docs/en/datasets/).

### 22-language aggregate corpus candidate — rejected pending source-level rights audit

The public `sorika-labs/All-in-One-Speech` card advertises 88,000 utterances, 23 language splits (22 Indic language codes plus English), 11.44 GB Parquet storage and a CC BY 4.0 aggregate tag. It is **not** a clean "open data" shortcut:

- Its published source breakdown explicitly includes gated `ai4bharat/Rasa` and gated `ai4bharat/Mann-ki-Baat`.
- It also includes `ai4bharat/Rural_Women_ASR_v2`, whose upstream Hub card does not specify a license.
- Its own card states that the rows come from upstream `train` splits and that there is no train/validation split; a held-out split must be created before training or benchmarking.
- It is a mixed-domain aggregate: broadcast/news, TTS-related source material, rural-women speech, and English LibriSpeech. The source field must be preserved and scored separately; a simple pooled metric would obscure these domain differences.
- Therefore, the aggregate CC BY tag does **not** clear the source-level restrictions or missing license. Do not stage, train on or redistribute it until written rights/permission for every gated or unspecified upstream source are verified and a provenance manifest is available.

Sources: [All-in-One-Speech card and source breakdown](https://huggingface.co/datasets/sorika-labs/All-in-One-Speech), [Rasa](https://huggingface.co/datasets/ai4bharat/Rasa), [Mann-ki-Baat](https://huggingface.co/datasets/ai4bharat/Mann-ki-Baat), [Rural Women ASR v2](https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2).

**Current no-gate data decision:** there is no presently verified, source-clean, 22-language natural-speech training corpus in the inspected sources. The full public `skesiraju/Shrutilipi` release is only an eight-language broadcast/news auxiliary candidate; its unfiltered release contains empty audio and imperfect alignments, so any trial must be bounded, score-filtered, source-recording-grouped and rights-reviewed. It cannot be the primary conversational dataset or support a 22-language claim. No Rasa, IndicVoices, IndicVoices-R, Vaani, Kathbath, Mann-ki-Baat, Rural Women ASR v2, Sorika All-in-One or Common Voice Data Collective content has been downloaded or accessed by this project.

### Public FLEURS14 materialization smoke — passed (29 December 2026)

The pinned `google/fleurs` TRAIN-only materializer has passed its first end-to-end staging smoke in [Actions run 52557948357](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52557948357):

- 14 allowlisted language configs mapped to the matching NeMo multilingual tokenizer keys.
- Exactly two examples per language (28 total), 0.092216 audio hours.
- Dataset revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, CC BY 4.0.
- Publisher TEST was not accessed; only the TRAIN split was materialized.
- Audio files and manifests remained on ephemeral runner storage and were not uploaded. The job uploaded no dataset rows, transcripts, manifests or audio.

This validates the dataset decoder, 16 kHz conversion, deduplication, manifest schema and language mapping only. It is **not** a student training run, a 14-language benchmark, or a claim that FLEURS alone can support a 22-language conversational model. The next useful data stage is a bounded TRAIN/DEV materialization with a frozen exclusion list for previously exposed validation IDs/audio hashes, followed by a small CPU training smoke on a separately validated compatible student.

### FLEURS historical exposure and split policy (29 December 2026)

An earlier SOVEREIGN OmniASR baseline used **200 examples from the publisher TEST split** (50 each for Assamese, Bengali, Hindi and Odia) in [Actions run 52450495634](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52450495634). The enriched, hash-bearing metadata is preserved in [artifact 18117346362](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52453723151). This means the official FLEURS TEST split is **not an untouched final evaluation set** for those four languages. Do not use it for further selection, tuning, promotion or final claims. The workflow remains hard-coded to allow only publisher TRAIN and VALIDATION; it does not load TEST.

A hash-only exposure builder now collects the historical validation artifacts, the old 30-clip Odia seeded-reservoir sample, and the four first-row CLI integration clips. It records both source-file SHA-256 and legacy 16-kHz mono float32 waveform SHA-256 because older pilots and newer benchmark runners used different hash definitions. The materializer compares both representations, excludes prior validation exposure from both new TRAIN and DEV materialization, separately blocks publisher-TEST source hashes, and asserts that the resulting TRAIN and DEV source hashes are disjoint. The ledger is generated on the ephemeral workflow runner from metric artifacts; it contains hashes and provenance only, never audio, transcripts or speaker metadata.

The stricter, hash-audited workflow is [Actions run 52562126212](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52562126212) (queued when this note was prepared). The preceding 28-example TRAIN-only smoke passed in [run 52557948357](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52557948357), but it preceded this complete exclusion-ledger enforcement and should be treated as a decoder/materializer smoke only.

For final evaluation, freeze a different licensed corpus with verified speaker IDs and source-recording provenance, create speaker-disjoint DEV/TEST before training, and keep all FLEURS TEST rows sealed from new experiments. FLEURS read-speech results can remain a historical/DEV comparator; they cannot support a clean final generalisation claim.

## Evaluation system

The sources serve different jobs and must remain independent:

| Dataset | SOVEREIGN role | Limitation |
|---|---|---|
| FLEURS | controlled read-speech regression | no reliable speaker IDs in current sample |
| IndicContextEval | speaker/attribute/code-mixing evaluation (8-language dataset; current run 3 languages) | do not train/tune on it |
| Indic DiarBench | locked all-22 natural multi-speaker final breadth test | public test; not secret/uncontaminated, not train/dev |
| Shrutilipi internal source-group DEV | tune broadcast/news specialist only | not speaker-disjoint |
| eQOURSE current 41-clip pilot | exploratory diagnosis | one conversation per language; never use for tuning |

Indic DiarBench protocol and contract:
- `docs/SOVEREIGN_INDIC_DIARBENCH_LOCKED_TEST_PLAN_2026-12-29.md`
- `experiments/indic_diarbench_contract.py`
- `experiments/test_indic_diarbench_contract.py`

## First training ablations after data and hardware gates

Use the same audio manifest, model initialization, tokenizer, preprocessing, update budget and random seeds.

| Arm | Method | Question |
|---|---|---|
| S0 | frozen 600M checkpoint | how strong is the untouched foundation? |
| S1 | head/decoder-only adaptation | can output calibration improve without changing acoustic features? |
| S2 | partial encoder unfreeze + low LR | can acoustic adaptation improve news/register coverage while preserving languages? |
| S3 | full supervised fine-tuning, low LR | does the larger trainable capacity help? |
| S4 | parameter-efficient adapters on selected layers | can we improve efficiency and avoid catastrophic forgetting? |
| S5 | multi-teacher sequence distillation | only after teachers are calibrated on independent DEV; compare with supervised-only |

Start with a small reproducible pilot and three seeds before any large run. Track macro and per-language WER/CER, worst-language loss, insertion/deletion/substitution, native-script fidelity, domain slice, model size, peak memory and latency.

Because Tier 1 contains only eight broadcast-news languages, any model trained only on it must be labelled an eight-language broadcast-specialist experiment. Keep the untouched 22-language base model available; do not replace the global model or claim 22-language generalisation.

## Compute and promotion gates

Current connected research environment has CPU-based GitHub Actions and a Hugging Face account with no active Jobs. No verified free GPU quota or credit is available. Do not launch paid Jobs, cloud GPU, API comparisons or large downloads without knowing the cost and obtaining explicit authorization.

Before first 600M training:
1. Secure a suitable GPU environment and record the price/limit before job submission.
2. Download official checkpoint to a private working store; verify checksum and model config.
3. Build and validate a bounded audio subset and split manifest.
4. Run baseline inference on the same internal DEV rows.
5. Run a short smoke training and verify gradients, finite loss, checkpoint save/reload and DEV transcription.
6. Compare S0–S4 using the same sample/compute budget.
7. Stop if language regressions or catastrophic forgetting exceed predeclared thresholds.

No model training is claimed by this plan. The current measurable evidence is limited to frozen-model benchmarks. A model is promoted only after independent, matched evaluation supports the gain.


## Upstream fine-tuning recipe audit (29 December 2026)

I inspected the public AI4Bharat training repository at immutable Git commit `71e782a6baef6b1e63b7f617687b645984877ac3`:
- Repository: https://github.com/AI4Bharat/indicConformer-finetuning
- License: MIT.
- `nemo/training/configs/600M_fastconformer_multilingual.yaml` defines a multilingual hybrid RNNT+CTC model with a 24-layer, 1024-dimensional Conformer encoder, RNNT decoder, auxiliary CTC decoder (default CTC loss weight 0.3), multilingual joint, and per-language multisoftmax support.
- `nemo/training/train_hms.py` constructs `EncDecHybridRNNTCTCBPEModel`, invokes NeMo's pretrained-checkpoint initialization path, and calls Lightning `trainer.fit`.
- `model/tokenizer/in22.yaml` and `model/joint/language_keys/in22.yaml` enumerate the 22 scheduled-language codes.

Important distinction: the README's demonstrated command fine-tunes a 1B Parakeet model, not the official IndicConformer 600M checkpoint. The existence of a 600M architecture config and generic NeMo initialization path is strong reusable engineering evidence, but it does **not** yet prove that the official IndicConformer 600M .nemo archive can be restored by this exact recipe. The new metadata-only workflow checks the official archive's model class, config, checkpoint files and SHA-256 before any training attempt. The official 600M checkpoint must pass a model-class/config/tokenizer compatibility smoke test before adapting this recipe.

Upstream source files inspected:
- https://github.com/AI4Bharat/indicConformer-finetuning/blob/71e782a6baef6b1e63b7f617687b645984877ac3/nemo/training/configs/600M_fastconformer_multilingual.yaml
- https://github.com/AI4Bharat/indicConformer-finetuning/blob/71e782a6baef6b1e63b7f617687b645984877ac3/nemo/training/train_hms.py
- https://github.com/AI4Bharat/indicConformer-finetuning/blob/71e782a6baef6b1e63b7f617687b645984877ac3/nemo/training/configs/model/tokenizer/in22.yaml

## Newly audited high-value data sources (29 December 2026)

### Vistaar — 10,700+ hours across 12 languages (component rights still pending)

- Project: https://github.com/AI4Bharat/vistaar (MIT repository).
- Published scope: 59 benchmark/training resources; over 10,700 hours of labelled training audio across Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Sanskrit, Tamil, Telugu and Urdu.
- Public direct bundle links in the project README: Kathbath, Kathbath Hard, Common Voice, FLEURS, IndicTTS, MUCS and GramVaani.
- The README states that Vistaar is MIT-licensed and that this licence applies to the fine-tuned models. It does **not** establish a blanket MIT grant for every audio/transcript contained in its source corpora. The underlying source datasets have their own licence and redistribution conditions.
- Decision: add Vistaar to the preferred 12-language training pool only after a component-by-component data-rights inventory, immutable bundle hashes, split provenance and duplicate audit. Do not assume that the project repository licence clears all audio.

### RESPIN-S1.0 — 10,000+ hours, nine dialect-rich languages (terms review required)

- Publisher: SPIRE Lab, IISc; dataset page: https://spiredatasets.ee.iisc.ac.in/respincorpus.
- Published scope: over 10,000 hours, 7.7M audio files, 197K sentences, approximately 18.8K speakers and 38 dialects across Bengali, Bhojpuri, Chhattisgarhi, Hindi, Kannada, Magahi, Maithili, Marathi and Telugu; Agriculture and Finance domains.
- The paper describes validated transcripts, speaker metadata and reproducible train/dev/test splits.
- The dataset site has separate terms and conditions. Its licence/permission for ML training and model redistribution was not verified from the accessible page; public download availability is not enough to clear use.
- Decision: high-priority rights and access inquiry. If terms permit training, use its published splits and preserve speaker separation; never tune on its test split.

### Nirantar — 3,240 hours of conversational speech across 22 languages (rights unresolved)

- AI4Bharat repository: https://github.com/AI4Bharat/Nirantar.
- README reports 3,240 hours of human-transcribed extempore/conversational speech, 208 districts and 22 languages, with speaker IDs and episode-level TRAIN/VALID/REPLAY manifests.
- The inspected README does not state a dataset licence or explicit permission for model training/redistribution.
- Decision: likely the most valuable conversational-data target after IndicVoices, but do not use its publicly linked audio/manifests until an explicit licence or written permission is verified.

### IndicST — 10.8K training hours, nine languages (gated/non-standard licence)

- Dataset: https://huggingface.co/datasets/krutrim-ai-labs/IndicST.
- Published scope: 10.8K training hours and 1.13K evaluation hours; Hindi, Kannada, Marathi, Tamil, Telugu, Bengali, Malayalam, English and Gujarati. Data include synthetic and automatically/manually verified examples.
- HF reports gated access and a non-standard Krutrim Community License Agreement v1.0.
- Decision: do not accept or use unless the account holder reviews the specific licence. Synthetic speech must be tagged separately and never treated as the natural-speech anchor.

### Access decisions

| Source | Potential role | Current decision |
|---|---|---|
| Public skesiraju/Shrutilipi | Eight-language broadcast/news ASR supplement; CC BY 4.0 declared | Bounded source-quality pilot; preserve attribution; source/rights review before commercial redistribution |
| Official ai4bharat/Shrutilipi | 6,400+ hours, 12 languages | Gated; account-holder review required |
| Vistaar | 10,700+ hours, 12 languages | Public bundles; source-corpus licence audit required |
| RESPIN-S1.0 | 10,000+ hours, nine languages and 38 dialects | Terms/rights review required |
| Nirantar | 3,240 hours, 22-language conversational/ex-tempore | No explicit dataset licence found in README; written permission required |
| IndicVoices | 23,700 hours, 22 languages, 11,200 transcribed | Gated; account-holder review required |
| Vaani transcriptions | 2,122 hours, 86 languages | Gated; account-holder review required |
| IndicST | 10,800 hours, nine languages | Gated; non-standard licence review required |

Priority remains: gain a legitimate 22-language natural-speech training path. Until then, train only on sources with clearly documented permitted use, keep the all-22 base checkpoint as the protected fallback, and do not claim all-22 improvement based on a 8–12-language fine-tune.
## New immediate training-data path: public FLEURS training split (14/22 languages)

The Hugging Face FLEURS dataset card and API metadata confirm that it is public, ungated and CC BY 4.0, has approximately 10 hours of supervision per language, and that TRAIN speakers differ from DEV/TEST speakers. The exact immutable dataset revision pinned by SOVEREIGN is:

- Dataset: google/fleurs
- Revision: 70bb2e84b976b7e960aa89f1c648e09c59f894dd
- Licence: CC BY 4.0
- Official dataset card: https://huggingface.co/datasets/google/fleurs
- Dataset API metadata: https://huggingface.co/api/datasets/google/fleurs

The 14 language configurations used by the materializer are:

| FLEURS config | NeMo language key | Language |
|---|---|---|
| as_in | as | Assamese |
| bn_in | bn | Bengali |
| gu_in | gu | Gujarati |
| hi_in | hi | Hindi |
| kn_in | kn | Kannada |
| ml_in | ml | Malayalam |
| mr_in | mr | Marathi |
| ne_np | ne | Nepali |
| or_in | or | Odia |
| pa_in | pa | Punjabi |
| sd_in | sd | Sindhi |
| ta_in | ta | Tamil |
| te_in | te | Telugu |
| ur_pk | ur | Urdu |

Missing from the FLEURS scheduled-language coverage are Bodo (brx), Dogri (doi), Kashmiri (ks), Konkani (kok), Maithili (mai), Manipuri (mni), Sanskrit (sa), and Santali (sat). Thus FLEURS is a legitimate 14/22 starter path, not a complete all-22 training solution.

### Data and manifest implementation

- `experiments/fleurs14_manifest_contract.py` pins the dataset/revision, maps the 14 configs to exact NeMo language keys, and only allows `train` or `validation`.
- `experiments/prepare_fleurs14_manifest.py` streams selected configs at the immutable revision, materializes audio as 16 kHz mono PCM, computes audio hashes, and writes per-language JSONL manifests with `audio_filepath`, `duration`, `text`, and `lang` plus lineage metadata.
- `experiments/test_fleurs14_manifest_contract.py` tests the language allowlist, native-script transcript/audio schema and hard rejection of the publisher TEST split.
- `.github/workflows/sovereign-fleurs14-data-smoke.yml` stages two TRAIN examples for each language in ephemeral runner storage, validates 28 rows and uploads no data or transcripts.

### Training/evaluation split contract

1. TRAIN can be used for supervised fine-tuning. Keep FLEURS validation separate as DEV for model selection/calibration; never train on validation.
2. The FLEURS dataset card says train speakers differ from dev/test speakers, but its exposed row schema does not provide a stable speaker ID. Preserve the publisher's split boundary and do not claim we independently verified speaker identity.
3. The existing SOVEREIGN FLEURS validation results are DEV evidence and must remain DEV; do not reuse them as a held-out release TEST.
4. Keep the publisher TEST split sealed until the chosen release candidate is frozen; do not stage, inspect, tune on, pseudo-label or train with it.
5. This is clean/read speech. A FLEURS14-only fine-tune must be labelled a controlled read-speech adaptation. It cannot establish conversational, dialectal or full-22 superiority.

### First feasible training experiment after restore/GPU gates

Use the pinned official 600M hybrid checkpoint, and first preserve a frozen checkpoint fallback. Compare:

- F0: untouched frozen 600M baseline.
- F1: train only allowed output/decoder/adaptation parameters if architecture permits, with conservative learning rate.
- F2: partial encoder unfreeze with low learning rate.
- F3: full fine-tune only if the smaller update arms show a positive signal and GPU memory permits.

Train on a balanced 14-language mixture with NeMo's manifest `lang` values matching the model's multisoftmax tokenizer keys. Start with a bounded pilot and three seeds. Do not overwrite the base checkpoint: export a separate FLEURS14 adapter/checkpoint and route the remaining eight languages to the frozen multilingual baseline until corresponding legal training data are available.

### What this enables and what it does not

FLEURS supplies a no-gate supervised starting point and clean TRAIN/DEV separation. It makes a first 14-language SOVEREIGN fine-tune feasible from a data perspective. Training is still blocked on a successful NeMo restore/forward test and a suitable GPU environment. No GPU is currently verified, and no paid compute has been launched.
## Immediate FLEURS14 implementation track

FLEURS is the first permitted multi-language supervised track to stage while gated data rights are unresolved.

- Dataset: `google/fleurs`, immutable revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, declared CC BY 4.0.
- The publisher states each language's train split provides about 10 hours of supervision and train speakers differ from dev/test speakers.
- SOVEREIGN currently stages the 14 supported Indian languages: Assamese (`as_in`), Bengali (`bn_in`), Gujarati (`gu_in`), Hindi (`hi_in`), Kannada (`kn_in`), Malayalam (`ml_in`), Marathi (`mr_in`), Nepali (`ne_np`), Odia (`or_in`), Punjabi (`pa_in`), Sindhi (`sd_in`), Tamil (`ta_in`), Telugu (`te_in`), Urdu (`ur_pk`).
- Missing from the 22 scheduled languages: Bodo, Dogri, Konkani, Kashmiri, Maithili, Manipuri, Sanskrit and Santali. FLEURS14 alone must never be described as a 22-language training corpus.
- The manifest builder only permits publisher `train` and `validation`; publisher `test` cannot be staged by the code. It normalizes audio to 16 kHz, validates transcripts and duration, removes exact duplicate audio hashes, and records the short language key required by the multilingual NeMo model.
- Current smoke target: two `train` examples per language (28 total) on an ephemeral runner, with no audio/manifest upload. This verifies configuration and data plumbing only; it is not training and does not produce a model.
- Before actual fine-tuning, build a larger streaming manifest from the full publisher `train` split and a bounded speaker-disjoint `validation` manifest. Keep all official `test` examples untouched. Apply FLEURS attribution and preserve the exact dataset revision.

Implementation files: `experiments/fleurs14_manifest_contract.py`, `experiments/prepare_fleurs14_manifest.py`, `experiments/test_fleurs14_manifest_contract.py`; CI: `.github/workflows/sovereign-fleurs14-data-smoke.yml`.
## FLEURS14 data plumbing — verified smoke result (29 December 2026)

Actions run [52558363069](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52558363069) passed on the pinned FLEURS revision. It streamed and decoded 2 TRAIN utterances per each of the 14 supported languages (28 examples total; 0.092216 audio hours) and created ephemeral 16 kHz WAVs plus NeMo-format language-specific manifests.

The workflow's final verification passed: all 14 languages present, exactly two examples each, each manifest row uses the expected short `lang` key and pinned source revision, each referenced WAV exists, and every row is labelled `source_split=train`. The publisher `test` split was not accessed; no audio, transcripts, manifests or dataset rows were uploaded. This is a data plumbing smoke test—not a full 140-hour ingest, not model training and not an ASR quality result.

Next: complete the stricter preflight checks (recompute audio SHA-256 and confine every file path to the staged audio root), then build a bounded larger train/validation sample for a real CUDA training experiment. Do not use FLEURS publisher `test` for tuning or selection.
## Six-language coverage route: LDC-IL speech corpora

An official LDC-IL catalogue audit identified primary speech corpora for all six scheduled languages missing from FLEURS14. These substantially reduce the data-coverage gap, but the resources are not currently in SOVEREIGN's possession and must not be treated as cleared training data.

| Missing language | Candidate corpus | Published size | Notes |
|---|---|---:|---|
| Bodo | [Bodo Raw Speech Corpus, LDCIL-187](https://data.ldcil.org/bodo-raw-speech-corpus) | 176:53:28 h; 77,443 segments; 456 speakers | Regional/dialect metadata; inspect text alignment and source manifests. |
| Dogri | [Dogri Sentence Aligned Speech Corpus, LDCIL-249](https://data.ldcil.org/dogri-sentence-aligned-speech-corpus) | 8:32:54 h; 5,039 segments; 61 speakers | WAV plus orthographically normalised Devanagari annotation; the raw corpus also reports 17:10:26 h / 12,036 segments. |
| Kashmiri | [Kashmiri Raw Speech Corpus, LDCIL-224](https://data.ldcil.org/kashmiri-raw-speech-corpus) | 28:10:07 h; 16,380 segments; 150 speakers | Includes multiple linguistic content types and regional/social dialect descriptions. |
| Konkani | [Konkani Sentence Aligned Speech Corpus, LDCIL-237](https://oap.ciil.org/konkani-sentence-aligned-speech-corpus) | 83:19:42 h; 34,091 segments; 487 speakers | Sentence-level WAV with phonetic and orthographic normalisation; multiple regional varieties. A raw corpus also reports 156:37:51 h / 72,938 segments / 504 speakers. |
| Manipuri (Meitei) | [Manipuri Sentence Aligned Speech Corpus, LDCIL-260](https://data.ldcil.org/manipuri-sentence-aligned-speech-corpus-meetei-mayek) | 116:34:24 h; 60,819 segments; 589 speakers | Meetei Mayek script annotations. A raw corpus reports 156:28:32 h / 66,231 segments / 620 speakers. |
| Santali | [Santali Raw Speech Corpus, LDCIL-419](https://data.ldcil.org/santali-raw-speech-corpus) | 50:58:13 h; 11,844 segments; 60 speakers | Newer 2026 catalogue release; includes read and spontaneous speech. Verify transcript timing/alignment in documentation before ASR staging. |

### Licensing and acquisition gate — mandatory

LDC-IL is not an open-download CC BY source. Its own FAQ/access pages describe:

- A non-commercial route for **PhD Scholars/Research Scholars and recognised State/Central Government research/educational institutions**, as described on LDC-IL's access page. The FAQ asks students/researchers/faculty for ID and an institutional/HOD letter, but it does not clearly confirm that an undergraduate student alone qualifies; do not assume eligibility without written LDC-IL confirmation. Use is limited to eligible institutional affiliation and **derivatives built under the non-commercial undertaking cannot be used commercially**.
- A separate commercial route with commercial undertaking, registration and terms. Pricing/subsidies depend on eligibility and the requested corpora.
- Speech corpora are generally distributed by physical media rather than direct download due to their size. The current FAQ lists domestic media/shipping charges of ₹2,000 for 2–110 GB and ₹4,500 above 110 GB. Payment is via cheque/demand draft, and orders are non-refundable after payment is realized. No order or purchase is authorised by this plan.
- No LDC-IL account has been created, no undertaking has been signed, no data ordered, and no payment made by SOVEREIGN.

Official policy pages: https://data.ldcil.org/faq and https://data.ldcil.org/accessing-data. The access page currently specifies non-commercial categories as PhD Scholars/Research Scholars and State/Central Government research/educational institutions; the FAQ separately requires an ID and a letter forwarded by the HOD/competent authority.

### Feasible strategy

1. Treat the six corpora as the intended 22-language coverage supplement, not as already available data.
2. If a non-commercial academic research run is acceptable, an eligible institution can request access under the relevant undertaking; the resulting weights/data may not be used for a commercial SOVEREIGN service.
3. If the goal includes eventual commercial deployment, obtain commercial rights before acquisition/training and keep all data/weights derived under each licence in a separately tracked lineage.
4. Use the sentence-aligned versions for Dogri, Konkani and Manipuri initially. For Bodo, Kashmiri and Santali, inspect their documentation, transcription fields, timestamp semantics, and speaker IDs before writing a manifest adapter.
5. Deduplicate across source datasets using audio hashes and split by speaker before any training. Keep the public Indic DiarBench test locked; it is not training data.
6. Keep the FLEURS14 candidate and the multilingual 600M base as separate model assets until a lawful 22-language mixture has been assembled.

Potential catalogue coverage is not the same as training coverage: the published counts must be verified from the delivered revision, annotation mapping and alignment documentation before use.
## Model-promotion safeguard for FLEURS14

The FLEURS14 experiment is explicitly a **14-language controlled read-speech specialist candidate**, not the replacement for the 22-language model. The existing 600M multilingual checkpoint remains protected and unchanged. The runner writes its candidate to a separate output directory and records `global_22_language_base_overwritten=false`. Promotion requires independent evaluation across all 22 scheduled languages, with no hidden regression on the eight languages absent from FLEURS. A FLEURS-only improvement is insufficient to change the default model.
## Consolidated 22-language source coverage map (potential sources, not yet acquired)

This map shows how the identified data sources can cover all 22 scheduled languages. It is a *data acquisition map*, not a claim that all listed sources are licensed, downloaded or ready for training.

| Language | FLEURS14 | Vistaar | RESPIN-S1.0 | LDC-IL source | Current usable status |
|---|---|---|---|---|---|
| Assamese (as) | Yes | — | — | — | FLEURS14 train path |
| Bengali (bn) | Yes | Yes | Yes | — | FLEURS14 train path; supplements rights-pending |
| Bodo (brx) | — | — | — | Bodo Raw Speech | LDC-IL terms/access required |
| Dogri (doi) | — | — | — | Dogri Sentence Aligned | LDC-IL terms/access required |
| Gujarati (gu) | Yes | Yes | — | — | FLEURS14 train path |
| Hindi (hi) | Yes | Yes | Yes | — | FLEURS14 train path; supplements rights-pending |
| Kannada (kn) | Yes | Yes | Yes | — | FLEURS14 train path; supplements rights-pending |
| Kashmiri (ks) | — | — | — | Kashmiri Raw Speech | LDC-IL terms/access required |
| Konkani (kok) | — | — | — | Konkani Sentence Aligned | LDC-IL terms/access required |
| Maithili (mai) | — | — | Yes | Maithili Raw Speech alternative | RESPIN/LDC-IL rights/access required |
| Malayalam (ml) | Yes | Yes | — | — | FLEURS14 train path |
| Manipuri (mni) | — | — | — | Manipuri Sentence Aligned | LDC-IL terms/access required |
| Marathi (mr) | Yes | Yes | Yes | — | FLEURS14 train path; supplements rights-pending |
| Nepali (ne) | Yes | — | — | — | FLEURS14 train path |
| Odia (or) | Yes | Yes | — | — | FLEURS14 train path |
| Punjabi (pa) | Yes | Yes | — | — | FLEURS14 train path |
| Sanskrit (sa) | — | Yes | — | — | Vistaar source-component rights audit required |
| Santali (sat) | — | — | — | Santali Raw Speech | LDC-IL terms/access required |
| Sindhi (sd) | Yes | — | — | — | FLEURS14 train path |
| Tamil (ta) | Yes | Yes | — | — | FLEURS14 train path |
| Telugu (te) | Yes | Yes | Yes | — | FLEURS14 train path; supplements rights-pending |
| Urdu (ur) | Yes | Yes | — | — | FLEURS14 train path |

### Decision

All 22 scheduled languages now have at least one identified candidate corpus in the research registry. However, **only FLEURS14's public TRAIN split is currently the immediate, pinned, no-gate supervised path**. Vistaar component audio, RESPIN, and all LDC-IL corpora remain rights/access pending. No full 22-language mixture can be built until those rights and actual audio/transcript manifests are verified.

FLEURS14 is the first fine-tuning arm, not the final data mix. Its 14 languages can improve under supervised adaptation while the existing 600M base preserves the remaining eight until separately licensed data is available. Do not claim the adapted model is an all-22 improvement until the missing six plus Sanskrit/Maithili paths are actually acquired and measured.
## New gap-closing data inventory — seven LDC-IL languages plus Sanskrit

### Sanskrit — public, declared open-license sources

1. **Su-śrotā Sanskrit ASR** (`prathoshap/sushrota-sanskrit-asr-data`): 17.4 hours/6,438 train clips, 16 kHz mono WAV, Devanagari. Declared CC BY 4.0. Source breakdown: scholar 6.06 h, recitation corpus 7.59 h, consented in-the-wild flywheel 1.73 h, synthetic TTS augmentation 2.00 h. For the natural-speech primary track, use scholar + recitation + consented flywheel only; keep `tts_aug` as a separately tagged augmentation experiment. The 327-clip, approximately two-hour `in_the_wild_test` is locked final evaluation and must never be used for tuning.
2. **Vedavani** (`sanganaka/Vedavani-Dataset`): approximately 54 hours/30,779 samples, split into 24,623 train / 3,078 validation / 3,078 test, Vedic poetry/chant from Rig Veda and Atharva Veda. The Hugging Face dataset card declares Apache-2.0. The source GitHub repository has no GitHub-recognised licence field, and the Hugging Face dataset viewer currently reports a schema mismatch; inspect the original CSV/WAV pipeline and verify audio rights before inclusion. Keep this as a separate Vedic-recitation domain, not as a substitute for conversational Sanskrit.

### LDC-IL acquisition path for the other seven missing languages

The catalogue provides potential speech sources for all seven remaining FLEURS gaps:

| Language | Catalogue corpus | Published scale | Alignment / concern |
|---|---|---:|---|
| Bodo | Bodo Raw Speech (LDCIL-187) | 176 h; 77,443 segments; 456 speakers | Raw corpus; inspect transcript/audio mapping |
| Dogri | Dogri Sentence Aligned (LDCIL-249) | 8.5 h; 5,039 segments; 61 speakers | Audio plus orthographically normalised Devanagari transcript |
| Kashmiri | Kashmiri Raw Speech (LDCIL-224) | 28.2 h; 16,380 segments; 150 speakers | Raw corpus; inspect segment alignment and dialect tags |
| Konkani | Konkani Sentence Aligned (LDCIL-237) | 83.3 h; 34,091 segments; 487 speakers | Sentence-aligned; record script/region; raw alternative is 156.6 h but do not double-count |
| Maithili | Maithili Raw Speech (LDCIL-156) | 78.8 h; 45,198 segments; 306 speakers | Sotipura, Bajjika and Thethi dialects; verify text mapping |
| Manipuri | Manipuri Sentence Aligned (LDCIL-260) | 116.6 h; 60,819 segments; 589 speakers | Meetei Mayek transcript; Bengali-script version represents the same audio and is not additional data |
| Santali | Santali Raw Speech (LDCIL-419) | 51.0 h; 11,844 segments; 60 speakers | Includes both read and topic-prompted spontaneous recordings; verify transcript layer |

These sizes must not be summed as unique usable hours without inspecting duplicate audio, alternate scripts, and sentence alignment. Prefer the sentence-aligned version where available.

**Access is not open-download.** LDC-IL requires manual institutional requests and a signed commercial/non-commercial undertaking. Its non-commercial route asks for research-student/institution eligibility, student/employee ID, an HOD letter and signed undertaking. Speech corpora are transferred on physical media; the published delivery page lists ₹2,000 for 2–110 GB and ₹4,500 above 110 GB, with a possible no-media-charge route if the requester supplies an encrypted storage drive. It states non-commercial requesters may ignore the licence bill amount, but that does not remove physical-media logistics/charges. No LDC-IL request, payment, undertaking, or data download has been initiated. This access route is not counted as cleared training data until eligibility, exact terms, cost and media logistics are confirmed.

### Updated 22-language coverage status

- FLEURS provides the initial 14-language train/dev plumbing smoke and is the first verified no-cost source.
- Sanskrit now has two public candidate corpora, with Su-śrotā as the preferred natural-speech training candidate and Vedavani as a separate Vedic-recitation track.
- The remaining seven LDC-IL corpora are promising but remain access/rights blocked; do not use them until the non-commercial agreement and data delivery path are verified.
- Keep the official 22-language IndicConformer model as the protected base. Do not claim that its eight low-resource languages have improved until those languages have legitimate train and independent dev/test audio.
### Maithili additional option

Alongside the Maithili Raw Speech Corpus (LDCIL-156), the catalogue also lists the [Maithili Sentence Aligned Speech Corpus (LDCIL-238)](https://data.ldcil.org/category/sentence-aligned-corpus), with 41:54:30 hours, 21,412 segments and 300 speakers. Prefer the sentence-aligned version for an initial ASR pilot if its annotation schema and rights are verified; keep both under the same LDC-IL commercial/non-commercial access gate.
## Complete FLEURS14 train/validation → guarded launcher smoke — passed

Actions run [52559475927](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52559475927) completed successfully on FLEURS revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.

| Check | Result |
|---|---:|
| Languages | 14 |
| TRAIN smoke rows | 28 (2 per language) |
| TRAIN audio | 0.092216 hours |
| VALIDATION smoke rows | 28 (2 per language) |
| VALIDATION audio | 0.100434 hours |
| TRAIN/VALIDATION audio SHA-256 overlap | 0 |
| Publisher TEST split accessed | No |
| Per-row NeMo language key/revision/audio path/hash | Passed |
| Guarded launcher `--dry-run` | `preflight_status=passed` |

The actual FLEURS14 training launcher ran against the ephemeral 28+28 WAV and JSONL manifests, recomputed file hashes, constrained paths to the staged audio root, verified all 14 language keys and rejected cross-split duplicates. It did not load the 600M model, create an optimizer, run a forward pass, take a gradient step, or launch training. Audio/transcripts/manifests were not uploaded.

This is a complete data-to-launcher plumbing validation at smoke scale. It establishes that the first 14-language read-speech source can feed the guarded NeMo training interface; it is not a benchmark result or evidence of a model-quality improvement. The official 600M checkpoint has since restored successfully and both synthetic RNNT and CTC forward paths passed. Actual fine-tuning still requires a completed strict TRAIN/DEV materialization, an available no-cost GPU slot, and a first bounded optimizer run.
## Official IndicConformer 600M restore and synthetic forward — passed

Workflow [52579206741](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52579206741) successfully restored the pinned official 2,519,951,360-byte `.nemo` checkpoint under the pinned AI4Bharat NeMo fork and CPU PyTorch 2.2.2. It confirmed 628,382,359 parameters, all 22 tokenizer/language routes, finite RNNT logits `[1, 26, 4, 257]` and finite CTC logits `[1, 26, 257]`. Restore took 18.601 seconds, the two-second synthetic forward took 0.383 seconds, and peak RSS was 5,689.7 MB. The result artifact is [18169703413](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52579206741/artifacts/18169703413).

This was synthetic-only: no dataset, real audio, transcript or test row was accessed; no optimizer step or training occurred. The 600M checkpoint is now a verified restore/forward foundation, not yet a trained SOVEREIGN model.

The guarded FLEURS trainer was also corrected for bounded runs: validation now occurs every `min(500, max_steps)` batches, checkpoints are saved on validation end rather than waiting for step 500, and warmup scales with the requested update budget. The updated manifest/notebook guard CI passed in [run 52579798416](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52579798416). The strict data-materialization rerun is [run 52579798366](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52579798366).

The next model milestone is the already prepared, free-Kaggle-GPU FLEURS14 smoke: 100 optimizer updates, frozen encoder, one T4 GPU, no paid service and no publisher TEST access. It is an engineering smoke only. A separate same-DEV base-versus-candidate comparison must follow before any model promotion.

## Leakage-ledger audit refinement

Before each FLEURS14 smoke materialization, the workflow downloads prior SOVEREIGN metric artifacts and extracts only historical clip SHA-256 metadata. It also replays the exact deterministic selection for 30 previously used Odia validation clips and four first-row CLI integration clips, streaming only those selected historical validation audio records to derive hashes. No historical transcripts, waveforms, speaker IDs or demographics are retained or uploaded.

The FLEURS publisher TEST split is **not newly materialized or read** by the smoke workflow. It does, however, use original source-audio hashes from a prior SOVEREIGN publisher-TEST evaluation artifact as exclusion metadata. The materializer excludes these clips from both TRAIN and DEV by source-file or normalized-waveform identity. Reports now explicitly distinguish this hash-only metadata use from reading the publisher TEST audio or text.

The ledger also maintains global hash sets across all 14 FLEURS language configurations, not just per-language sets. The training preflight checks that staged-WAV, source-file and normalized-waveform hashes are all disjoint between TRAIN and DEV and that both splits were materialized with the exact same exclusion-ledger SHA-256.
## Supersession note — leakage-safe FLEURS14 pipeline

The earlier 28 TRAIN + 28 VALIDATION end-to-end dry run (Actions run 52559475927) passed before the historical-exposure ledger was integrated. It remains a useful data-to-launcher plumbing result, but it is **not the current acceptance gate**. The stricter pipeline now builds a hash-only ledger from historical SOVEREIGN validation and publisher-test evaluation artifacts, plus exact prior Odia/CLI validation sample reconstructions. It never downloads the publisher TEST split or reads its audio/transcripts in the new smoke, but it does consume prior publisher-test *hash metadata* to exclude those recordings.

The ledger contains both source-file and normalized 16-kHz waveform hashes, per-language and global across the 14 configurations. The materializer excludes them from TRAIN and DEV. The training launcher then verifies the ledger file's content SHA, the pinned dataset ID/revision, the row's staged-WAV/source-file/waveform hashes, and rejects any manifest that reintroduces prior validation or publisher-test hashes. It also rejects train/dev overlap across all three hash identities and requires one exact ledger file for both splits.

## Strict leakage-safe FLEURS14 preflight — passed

The current strict pipeline completed successfully in [Actions run 52579798366](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52579798366), on the pinned FLEURS revision.

- 14 languages; 28 TRAIN rows and 28 DEV rows (two per language).
- Ten previously exposed validation rows were excluded from the selected DEV sample.
- TRAIN/DEV WAV hash, source-file hash and normalized-waveform hash overlaps: zero.
- The checked-in hash-only exclusion ledger was generated from prior artifacts and verified by the guarded trainer.
- The guarded `--dry-run` training preflight returned `preflight_status=passed`.
- Publisher TEST audio/transcripts were not read. The workflow used only historical publisher-TEST hash metadata for exclusion.
- No audio, transcript, private manifest or model checkpoint was uploaded.
- No model was loaded for training, no optimizer was created and no gradient step occurred.

The earlier strict training-guard unit/notebook CI also passed in [run 52579798416](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52579798416). The old queued references [52563581709](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52563581709) and [52563581726](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52563581726) are superseded by these completed runs.

**The remaining blocker is no longer data plumbing or checkpoint restore. It is execution of the first bounded GPU optimizer run on the prepared Kaggle free-GPU notebook, followed by a same-DEV comparison of the adapted candidate against the frozen 600M base.**