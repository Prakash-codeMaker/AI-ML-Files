# SOVEREIGN — Autonomous fast-track assessment
**Assessment date:** 30 December 2026  
**Branch:** `sovereign-frontier-research-2026-12-29`  
**Status:** Evidence and plan update; no new model-quality claim is introduced by this document.

## Executive decision

SOVEREIGN has reached a credible **research, benchmarking and CPU-inference prototype**. It has **not** yet reached the central goal: an independently trained SOVEREIGN-owned ASR checkpoint that beats the strongest matched alternatives on held-out real Indian speech.

The fastest defensible path is not another integration or benchmark wrapper. It is:

1. Run the already-prepared, no-charge IndicConformer-600M GPU feasibility smoke on the free Kaggle T4 environment.
2. Convert the result into a repeatable, four-language supervised adaptation experiment on rights-cleared TRAIN/DEV data, with speaker/recording separation and per-language gates.
3. Use verified, complementary teacher outputs only on TRAIN to train a compact SOVEREIGN-owned student; compare gold-only against pseudo-label mixtures.
4. Build a genuinely independent natural-speech evaluation set. Do not treat the current Humyn or eQOURSE pilots as final tests.

Paid compute, paid APIs, gated data access and accepting terms on behalf of the account holder remain excluded.

## What has actually been measured

### Read speech — FLEURS validation

On the pinned four-language FLEURS validation sample (30 clips per language; 120 total):

| System | Four-language macro WER | Macro CER | Evidence |
|---|---:|---:|---|
| Pravega beam+LM | 20.75% | 6.81% | Matched baseline |
| IndicConformer-120M CTC ONNX | **18.44%** | **5.98%** | 5,000 paired sentence-group bootstrap; improvement 2.32 pp, 95% CI +0.66 to +4.03 pp |

This is a useful small-model CPU inference candidate. It is a third-party checkpoint, not a SOVEREIGN-trained model. Assamese is a small regression, so the overall gain must not conceal the per-language result. FLEURS is read speech, and its rows do not provide reliable speaker IDs.

### Contextual speech — IndicContextEval

On 228 segments from 79 speakers (Bengali, Hindi and Odia; Assamese absent), IndicConformer INT8 RNNT achieved 17.06% macro native-script WER versus 18.30% for Pravega. The paired speaker-cluster improvement was +1.26 pp (95% CI +0.42 to +2.08 pp). Bengali and Hindi improved; Odia did not. This supports an opt-in contextual candidate route, not a four-language or owned-model claim.

### Natural conversation — Humyn

Pinned release: `humyn-labs/Indic-High-Fidelity-MultiSpeaker-ASR`, revision `2e4879d569bd57f675c227a41fecf4a2e56f467c`, declared CC BY 4.0. The completed pilot scored 60 clips: 20 each in Assamese, Bengali and Hindi.

| System | Three-language macro WER | Macro CER | Mean RTF |
|---|---:|---:|---:|
| Pravega beam+LM | 37.34% | 30.07% | 0.180 |
| IndicConformer INT8 CTC | 37.04% | 29.69% | 0.110 |
| IndicConformer INT8 RNNT | **35.96%** | 30.10% | 0.129 |

RNNT's +1.38 pp point improvement over Pravega had a 95% recording-cluster interval of +0.07 to +3.35 pp. This is exploratory only: the dataset exposes one `train` split and no publisher-held-out test set. The exact artifact reports only **2 eligible two-speaker Assamese recordings, 3 Bengali recordings and 3 Hindi recordings**; the selected sample used two recordings in each language. There are no Odia rows in this release. Adding more utterances from those same recordings does not create more independent speaker/recording clusters. Do not train on the clips already used for this benchmark.

### Small eQOURSE conversation screen

The eQOURSE pilot contained 41 segments but only one source recording per language. IndicConformer CTC's 55.80% macro WER was better than Pravega's 63.44% on that sample. This is descriptive and must not be pooled with FLEURS or used as held-out generalisation evidence.

## What has not worked yet

- The from-scratch small GRU/CTC student reached 100% DEV WER/CER. Do not scale that architecture/recipe.
- Whisper-Tiny CPU fine-tuning improved its small DEV WER materially (about 120.90% to 99.23% in the first pilot; a later 640-update round reached about 91.20%), but absolute error remains far too high for deployment.
- 600M CTC-head/final-block CPU adaptation produced small DEV improvements, including an Assamese regression; it was explicitly not promotion-eligible.
- No full 600M GPU optimizer run has been completed.
- TinyASR and IndicConformer are useful third-party teachers/challengers, not SOVEREIGN-owned student weights. TinyASR's test-split and license/provenance limits prevent it from being treated as the flagship accuracy teacher.

## Data availability and rights decisions

### Immediately usable public sources

- **FLEURS**: pinned public CC BY 4.0 data, with publisher TRAIN and validation splits. The FLEURS14 staging, hash-exclusion ledger and 600M training guards already exist. Use TRAIN for fitting, DEV for model selection, and keep publisher TEST sealed. Preserve source attribution and exact revisions.
- **Humyn**: declared CC BY 4.0 and valuable as a natural conversational evaluation source, but the current release has too few independent recordings and lacks Odia. It is not a scalable four-language training corpus.
- **eQOURSE**: declared CC BY 4.0 but currently only one source recording per language in the evaluated release. Keep the used sample out of any future final evaluation.

### Access-controlled / restricted sources — do not silently use

- **IndicVoices**: gated, even though its card declares CC BY 4.0. It remains the best identified natural-speech source, but no data rows/audio have been downloaded. Do not use mirrors or derivatives to bypass the original gate.
- **Mozilla Common Voice 28 via Mozilla Data Collective**: CC0 datasets exist for all four target languages, but the Data Collective API requires account credentials and the user to accept each dataset's terms before download. Respect the published no-speaker-identification, no-voice-cloning and no-rehosting restrictions. The current datasheets report validated speech of roughly 2.87 h Assamese, 49.31 h Bengali, 15.33 h Hindi and 2.82 h Odia. These quantities are useful, but this source is not yet materialised in this project.
- **OpenSLR SLR103**: contains substantial Hindi and Odia train/test audio and reports speaker separation for Hindi; however the linked Microsoft Open Data license endpoint could not be inspected in this assessment. Hold all access and training use until its exact rights and redistribution/model-training conditions are reviewed.
- **Karya IndicSpeech / Common Voice-derived mirrors / gated Assamese ASR uploads / ODEN / VAANI derivatives**: exclude when terms are non-commercial/share-alike, access remains gated, the source provenance is unclear, or the package would circumvent an upstream gate. Do not trade data quantity for an uncertain model-rights chain.
- **LDC-IL and commercial vendors**: treat as paid/licensed options only; no purchase or outbound contact is part of this autonomous plan.

## Training path — do this in order

### Gate A: prove the GPU training stack works

The existing Kaggle notebook and guarded training runner already define a bounded 600M smoke:
- 14 FLEURS language configurations;
- 100 TRAIN and 20 DEV examples per language (1,400 / 280);
- frozen encoder, CTC-head adaptation, 100 optimizer updates;
- untouched-base DEV WER measured before fitting and compared with the best checkpoint afterwards;
- no TEST access; only free Kaggle GPU, and stop if the platform offers paid compute or has no free GPU slot.

The notebook does not require a Kaggle API key when launched manually, but it requires a signed-in Kaggle account and an available free GPU session. This environment has no Kaggle browser session, so it cannot start or authenticate that session. Do not create a paid job as a workaround.

### Gate B: establish a four-language base/adaptation control

After Gate A passes, use the same pinned base and preprocessing for a four-language Assamese/Bengali/Hindi/Odia experiment. Start with gold-only TRAIN targets. Keep FLEURS publisher TRAIN and DEV boundaries intact and apply the repository's historical exposure ledger before materialisation. Report before/after per-language WER/CER, macro and micro scores, latency, peak memory, and a paired uncertainty interval. A macro gain is insufficient if Assamese or any other language materially regresses.

The 14-language, 100-update notebook is only an engineering smoke. It is not a final training recipe.

### Gate C: build the SOVEREIGN-owned compact student

Use the existing Micro-v0/Zapformer-TDT research path only after a compatible CUDA training environment and clean train/DEV manifest exist:
- gold-only baseline first;
- sequence-level teacher consensus from distinct pinned teachers on TRAIN only;
- matched comparisons of gold/pseudo sampling ratios;
- no teacher hypotheses generated from DEV/TEST may become student targets;
- keep joiner-logit KL disabled until vocabulary, token-prefix and temporal alignment compatibility is proven;
- defer INT4 QAT until float student clears language quality gates.

Teacher predictions can increase label volume, but they do not replace human-gold DEV/TEST or prove the student improves. Select the student by clean DEV WER/CER and verify once on fresh, untouched recording/speaker groups.

### Gate D: real natural-speech release test

Before any natural-speech superiority claim, require at least 10–20 independent source recordings per target language where available, strict recording/speaker separation, native and mixed-script reporting, and a separately reserved final test set. The currently accessible Humyn release cannot meet this requirement by itself. Find or collect an Odia natural-speech source with a clear commercial/open-model-compatible license; do not label a read-speech test as conversational.

## Honest proximity to the north star

| Capability | Current status | What remains |
|---|---|---|
| Reproducible evaluation and CPU tooling | Strong prototype | Consolidate branches and keep benchmarks versioned |
| Competitive third-party inference candidates | Useful evidence for four-language read speech and partial conversational speech | Broader matched tests; fix Assamese/Odia regressions |
| SOVEREIGN-owned acoustic model | **Not achieved** | Complete GPU adaptation, then independent student training |
| Natural conversational robustness | Early research only | More independent recordings, code-switch, noise, telephony and Odia |
| Four-language release quality | Not established | Clean four-language DEV and final speaker-disjoint test |
| All 22 scheduled languages | Not close to release | Rights-cleared data, tokenizer/model coverage and matched evaluation per language |
| Commercial/open release readiness | Not established | Per-source rights audit, model/dataset license compatibility and reproducible weights |

No single percentage is assigned: the project has several non-substitutable gates, and a high score on read speech cannot compensate for missing owned weights or missing conversational evidence.

## Autonomous operating rules

- Stay on the isolated SOVEREIGN research branch; do not merge the 678-commit research branch into `main` as one bulk change.
- Preserve every benchmark's pinned revision, split, sample, seed, model hash, per-language score and confidence interval.
- Never access publisher TEST for tuning, skip malformed locked-test segments after inspection, or re-run a consumed final test.
- No gated access, credential collection, secret sharing in chat, paid API, paid GPU or quota-consuming GPU run without actual authorised availability.
- A workflow passing synthetic tests is implementation evidence only. A downloaded third-party checkpoint is not an independently trained SOVEREIGN model.
- Prefer one model-training milestone with real before/after WER over many new benchmark wrappers.

## Source references

- FLEURS: https://huggingface.co/datasets/google/fleurs
- Humyn natural multi-speaker corpus: https://huggingface.co/datasets/humyn-labs/Indic-High-Fidelity-MultiSpeaker-ASR
- IndicVoices official gated source: https://huggingface.co/datasets/ai4bharat/IndicVoices
- Mozilla Common Voice 28 Assamese: https://mozilladatacollective.com/datasets/cmxnuhwcn006w07o0jhw371t0
- Mozilla Common Voice 28 Bengali: https://mozilladatacollective.com/datasets/cmxnx10l300fv07o00x3agpve
- Mozilla Common Voice 28 Hindi: https://mozilladatacollective.com/datasets/cmxnvf0jj00a107o0f9rcrwis
- Mozilla Common Voice 28 Odia: https://mozilladatacollective.com/datasets/cmxnvg4oh00a707o0x782atby
- OpenSLR SLR103 and its linked license: https://www.openslr.org/103/
- SOVEREIGN's prepared free GPU handoff: `docs/SOVEREIGN_600M_FREE_GPU_LAUNCH_2026-12-30.md`

## Latest execution update — 30 December 2026

### 600M adaptation: 100 vs 500 optimizer updates

A free GitHub-hosted CPU run completed 500 optimizer updates on the pinned AI4Bharat IndicConformer-600M base: [run #52810877255](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52810877255), aggregate artifact [#18267501649](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52810877255/artifacts/18267501649).

On the four priority languages, macro WER moved 16.87% → 16.36% (−0.51 pp) and macro CER 5.92% → 5.85% (−0.07 pp). Assamese regressed (WER 18.88% → 19.36%); Bengali, Hindi and Odia improved on this small DEV screen. The 14-language micro WER/CER both worsened slightly. The earlier 100-update adapter had a slightly better four-language macro point estimate (16.32% WER / 5.80% CER) than the 500-update run (16.36% / 5.85%). Neither is promotion-eligible; the additional 400 steps did not improve the best aggregate target-language point estimate.

A guarded packaging workflow is now queued to merge the earlier 100-step adapter into a full NeMo checkpoint after verifying the exact base and reloading the result: [run #52816592841](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52816592841). This is still an experimental fine-tune of a third-party 600M base, not a SOVEREIGN architecture trained from scratch.

### First four-language Micro-v0 data bundle prepared

The public, pinned FLEURS-only starter bundle has now completed and its aggregate artifact is retained: [run #52814524430](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52814524430), [artifact #18266487956](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52814524430/artifacts/18266487956).

It contains 2,048 publisher-TRAIN clips and 512 publisher-VALIDATION clips (512/128 per language), totaling approximately 6.97 TRAIN hours and 1.68 DEV hours. The workflow built four Lhotse TRAIN/DEV cutset pairs, four 1,024-piece SentencePiece tokenizers from TRAIN text only, and validated the upstream scratch-mode command using the real paths with `--dry-run`. The pinned TinyASR source and FLEURS revisions are recorded in the artifact. Publisher TEST was not accessed, and no audio or transcripts were uploaded. **No TDT optimizer step was run.**

This is a read-speech bootstrap only. It does not solve the natural-speech training/evaluation gap or prove recognition quality. The Micro-v0 Zapformer/TDT training still needs a compatible CUDA/k2/icefall environment and a genuinely available no-charge GPU session. The current execution has no signed-in Kaggle browser profile and no free GPU session attached; do not substitute a paid Hugging Face Job or paid GPU.

### Updated priority

1. Finish and inspect the 100-step full-checkpoint packaging run; keep its promotion flag false.
2. Use the prepared FLEURS bundle for the first controlled Micro-v0 TDT CUDA smoke once a legitimate free GPU session is available.
3. Expand training to rights-cleared natural speech only after the IndicVoices access gate is accepted or another unambiguously licensed source is available.
4. Establish fresh, recording/speaker-disjoint DEV and final evaluation sets. The FLEURS bundle alone cannot support a conversational model claim.

The detailed 500-step analysis is in `docs/SOVEREIGN_CPU_TRAINING_ROUND2_RESULTS_2026-12-30.md`; the Micro-v0 data bundle and limitations are in `docs/SOVEREIGN_TINYASR_MICRO_TRAINING_RUNBOOK.md`.

## Additional completion update — Micro-v0 GPU smoke preparation

The public FLEURS data bootstrap and the free Kaggle T4 training notebook have now been prepared as a reproducible next experiment.

- Notebook: `experiments/kaggle_free_gpu_tinyasr_micro_v0_t4_smoke.ipynb` on branch `sovereign-tinyasr-student-distill-2026-12-30`.
- T4 precision recipe: FP16 enabled, BF16 disabled; one T4 only; 100-step scratch TDT smoke; no initialization checkpoint.
- It rebuilds the pinned public FLEURS 512 TRAIN / 128 DEV bundle per language, uses the committed exposure ledger, creates four 1024-token TRAIN-only tokenizers and validates the custom pruned TDT CUDA kernel before optimizer updates.
- CPU-only notebook contract workflow [#52819547366](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52819547366) passed; it accessed no GPU, data or model weights.
- **Actual Kaggle T4 training has not run.** No signed-in Kaggle profile / free GPU session is available in this execution. Do not claim a SOVEREIGN Micro-v0 checkpoint until the notebook is launched in a free Kaggle T4 session and a trained checkpoint is produced.

The 100-step 600M full-checkpoint packaging and 500-step comparison are documented in `docs/SOVEREIGN_CPU_TRAINING_ROUND2_RESULTS_2026-12-30.md` on the 600M research branch. The 100-step full checkpoint is an experimental fine-tune of the third-party base, not an independently trained SOVEREIGN architecture.

## Natural-speech source update — official IndicVoices v1 TRAIN prefix audit

A separate completed repository workflow [#52819705316](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52819705316) used AI4Bharat's own documented full-length archive URLs for the four official v1 TRAIN objects. The official dataset README explicitly publishes the object-store URL pattern and says these full-length audio archives are separately available for direct download; this route did not use the gated Hugging Face table endpoint. The source card declares CC BY 4.0 and attribution remains required.

The run selected a bounded, HMAC-ranked speaker sample, created an internal whole-speaker TRAIN/DEV holdout, audited audio paths and recording identity, and uploaded only 4 KB aggregate JSON reports. The job cleaned up the private audio, transcript and row-level manifest directory on exit. It did not access publisher VALID or TEST and did not start model training.

| Language | TRAIN clips | TRAIN speakers | Internal DEV clips | DEV speakers | TRAIN hours |
|---|---:|---:|---:|---:|---:|
| Assamese | 767 | 38 | 175 | 9 | 0.7770 |
| Bengali | 1,055 | 49 | 284 | 12 | 1.3325 |
| Hindi | 1,001 | 38 | 280 | 10 | 1.2000 |
| Odia | 218 | 13 | 15 | 3 | 0.2299 |
| **Total** | **3,041** | **138** | **754** | **34** | **3.5394** |

Aggregate sample totals were 3,795 source segment rows and 172 selected speakers across TRAIN+DEV. The manifest integrity audit passed: zero TRAIN/DEV speaker overlap, zero recording overlap, and zero source-audio-path overlap. No raw speaker IDs, HMAC values, transcripts, local paths or audio were emitted to the artifact.

**DEV readiness is blocked.** Assamese has only 9 internal DEV speakers and Odia only 3; project operational thresholds require at least 10 per language, and the very small Odia split (15 clips) is particularly insufficient. Bengali and Hindi meet the speaker-count threshold in this sample, but still need quality and matched model evaluation. No training or model selection was done on this sample.

The sample used only bounded official v1 TRAIN prefixes (a 512 MiB compressed budget with an Odia-weighted allocation). It is not the complete v1–v5 corpus and must not be described as the full IndicVoices dataset. Expand the source sample across more official incremental archive versions or a better recording/speaker draw before using an IndicVoices internal DEV split for early stopping or promotion. Keep this private-data preparation on the protected workflow; artifacts must remain aggregate-only.

### Follow-up: Odia-weighted official v1 TRAIN sample

A second private sample run [#52820024797](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52820024797) shifted more of the bounded 512 MiB prefix budget to Odia. It produced 2,575 source segment rows, 126 selected speakers, 1,994 TRAIN clips and 581 internal DEV clips across the four languages. The whole-speaker split and audio/recording integrity audit passed with zero TRAIN/DEV speaker, recording or source-path overlap. The readiness policy marked this sample **pilot-ready**, but **not promotion-ready**: the internal DEV speaker counts were Assamese 9, Bengali 7, Hindi 6 and Odia 4; each language remained below the 10-speaker / 100-clip / 0.5-hour promotion gates. Approximate TRAIN hours were Assamese 0.6756, Bengali 0.7101, Hindi 0.6344 and Odia 0.1872. Publisher VALID/TEST were not accessed; only aggregate reports were retained and the private sample directory was deleted by the workflow.

This shows that a small IndicVoices v1 natural-speech pilot can be assembled from official publisher-linked TRAIN archives, but DEV remains too small for final model selection. Do not conflate the pilot-ready status with promotion readiness or a competitive ASR score. Further coverage should target more independent speakers/recordings and later official archive versions while keeping all raw material private.
