# SOVEREIGN — second-round free CPU training results and next experiment

Date: 30 December 2026 (Asia/Kolkata)

## 1. IndicConformer 600M CTC-head, decoded 100-update run

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52590313129

- Official AI4Bharat IndicConformer 600M Hybrid RNNT/CTC checkpoint restored; pinned SHA-256 verified.
- 448 TRAIN and 224 DEV examples across 14 FLEURS languages (32/16 per language).
- 100 CPU optimizer updates; 5,773,825 CTC-head parameters trainable and 622,608,534 parameters frozen.
- Mean DEV CTC loss: 2.0691452723 → 2.0657648622.
- Greedy-decoded micro WER: 25.1680185% → 25.1680185%.
- Greedy-decoded micro CER: 13.5741653% → 13.5741653%.

Interpretation: the optimizer update is real, and CTC loss moved slightly, but greedy transcription metrics did not improve on this DEV sample. This is not a quality win.

## 2. IndicConformer 600M CTC-head, expanded 500-update run

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52590332676

- 896 TRAIN and 448 DEV examples across 14 FLEURS languages (64/32 per language).
- 500 CPU optimizer updates; only the CTC decoder/head was trainable.
- Mean DEV CTC loss: 2.0998917227 → 2.0830854454.
- Greedy-decoded micro WER: 25.8647332% → 25.8171877% (−0.047545 percentage points).
- Greedy-decoded micro CER: 14.2171938% → 14.2143724% (−0.002821 percentage points).
- All 448 DEV examples had valid CTC alignments.
- The publisher TEST split was not accessed. The historical exposure ledger excluded 775 prior validation hashes and 200 publisher TEST hashes.

Interpretation: after five times as many updates and twice as many TRAIN examples as the first decoded run, the head-only update produced only a very small WER/CER change. This motivates a carefully bounded final-encoder-block experiment rather than simply increasing CTC-head-only steps.

## 3. Whisper-Tiny, expanded four-language CPU run

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52590394841

- Base: `openai/whisper-tiny`, pinned revision `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`, approximately 37.8M parameters.
- Languages: Assamese, Bengali, Hindi and Odia.
- 2,048 TRAIN and 512 DEV clips (512/128 per language).
- 640 optimizer updates on CPU.
- Macro WER: 122.3846562% → 91.1995012% (−31.1851551 percentage points).
- Macro CER: 146.1503114% → 74.0817945% (−72.0685169 percentage points).
- Micro WER: 122.0823341% → 90.3876898%.
- Micro CER: 146.2399459% → 74.3420881%.
- Per-language WER: Assamese 118.27% → 96.12%; Bengali 126.53% → 94.03%; Hindi 116.74% → 75.58%; Odia 128.01% → 99.07%.

Interpretation: this is a clear learning signal, but the absolute error rates remain too high for deployment. Odia requires a newly initialized `<|or|>` token because Whisper-Tiny does not have a pretrained Odia language token. No publisher TEST evaluation or speaker-cluster confidence interval is claimed.

## 4. Next experiment: final encoder block + CTC head

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions

The next isolated pilot trains only:
- The CTC decoder/head, using learning rate `1e-5`.
- The final Conformer encoder block, using learning rate `5e-7`.

The remaining encoder layers and the RNNT path remain frozen. The pilot requests 100 optimizer updates using 896 TRAIN / 448 DEV examples from the same pinned FLEURS14 revision and the unchanged hash-based exclusion ledger. It verifies the official base checkpoint SHA-256 before loading. The output is an adapter containing only the CTC head and final encoder block, plus numerical metrics and data counts.

The purpose is to test whether limited acoustic representation adaptation improves greedy DEV WER/CER without the cost and instability of full 600M training. This is not full encoder or full-model fine-tuning.

## 5. Evaluation and release boundaries

- FLEURS publisher TRAIN and VALIDATION only; publisher TEST is not loaded.
- Prior exposed validation and publisher TEST audio identities remain excluded by the committed hash ledger.
- No audio or transcript text is uploaded in workflow artifacts.
- All experiments use free GitHub-hosted CPU runners; no paid GPU job is submitted.
- All adapters are experimental and separate from the protected checkpoint.
- No adapter is eligible for release promotion without independent, broader, speaker-disjoint evaluation and a reproducible inference integration.

These are engineering and development results, not evidence of broad multilingual or conversational superiority.

## 6. Expanded final-encoder-block + CTC-head CPU adaptation — 500-update round launched

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52810877255

- Triggered 30 December 2026 on the isolated `sovereign-600m-last-block-cpu-2026-12-30` branch.
- Requests the maximum allowed 500 optimizer updates (the training script enforces a hard upper limit of 500).
- Reloads the same checksum-pinned 600M base checkpoint; this is a fresh 500-update adaptation, **not** a continuation from the prior 100-update adapter.
- Reuses the same 896 TRAIN / 448 DEV FLEURS14 sample (64 / 32 per language), same seed, same historical validation/TEST exposure exclusion ledger, and same per-component learning rates (CTC head 1e-5; final encoder block 5e-7).
- All other encoder blocks and the RNNT path remain frozen. The output is an experimental adapter, not a standalone replacement model.
- The run was observed as `queued` after creation. No score or completion claim is made here until the Actions run finishes.
- Publisher TEST remains forbidden and no raw audio/transcripts are uploaded.

This experiment tests whether a larger bounded update budget can improve the all-language CTC adaptation beyond the 100-step result. Promotion still requires per-language non-regression and independent natural-speech confirmation; a lower aggregate WER alone is not sufficient.

## 7. Full-checkpoint packaging gate prepared

The training workflow saves a compact adapter rather than reserializing the full 600M model. To avoid leaving a successful experiment as an un-loadable adapter-only artifact, the branch now contains:

- `experiments/merge_indicconformer_600m_adapter.py`: verifies the pinned base SHA-256, source-run summary, adapter SHA-256, exact adapter format and encoder layer count; strictly loads only the CTC decoder and final encoder block; saves a full NeMo `.nemo` checkpoint; reloads it and verifies the adapter tensors are byte-for-byte equal at the tensor level.
- `experiments/test_merge_indicconformer_600m_adapter.py`: synthetic tests for strict state loading, base/format/layer checks, reload equality and refusal when publisher TEST access is reported.
- `.github/workflows/sovereign-600m-merge-tests.yml`: free CPU synthetic tests only; it does not download the 600M checkpoint or speech data.

The synthetic merge tests completed successfully in [workflow run 52814836955](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52814836955); its final job cleanup was still running at the time of this note. The full-checkpoint packaging itself has **not** run yet. It will be attempted only after the 500-update training run #52810877255 succeeds and its adapter artifact is available.

Packaging does not change the scientific interpretation: the output would be a full, SOVEREIGN fine-tuned checkpoint based on the third-party AI4Bharat IndicConformer-600M architecture and weights. It is not a from-scratch SOVEREIGN model and remains promotion-ineligible until per-language and independent natural-speech gates pass.

The corresponding packaging workflow is prepared at `.github/workflows/sovereign-600m-merge-candidate.yml`. It is set to package the earlier **100-update adapter from run `52677736017`**, because that run has the best current four-target macro WER point estimate (16.3227% versus 16.3577% after 500 updates). It downloads that adapter artifact, re-downloads and verifies the exact 600M base checkpoint, merges the two trained components, reloads the resulting `.nemo` file to verify adapter tensors, and uploads the full candidate plus a provenance manifest. Its push trigger is intentionally gated behind the exact commit message `RUN SOVEREIGN MERGE 600M ADAPTER`; it has not been triggered yet.

## 8. Actual 500-update result — completed

Workflow: [GitHub Actions run 52810877255](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52810877255)  
Artifact: `sovereign-600m-last-block-cpu-pilot`, ID `18267501649` (adapter, numerical summary and split-count summaries only).

The run completed **500/500 optimizer updates** on free GitHub-hosted CPU in 770.2 seconds. It used the pinned 600M checkpoint, 896 TRAIN / 448 DEV examples across the 14 supported FLEURS configurations. The exact trainable parameter count is **30,981,633** (CTC head plus final encoder block); 597,400,726 parameters remained frozen. It did not access publisher TEST.

### Four SOVEREIGN priority languages

The four-language macro below is the unweighted mean over Assamese, Bengali, Hindi and Odia only.

| Language | Base WER | 500-step WER | Change | Base CER | 500-step CER |
|---|---:|---:|---:|---:|---:|
| Assamese | 18.88% | 19.36% | +0.48 pp | 6.25% | 6.37% |
| Bengali | 15.81% | 14.39% | −1.42 pp | 5.19% | 5.14% |
| Hindi | 10.84% | 10.23% | −0.61 pp | 4.79% | 4.60% |
| Odia | 21.95% | 21.45% | −0.50 pp | 7.46% | 7.30% |
| **Four-language macro** | **16.87%** | **16.36%** | **−0.51 pp** | **5.92%** | **5.85%** |

This is a small development-sample signal, with only 32 DEV clips/language and no paired uncertainty interval computed. Assamese regressed, so the aggregate change is not an all-language win.

### Cross-language guardrail

Across all 14 benchmark languages (448 DEV examples), micro WER moved **25.8647% → 25.9242%** and micro CER **14.2172% → 14.2877%**—both slightly worse. CTC loss improved from 2.0999 to 1.9750, but the lower loss did not translate into a global recognition-quality gain.

### More updates did not improve the best macro point estimate

The earlier 100-update run [#52677736017](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52677736017) used the same pinned base, split sample and seed. Its four-language priority macro was 16.3227% WER / 5.8029% CER, compared with 16.3577% / 5.8542% after 500 updates. The 500-step model is therefore not the preferred candidate by these point estimates; the longer run improved Bengali more but gave back some Odia improvement.

**Decision:** keep both adapters as research artifacts, package the 100-step adapter as the best measured four-language point-estimate candidate, and do not promote either model. The 500-step run is a useful negative control against simply increasing the update budget. Both remain adapters on the third-party 600M base, not independently trained SOVEREIGN architectures. Independent speaker-disjoint natural-speech confirmation is still missing.

## 9. Full 100-step research checkpoint packaged and reload-verified

Packaging workflow: [GitHub Actions run 52816592841](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52816592841)  
Artifact: [`sovereign-indicconformer-600m-merged-100step-research-candidate`, ID 18266554551](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52816592841/artifacts/18266554551)

The workflow:
- Retrieved the 100-step adapter from successful source run #52677736017 (the best current four-priority-language macro point estimate).
- Verified the source summary, adapter SHA-256 and publisher TEST exclusion.
- Re-downloaded the pinned base and verified SHA-256 `5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426`.
- Strictly loaded the CTC decoder and final encoder block into the base.
- Saved the full NeMo checkpoint, restored the saved `.nemo` file, and verified all adapter tensors matched exactly after reload.
- Uploaded the full candidate checkpoint and JSON provenance manifest.

| Field | Verified value |
|---|---|
| File | `sovereign_indicconformer_600m_ctc_merged.nemo` |
| Size | 2,519,951,360 bytes |
| SHA-256 | `40a08df615ef84670ded485a546ed710159ef64d3d29989b6b8333d8e31316bf` |
| Base SHA-256 | `5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426` |
| Adapter SHA-256 | `5477b6b4536795801d4711664d4d46843ebb85ebb425a6544829fed709929778` |
| CTC state tensors | 2 |
| Final encoder block tensors | 40 |
| State load | Strict |
| Reload verification | Exact adapter tensor equality |
| Source optimizer updates | 100 |
| Publisher TEST accessed | No |
| Promotion eligible | No |

This is now a full, reloadable experimental checkpoint artifact rather than a detached adapter. It is still a **SOVEREIGN fine-tune of the third-party AI4Bharat IndicConformer-600M base**, not a from-scratch SOVEREIGN acoustic architecture. It retains the original base size and has not been shown to improve natural conversational speech. The measured per-language table and Assamese regression in the original 100-step report remain the controlling quality evidence; this packaging step itself does not change accuracy.
