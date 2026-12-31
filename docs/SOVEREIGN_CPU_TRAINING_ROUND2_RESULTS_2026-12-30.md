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

## 6. Expanded final-encoder-block + CTC-head CPU adaptation — 500-update round completed

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52810877255  
Artifact: `sovereign-600m-last-block-cpu-pilot` (adapter SHA-256 `7750926dd23cde05d51ca69ebbe6548ebdf5e92382117fc070c74456daa2fbf4`).

- Completed all **500 optimizer updates** on a free GitHub-hosted CPU runner in **770.217 seconds**.
- Used the same checksum-pinned 600M base, 896 TRAIN / 448 DEV FLEURS14 sample, seed, historical exposure ledger and learning rates as the earlier 100-step round.
- The base checkpoint SHA-256 was `5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426`.
- Updated only the CTC decoder/head and final Conformer encoder block (layer 23 of 24); the other encoder blocks and RNNT path remained frozen.
- All 448 DEV examples had valid CTC alignments; no publisher TEST data was accessed.
- Adapter payload: 123,949,244 bytes (about 118.16 MiB), containing 5,773,825 CTC-head parameters and 25,209,857 final-encoder-block parameters. It still requires the 2.52 GB third-party base checkpoint.

### Same-sample four-language target results

| Metric | Frozen base | 100 updates | 500 updates |
|---|---:|---:|---:|
| Target macro WER (as/bn/hi/or) | 16.87% | **16.32%** | 16.36% |
| Target macro CER (as/bn/hi/or) | 5.92% | **5.80%** | 5.85% |
| Fourteen-language micro WER | 25.86% | 25.95% | 25.92% |
| Fourteen-language micro CER | 14.22% | 14.25% | 14.29% |

Per-language WER (base → 500 updates): Assamese 18.88 → 19.36% (regression); Bengali 15.81 → 14.39%; Hindi 10.84 → 10.23%; Odia 21.95 → 21.45%.

**Decision:** the 500-step run did not beat the earlier 100-step adapter on the four-language target macro. Both adapters lower target macro WER compared with the frozen base, but both raise the 14-language micro WER, and both regress on Assamese. The 500-step CTC loss reduction does not translate into a broad micro-WER gain. Keep the 500-step adapter as a reproducible experimental artifact; do not promote it or keep increasing steps as the primary strategy.

The independent strict adapter restore/replay validation passed against this saved artifact (workflow #52899783293; see section 7). It proves packaging/reproducibility only and does not turn this development DEV result into independent test evidence.

## 7. Full-checkpoint packaging and independent restore replay

### Full checkpoint packaging — passed

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52819496756  
Artifact: `sovereign-indicconformer-600m-merged-500step-research-candidate` (artifact ID `18269372468`).

- Packaging restored the exact base checkpoint, applied the 500-update adapter with strict state-dict loading, saved a full NeMo `.nemo` file, reloaded it, and verified that the CTC-head and final-encoder-block tensors exactly match the original adapter.
- Full checkpoint file: `sovereign_indicconformer_600m_ctc_merged.nemo`; 2,519,951,360 bytes.
- Full checkpoint SHA-256: `64d8b39f23d69f8a3ec4ff895b4ba0492a037977b50535c87bea25e7fedbef07`.
- Base SHA-256: `5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426`.
- Adapter SHA-256: `7750926dd23cde05d51ca69ebbe6548ebdf5e92382117fc070c74456daa2fbf4`.
- Strict-load report: 2 CTC decoder tensors and 40 final encoder block tensors; layer 23 of 24.
- The packaged file is an experimental full-checkpoint form of a third-party-base fine-tune. It is not an independently trained architecture and `promotion_eligible=false` remains enforced.
- No publisher TEST data was accessed.

### Independent restore/replay — passed

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52899783293  
Aggregate-only artifact: `sovereign-600m-adapter-restore-validation` (artifact ID `18302579297`).

- The first replay attempt (#52819319925) stopped before model evaluation because of a standalone import-path defect. The import was fixed and the new workflow completed successfully.
- The workflow downloaded the saved 500-update adapter artifact, verified the adapter checksum and pinned base checkpoint checksum, regenerated the same bounded TRAIN/DEV manifests under the exclusion ledger, restored the base and adapter, and scored all 448 DEV examples.
- Restored-versus-training-summary micro WER: **25.9241649828% vs 25.9241649828%** (absolute difference 0.0 p.p.).
- Restored-versus-training-summary micro CER: **14.2877295940% vs 14.2877295940%** (absolute difference 0.0 p.p.).
- All 14 per-language WER and CER pairs reproduced exactly to the stored precision; mismatch list was empty.
- The replay confirmed the same 500 updates, base SHA-256 `5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426`, adapter SHA-256 `7750926dd23cde05d51ca69ebbe6548ebdf5e92382117fc070c74456daa2fbf4`, 896 TRAIN / 448 DEV rows, historical exclusion of 775 validation and 200 publisher TEST exposures, and no publisher TEST access.
- Audio/transcripts were not logged or exported. The replay artifact contains aggregate metrics and provenance only.

**Interpretation:** The saved adapter is reproducibly loadable and produces the exact same DEV metrics after export, restore and replay. This validates artifact integrity and deterministic replay; it does not add a new test set, independent speakers, natural conversational speech, or generalization evidence. `promotion_eligible=false` remains enforced.
