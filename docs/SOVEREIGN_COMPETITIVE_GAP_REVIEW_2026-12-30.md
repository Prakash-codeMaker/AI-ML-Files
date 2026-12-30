# SOVEREIGN competitive gap review — 30 December 2026

**Mission:** build an independently owned ASR model family that is measurably better than the strongest practical competitors on real Indian speech, while offering deployable offline/streaming profiles. Four-language work (Assamese, Bengali, Hindi and Odia) is the first controlled milestone, not the final coverage claim.

**Decision:** SOVEREIGN has credible evaluation, teacher and data-engineering infrastructure. It does **not** yet have a competitive SOVEREIGN-owned student. The failed CPU GRU/CTC pilot rules out scaling that architecture/training recipe. The next serious path is a strong pretrained Indic foundation fine-tuned on verified speaker-diverse data, followed by distillation into a smaller offline student.

## 1. What we have actually demonstrated

### Strong matched read-speech challenger result — TinyASR vs local baselines

Corrected matched FLEURS validation run [52687298447](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52687298447), 120 clips (30 per language), identical audio/references:

| System | Four-language macro WER | Macro CER |
|---|---:|---:|
| TinyASR INT4 | 17.53% | 5.98% |
| IndicConformer 600M third-party INT8 CTC | 19.47% | 6.83% |
| Pravega beam + LM | 20.75% | 6.81% |

TinyASR improved over Pravega by 3.22 WER percentage points; the paired sentence-group 95% interval was +0.87 to +5.17 pp. The interval against IndicConformer CTC included zero. FLEURS is read speech; its current schema does not provide stable speaker IDs, so sentence-group confidence intervals are weaker than speaker-cluster evidence. Hindi remained a weakness: TinyASR WER/CER 14.67/9.92% versus IndicConformer 14.04/6.25%.

### Larger speaker-grouped read-speech challenger result — TinyASR vs Pravega

Run [52717296674](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52717296674) evaluated 454 Common Voice 19 clips from 287 speakers, matched across the systems:

| System | Macro WER | Macro CER |
|---|---:|---:|
| TinyASR INT4 | 20.84% | 13.64% |
| Pravega beam + LM | 25.25% | 14.90% |

The paired speaker-cluster WER improvement was +4.41 pp (95% CI +2.64 to +6.38 pp), with TinyASR around 9.17× faster on that CPU runner. This is encouraging speaker-grouped evidence, but it is a **publisher TEST split from a mirror** and is now consumed for this candidate. It is not a training/tuning source, not a natural-conversation test, and does not prove superiority over current Indic models or hosted services.

### Assamese-only natural-source evidence

A 1,000-utterance Assamese independent evaluation found TinyASR WER 23.03% vs Pravega 23.99%, but CER 7.45% vs 7.26%. Speaker disjointness was not verified. This is a modest WER signal with a CER trade-off, not proof of general field robustness. That test is consumed.

### Completed speaker-grouped contextual speech comparison

The completed matched IndicContextEval CPU pilot [run 52721515888](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52721515888), with privacy-preserving artifact [18230489804](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52721515888/artifacts/18230489804), compared 5 systems on 228 segments from 79 speakers: Bengali 89/30 speakers, Hindi 81/30, Odia 58/19. The sample includes Read and Extempore speech and native/code-mixed slices. It is evaluation-only and does not include Assamese.

| System | Macro native WER | Macro native CER | Mean latency |
|---|---:|---:|---:|
| Pravega beam + LM | 18.30% | 5.47% | 3.76 sec |
| IndicConformer INT8 CTC | 17.78% | **5.02%** | 2.02 sec |
| IndicConformer INT8 RNNT | **17.06%** | 5.11% | 2.23 sec |
| SraVaani community GGUF Q8 | 24.02% | 17.06% | 2.50 sec |
| Telegram TinyASR INT4 | 20.98% | 11.21% | **0.89 sec** |

Paired speaker-cluster bootstrap (2,000 replicates), improvement positive when better than Pravega:
- IndicConformer RNNT: +1.26 pp; 95% CI +0.42 to +2.08 pp. Supported aggregate WER improvement.
- IndicConformer CTC: +0.50 pp; 95% CI −0.39 to +1.37 pp. Interval includes zero.
- TinyASR INT4: −2.68 pp; 95% CI −4.62 to −0.98 pp. Significantly worse aggregate WER despite being ~4.2× faster than Pravega.
- SraVaani Q8 GGUF: −5.73 pp; 95% CI −7.44 to −4.00 pp. This is a community quantized conversion, not the official model.

Language diagnosis:
- RNNT beats Pravega on Bengali (15.19% vs 17.54%) and Hindi (14.34% vs 16.31%), but is slightly worse on Odia (21.65% vs 21.04%); Odia's interval crosses zero.
- TinyASR is slightly better on Bengali (15.68% vs 17.54%), but Hindi is a major regression (25.00% vs 16.31%) and Odia is also worse (22.26% vs 21.04%).
- TinyASR code-mixed subset native WER is 24.33% vs 15.52% native-only; RNNT is 18.30% vs 13.11%, so code-mixing remains a common gap.

**Decision:** use IndicConformer RNNT as the strongest tested accuracy starting point for the contextual Bengali/Hindi/Odia track; retain CTC as a latency/CER ablation; treat TinyASR as a speed/compression reference only, not the accuracy teacher for Hindi or the flagship. Prioritise verified Odia extempore/code-mixed gold and tokenizer/decoder diagnostics. Do not promote any system from this small selected subset: it has no Assamese, is not a full conversational turn-taking benchmark, and must be confirmed on a fresh speaker-disjoint DEV set.

### Latest completed four-language FLEURS baseline replication

The corrected CPU run [52726797181](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52726797181) completed successfully with 30 clips/language, 120 total, on pinned FLEURS VALIDATION. Pravega macro WER/CER was 20.75%/6.81%. The community SraVaani INT8 conversion scored Bengali 23.83% and Hindi 16.88% (only these two languages are supported by that conversion in this runner); its paired shared-language WER difference vs Pravega was −1.64 pp with sentence-group 95% CI −3.99 to +0.64 pp. Omnilingual CTC 300M macro WER was 43.08%; Whisper Large-v3 Turbo scored 81.89% micro WER on its three covered languages in this particular pinned setup. FLEURS has no stable speaker IDs, so all uncertainty intervals are sentence-group rather than speaker-cluster. This is a controlled read-speech development replication, not evidence on natural conversation, and it does not score TinyASR or official SraVaani 1.5 in that run.

### The owned-student experiment failed

The real free-CPU Micro CTC pilot [run 52715511879](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52715511879) successfully trained and saved a small GRU/character-CTC checkpoint. It does **not** work as an ASR model: validation WER and CER were 100% in all four languages. Falling training loss was not a useful recognition result.

This experiment was still useful: it proved a teacher-consensus-to-optimizer pipeline can execute and produced a measured checkpoint. It did **not** validate the architecture, prove distillation, or move us closer to a production recognizer by quality. Do not scale this CTC/GRU recipe.

### Partial 600M fine-tuning control

The frozen-base vs last-encoder-block/CTC adapter experiment [run 52677736017](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52677736017) moved FLEURS macro WER from 16.87% to 16.32% and macro CER 5.92% to 5.80% in its small DEV screen. Assamese regressed from 18.88% to 19.36%; the run marked itself not promotion-eligible. This is a useful warm-start signal, not an acceptable finished model, and the ~124 MB adapter still requires the 2.52 GB base checkpoint.

### 600M foundation and free-GPU readiness

The 600M route is farther along than a generic plan:
- Official AI4Bharat IndicConformer-600M `.nemo` checkpoint: 2,519,951,360 bytes; SHA-256 `5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426`. The source archive was verified and restored successfully using the pinned AI4Bharat NeMo fork in CPU smoke [run 52579206741](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52579206741). Restore confirmed 628,382,359 parameters and finite synthetic RNNT/CTC forwards. It did not load real audio, compute gradients, or train.
- Strict FLEURS14 public TRAIN/VALID staging succeeded [run 52585732308](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52585732308): 350 TRAIN + 70 VALID examples over 14 languages (25/5 per language), about 1.1543 TRAIN hours + 0.2448 VALID hours. Historical validation/TEST audio hashes were excluded; staged TRAIN/VALID audio hashes were disjoint; publisher TEST audio/text was never read.
- The expanded GPU training guards pass 17/17 tests, and the Kaggle/provider-neutral notebooks have valid JSON and compilable code cells [run 52586430260](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52586430260). The notebook prepares a bounded 100 TRAIN + 20 DEV per language smoke (1,400/280 across 14 languages), with encoder frozen, one GPU, batch 1, accumulation 16, learning rate 1e-5 and 100 updates. It measures untouched-base DEV WER before fine-tuning and adapted WER after.
- **No GPU optimizer update has run.** The same training-preflight run explicitly reported `kaggle_api_credentials=missing`. There is no Kaggle session attached to the connected tools, and no Lightning credit balance/free Studio session is verified. No paid GPU job has been started. The exact launch notebook and alternatives are in [the free-compute execution plan](SOVEREIGN_FREE_COMPUTE_EXECUTION_OPTIONS_2026-12-29.md).

This FLEURS14 smoke is only a 14-language read-speech engineering check. It is not the four-language natural-speech gold corpus and cannot prove conversational superiority. If the 600M base is improved, the next step is a speaker-grouped natural-speech fine-tune/evaluation, not promotion from this smoke.

## 2. The real frontier — do not confuse publisher results with our results

| Competitor | Why it matters | Evidence status in SOVEREIGN |
|---|---|---|
| IndicConformer-600M | In a 2026 speaker-disjoint IndicVoices study on Assamese, Bengali, Hindi and Odia, the unfine-tuned 600M model was the strongest overall in-domain reference among the study's eight systems. | Our small third-party INT8 CTC/RNNT export is tested; official checkpoint and paper protocol are not yet reproduced. |
| SraVaani 1.5 official | 458M multilingual FastConformer/TDT system, 67 languages including all four pilot languages; MIT, with a gated Hugging Face download. Strong CPU/mobile deployment candidate. | Official pinned CPU adapter and manual-only workflow are implemented; all synthetic regression/unit tests passed. The gated official checkpoint has not yet been downloaded or scored. Third-party INT8/GGUF conversions are not substitutes. Publisher's multi-set 20.1% 18-language WER average is not a SOVEREIGN matched result. |
| Indic-Transcribe Core | 1.2B Indic model with native script, code-switching and language ID. Publisher's Voice of India table reports average OIWER 8.7 across 15 listed languages. | Not reproduced. Gated and Indic Open Model License v1 has conditional/share-alike/API restrictions; full terms review required. Do not use for a closed-source base without legal clearance. |
| Indic-Transcribe Flex | Similar family with native/mixed/romanized modes; publisher average OIWER 11.3. | Not reproduced; separate mode-specific tests required. |
| Sarvam Saaras V4 | Current hosted Indic ASR service with 23 languages, five output modes, batch and streaming, code-switching and keyterm prompting. | Same-audio adapter and manual-only workflow are implemented; native `transcribe` mode is used for clean FLEURS references and all clips are preflighted at 30 seconds. No SOVEREIGN API request has been made. Published estimate: ~₹11.72 for the 120-clip screen before taxes. Requires an API key and explicit audio-transfer/billing approval. |
| Google Gemini Transcribe 1 | Newest dedicated Google batch ASR generation released in December 2026; supports all four target languages, though Assamese, Bengali and Odia are marked experimental. | Adapter and regression tests are implemented; no real API requests yet. Google documents US/EU regions and VERBATIM mode. The existing 120-clip screen is estimated at about US$0.077, not a charge incurred. Requires credential and explicit paid hosted-audio call. |
| Gemini 3.5 Transcribe | Previous-generation hosted Google comparator. | Adapter retained as secondary; not the current Google frontier. |
| Phi-4-Multimodal-Instruct | In the 2026 speaker-disjoint AACL study, the fine-tuned version was the strongest evaluated audio-language model on three of four target languages. | Paper-reported; not reproduced in our environment. Model weights are large and fine-tuning requires GPU. |
| Qwen2-Audio-7B-Instruct | Competitive fine-tuned audio-language model in that study. | HF base card does not establish zero-shot Indic quality; reproduce fine-tuning before calling it a four-language baseline. |
| Telegram TinyASR INT4 | Excellent small CPU challenger against Pravega on the matched read-speech samples; very fast. | Reproduced on FLEURS and Common Voice; current weight-license metadata conflicts with pinned README (Apache vs GPL-3.0-or-later). Keep research-only; do not redistribute/package until clarified. |
| Whisper / Omnilingual ASR / Qwen3-ASR / BuzzASR | Broad coverage and specialist/global sanity checks. | Selected variants have CPU benchmark infrastructure; run only where exact model language coverage and matched task make the comparison meaningful. |

**Important benchmark distinction:** Voice of India OIWER, FLEURS strict WER/CER, Common Voice strict WER/CER, and speaker-disjoint multi-domain WER are not interchangeable. A leaderboard claim cannot be copied into our scorecard without reproducing the same recordings, references, normalizer and task.

Key research reference: Mahapatra & Jana, *Towards Robust ASR for Indian Languages: Evaluating Traditional Speech Recognition Architectures and Large Audio-Language Models*, AACL-IJCNLP 2026: https://aclanthology.org/2026.aacl-srw.38/

## 3. The training strategy reset

### Track A — high-accuracy SOVEREIGN flagship

1. Treat official IndicConformer-600M as the first strong warm-start candidate because it is a demonstrated in-domain reference in the speaker-disjoint study and already has a hybrid CTC/RNNT structure.
2. Obtain lawful, speaker-audited training speech, anchored by IndicVoices and supplemented by VAANI/Kathbath/Numo only after exact licensing, revision, source lineage, audio linkage and duplicate checks.
3. Fine-tune with per-language and per-domain balance, broad-domain replay, code-switch handling and transcript provenance. Keep CTC and RNNT branches/decoders as separate ablations.
4. Train on verified human gold first. Add teacher pseudo-labels only on TRAIN; teacher disagreement is a review signal, not ground truth.
5. Run at least three seeds and evaluate on speaker-disjoint DEV for all languages and all conditions. Keep publisher TEST locked.

### Track B — compact offline SOVEREIGN student

1. Only start from a teacher/foundation that has passed Track A on held-out speech.
2. Compare full fine-tuning, adapter/LoRA/partial encoder adaptation, and teacher sequence distillation as separate controlled ablations.
3. The PR18 Zapformer-v10/TDT Micro-v0 remains a candidate, but its configuration is a hypothesis until trained.
4. Preserve language-specific tokenizer/decoder correctness; do not merge Hindi Zipformer weights into a Zapformer checkpoint.
5. Use teacher consensus for sequence targets, then test actual model quality. Only add logit-KL where accessible teacher logits and student token prefixes are aligned.
6. Apply QAT/INT4 only after float quality passes. Measure actual exported pack size, peak RAM, cold start, CPU RTF, streaming latency and per-language quality.

### Why this is the right reset

The 100%-WER CTC/GRU result shows that small-data training from scratch is not a shortcut to a capable Indic acoustic model. We have already demonstrated a strong pretrained 600M base and a useful partial-adaptation control. The rational next experiment is to improve the strong model on larger verified natural speech, then compress that proven behavior. We should not spend compute scaling the failed GRU architecture.

## 4. Dataset state and immediate acquisition priorities

| Source | Four-language coverage | Role | Current state |
|---|---|---|---|
| IndicVoices | Assamese, Bengali, Hindi, Odia | Primary natural read/extempore/conversational data anchor | Gated; repo metadata/configs inspected, no corpus downloaded or speaker audit completed |
| VAANI transcription-part | Publisher reports all four | Complementary spontaneous/image-prompted transcribed data | Gated; coverage/config matrix and source join require verification |
| Kathbath | Bengali, Hindi, Odia; no Assamese | Human-labelled supervised supplement, 1,684 h across 12 languages | Gated; Hub metadata says CC BY 4.0 but README prose describes CC0 packaging and IndicCorp-derived text; rights need clarification |
| Numo Indic Speech | Bengali, Hindi; no Assamese/Odia | Large 3,845.5 h scripted read-speech supplement, stable speaker IDs and audio hashes | Gated; one data split must be partitioned speaker-wise; not a natural conversation set |
| Common Voice 28 | All four | Scripted read-speech development and supplemental training | MCD access required; Hindi runner prepared but no downloaded archive/evaluation |
| FLEURS | All four | Controlled evaluation and pipeline checks | Existing benchmark runs complete |
| Indic DiarBench | All four | One-time natural multi-speaker held-out test | One-time test stream opened and failed annotation validation before ASR inference; no scores, do not reuse |
| NortheastBench Assamese | Assamese | Additional field-style evaluation | One-time test already consumed; never use for tuning or training |

All four primary sources remain subject to immutable revision and license verification. No private credentials, raw audio, transcripts, speaker IDs or per-record predictions are stored in public GitHub artifacts. No publisher TEST split may be reused for training, pseudo-labeling, routing or checkpoint selection.

## 5. What is blocking a genuine frontier-quality SOVEREIGN model

1. **Data volume and coverage:** small FLEURS14 read-speech TRAIN/DEV smoke data is staged, but there is no verified, locally staged, speaker-grouped natural-speech gold manifest across all four target languages yet. The largest natural-speech sources are gated.
2. **Training quality:** the one real from-scratch toy student failed; only a partial fine-tune has shown a small non-promotable gain.
3. **Compute:** the 600M fine-tuning notebook and safeguards are ready, but the Kaggle API credential preflight reported missing credentials and no free GPU session is connected. GitHub CPU runners cannot perform full TDT/Zapformer or 600M GPU fine-tuning. No paid GPU budget has been authorized.
4. **External parity:** official SraVaani 1.5, Indic-Transcribe, Saaras V4 and current Gemini Transcribe 1 still lack SOVEREIGN same-audio measurements. The official SraVaani CPU path is ready but the gated download is not yet confirmed; hosted Saaras/Gemini remain manual opt-in. The community SraVaani GGUF/INT8 conversions are not substitutes for the official checkpoint.
5. **Benchmark breadth:** four languages first; the 22-language North Star is still a later, larger release gate.

Gated datasets, hosted APIs and GPU compute are distinct dependencies: a model gate is an account-holder permission; external API inference sends audio off-device and may bill; GPU fine-tuning requires a compute allocation. Do not silently accept terms, upload private audio or spend money.

## 6. Execution order — no more architecture churn

1. Use the completed IndicContextEval × TinyASR and FLEURS artifacts to reset model priorities: RNNT is the best tested contextual accuracy path; TinyASR is the compact speed reference with a Hindi failure. Reproduce both results on a fresh speaker-disjoint natural-speech DEV set.
2. Keep PR #20's local speaker-HMAC/data auditor and expand it to every source. Resolve IndicVoices/VAANI/Kathbath/Numo exact gated status and immutable revisions; do not assume OAuth identity means gate approval.
3. Acquire only the four target-language portions needed first. Validate audio/text decoding, task mix, speaker overlap and cross-corpus duplicates before merging manifests.
4. Run official SraVaani 1.5 on the fixed matched four-language screen after gate acceptance and secure HF_TOKEN availability; reproduce official IndicConformer-600M separately. Add Indic-Transcribe Core only after terms review; run Saaras V4/Gemini Transcribe 1 only after hosted audio transfer and billing are explicitly approved.
5. Freeze a speaker-disjoint natural DEV set before model tuning; report per-language strict WER/CER and recording/speaker-cluster confidence intervals, alongside read, extempore, conversational, code-switch and noisy conditions.
6. Fine-tune the best legally usable foundation with gold speech and controlled pseudo-label ablations. Establish the flagship quality win before compressing.
7. Distil/quantize that validated flagship into the compact CPU student; promote only if all four languages stay within predeclared margins and size/latency are measured.

## 7. Current branch/run links

- North Star / competitive research PR: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/4
- Dataset acquisition and local speaker-safe audit PR: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/20
- TinyASR speaker-grouped IndicContextEval PR: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/21
- Current FLEURS CPU validation run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52722074231
- Current TinyASR speaker-grouped run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52721515888
- Completed failed-to-be-useful-from-scratch CTC pilot artifact/run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52715511879

### New matched 120M CPU result — IndicConformer-120M vs Pravega

A separate completed direct CPU run [52800461241](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52800461241) evaluated the existing IndicConformer-120M CTC ONNX checkpoint on the same 120 FLEURS validation clips (30 per language). It reduced macro WER from 20.75% to 18.44% (−2.32 pp; about 11.2% relative), macro CER from 6.81% to 5.98% (−0.83 pp), and mean clip latency from 2.74 s to 0.94 s (~2.92× faster) versus Pravega.

| Language | Pravega WER | IndicConformer-120M WER | WER improvement |
|---|---:|---:|---:|
| Assamese | 21.79% | 21.98% | −0.18 pp |
| Bengali | 21.50% | 19.16% | +2.34 pp |
| Hindi | 15.93% | 13.09% | +2.84 pp |
| Odia | 23.79% | 19.52% | +4.27 pp |

Cross-run context: the prior matched FLEURS screen recorded TinyASR INT4 at 17.53% and IndicConformer 600M INT8 CTC at 19.47%. Thus 120M is 1.03 pp better than that 600M CTC result, but 0.91 pp behind TinyASR; these are prior-run comparisons, not a new joint interval. TinyASR remains research-only pending resolution of its license metadata. Paired sentence-group bootstrap (5,000 replicates) estimated +2.32 pp macro WER improvement (95% interval +0.66 to +4.03 pp). The Assamese estimate is slightly negative; its interval is wide (−4.29 to +3.93 pp). FLEURS provides no reliable speaker IDs in this converted sample, so these are not speaker-cluster intervals. This is a read-speech development result, not conversational evidence and not a SOVEREIGN-owned or newly trained model.

**Decision:** add IndicConformer-120M CTC to the four-language read-speech baseline/candidate set. Do not replace the strongest speaker-grouped contextual RNNT baseline or declare a SOVEREIGN model win from this result. Next gate remains fresh, locked, speaker-disjoint natural speech, with Assamese non-regression measured explicitly. Full per-language WER/CER, latency and protocol are in [the detailed result record](SOVEREIGN_INDICCONFORMER_120M_FLEURS_VALIDATION_RESULTS_2026-12-30.md).

**Release rule:** SOVEREIGN is not declared better than Gemini, Saaras, Indic-Transcribe, SraVaani or Telegram TinyASR until a dated, same-audio comparison on the appropriate speaker-disjoint natural-speech track supports that statement. The goal remains to win, not to overclaim.
