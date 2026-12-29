# SOVEREIGN Frontier Research Strategy
**Date:** 2026-12-29  
**Status:** Research strategy and experiment contract; no model-quality claim is made by this document.

## Mission

Build a genuinely open, multilingual speech-recognition system that is competitive at the frontier on Indian-language and broader multilingual speech while remaining deployable on ordinary CPUs and constrained devices.

The objective is not to maximize parameter count or training hours. It is to maximize measured quality per unit of data, compute, memory, latency and energy, with explicit coverage of spontaneous speech, regional accents, code-switching, noisy channels and low-resource languages.

SOVEREIGN should be treated as a **model system and research programme**, not as a commitment to one backbone. Existing recognizers are candidate teachers and specialist experts. A compact student model is a likely deployment target, but that decision must follow controlled experiments.

## 1. Verified project baseline (2026-12-29)

### Existing implementation and evidence

- Repository: `Prakash-codeMaker/AI-ML-Files`.
- Main branch has not been modified by the SOVEREIGN pilot work.
- PR #1 (CPU multilingual speech pilot), PR #2 (selective cascade), and PR #3 (speaker-disjoint IndicVoices / PRISM–DAMA protocol) are draft and unmerged.
- The current CLI has fast, streaming, balanced and accuracy profiles. It loads a selected model once for multiple files, handles WAV/FLAC, mono conversion and 16 kHz resampling, and reports preprocessing, load, inference and RTF.
- A real 15-second Hindi streaming integration passed: first non-empty partial at 568 ms after decoding began, total inference 5.944 s, RTF 0.396, model load 13.227 s. This is one CPU smoke test, not a general latency guarantee.
- FLEURS validation is the only currently measured common benchmark family in the supplied pilot. Its test split remains untouched.

### Completed model comparisons

**Run 10 — seeded full-validation reservoir sample**

On all 12 languages (360 clips):
- Pravega greedy: 25.45% micro-WER / 9.92% micro-CER; median inference 1.784 s.
- Pravega beam + per-language 5-gram LM + LODR: 22.07% / 8.75%; median inference 2.461 s.

On the exact 240 matched clips across the eight languages shared with SraVaani:
- Pravega greedy: 26.95% WER / 10.70% CER; median 1.914 s.
- Pravega beam + LM: 22.77% / 9.37%; median 2.628 s.
- SraVaani 1.5 INT8: 27.16% / 18.10%; median 0.949 s.

Paired clip-bootstrap evidence favours Pravega beam+LM over greedy on this sample. SraVaani is faster but has materially worse error rates on this particular read-speech sample. This does not contradict SraVaani's publisher-reported broader benchmark; the datasets, normalization and evaluation protocol differ. Do not generalize FLEURS to conversational or code-switched speech.

**IndicConformer INT8 candidate — Assamese, Gujarati and Urdu**

90 exact matched FLEURS validation clips, 30 per language:
- Candidate micro-WER 19.66%, micro-CER 6.45%, median latency 0.210 s, median RTF 0.0217.
- Pravega greedy: 23.02%, 8.60%, 0.606 s, RTF 0.0629.
- Candidate-minus-Pravega-greedy paired 95% CIs: WER [-5.33, -1.50] pp; CER [-2.98, -1.40] pp.
- Versus Pravega beam+LM, WER delta -1.21 pp with CI [-2.98, +0.61] (not decisive); CER delta -1.32 pp with CI [-2.03, -0.60] (supports a CER improvement on this sample).

Candidate export: `parismitaglobalsolutions/indicconformer-sherpa-onnx`, pinned revision `9721eb71eea141fae0982cfcdb9dd2e3d4953c4a`. It is a 120M-parameter CTC-only Conformer export, dynamic MatMul INT8, about 190 MB per language plus shared tokenizer. Repository declares Apache-2.0; upstream AI4Bharat IndicConformer declares MIT. Recheck exact file and upstream terms before redistribution. This 120M export is a separate candidate from the official `ai4bharat/indic-conformer-600m-multilingual` checkpoint (600M, hybrid CTC+RNNT). Do not assume architectural or weight equivalence from the shared IndicConformer name; verify ancestry, tensor graph and per-file licensing before treating them as the same model family or transferring claims.

**Odia specialist**

30 matched FLEURS validation clips:
- Odia INT8 specialist: 18.20% WER / 5.70% CER, median 0.251 s.
- Pravega greedy: 22.06% / 8.20%, median 0.618 s.
- Paired 95% clip-bootstrap intervals for the candidate improvements exclude zero.
- Candidate is promising but remains a small validation pilot.

**Rejected candidates**
- Whisper Tiny INT8: 125.01% WER / 125.84% CER on 90 matched clips.
- Whisper Base INT8: 91.87% / 95.51%.
Neither is suitable for routing based on this experiment.

**Routing**
- Earlier confidence-only and sequential cascade experiments expose an accuracy/latency trade-off, not a reliable universal quality gain.
- The cascade's near-Pravega accuracy points fall back to Pravega on most clips and can be slower than Pravega alone.
- No confidence router or cascade is promoted as the default.

## 2. Important research update: the candidate set has changed

The model landscape has moved. Do not treat the previous Pravega/SraVaani pair as the complete frontier.

### Tier A — primary teacher candidates

1. **SraVaani 1.5** — the official `ARTPARK-IISc/SraVaani-1.5` checkpoint is a TDT model, MIT-tagged and gated; its model metadata lists 22 scheduled languages plus additional regional languages. The public Sherpa-ONNX conversion currently used by the CLI (`blackorbs/sravaani-1.5-sherpa-onnx`) is MIT-tagged but exposes only eight languages (Bengali, Hindi, Tamil, Telugu, Marathi, Kannada, Malayalam and Punjabi). Do not confuse the official checkpoint's coverage with the conversion's coverage. The publisher reports approximately 39,000 hours of transcribed speech, mixed-language transcription and CPU/mobile deployment, with 20.1% average WER across its stated 18-language evaluation. These are publisher-reported claims; SOVEREIGN must independently reproduce matched comparisons. Official checkpoint access requires the account holder to review/accept the Hub gate; no gated access has been accepted by this project.
2. **AI4Bharat IndicConformer-600M** — multilingual hybrid CTC + RNNT model covering 22 Indian languages, MIT-tagged and currently gated on Hugging Face. A 2026 speaker-disjoint IndicVoices study reports it as the strongest unfine-tuned system on Assamese, Bengali, Hindi and Odia in that study. Treat this as an important in-domain reference, not a universal ranking. Access requires the account holder to review/accept the current gate; no gated access has been accepted by this project.
3. **Pravega** — retain as an accuracy and streaming baseline; compare greedy and beam+LM separately. Verify the licence and LM provenance for every released component.
4. **OmniASR CTC-300M / LLM family** — Apache-2.0 model/code family with claimed coverage of 1,600+ languages. The 300M CTC model is a non-autoregressive Wav2Vec2-style encoder with a CTC head; the LLM variant is a distinct, much larger autoregressive decoder. Test actual Indic language/script coverage, normalization, hallucinations, CPU feasibility and per-language quality before selecting it as a teacher.
5. **Whisper large-v2** — retain as the backbone for a faithful DAMA replication because the DAMA paper uses it. It is a research comparator/teacher, not an assumed CPU deployment model.

### Tier B — specialist and deployment candidates

- The 120M INT8 IndicConformer CTC export for Assamese, Gujarati and Urdu.
- The Odia-specific INT8 IndicConformer candidate.
- SraVaani INT8 for fast CPU operation.
- Other verified language specialists discovered by per-language error analysis.

A model is eligible for production routing only after matched evaluation, licence review, reproducible asset hashes, memory/latency measurement and an independent speaker-disjoint confirmation.

## 3. Data strategy: quality and coverage before raw hours

Do not train on the largest available dataset merely because it is large. Build a legally auditable, quality-weighted mixture with deliberate coverage.

### Evaluation first

Maintain separate datasets/partitions for:
- Read speech and controlled multilingual comparison: FLEURS, Kathbath, Common Voice.
- Spontaneous, extempore and conversational speech: IndicVoices and other permitted conversational corpora.
- Noisy and channel-degraded speech: Kathbath noisy and verified telephony/noise corpora.
- Regional, rural and underrepresented speech: RESPIN, Gram Vaani, SRUTI and other appropriately licensed resources.
- Code-switching and mixed-language speech: dedicated Hinglish and multilingual conversational evaluation.
- External sanity checks: independently curated public test sets and, where access permits, private/hidden benchmark evaluation.

Never train on an evaluation test set. Record exact dataset revision, source, row-level licence, transcript field, speaker identity semantics, audio hash, sampling rate and normalization version.

### IndicVoices access and provenance gate

The dataset is gated in the current experiment protocol. The account holder must review and accept the current terms before data access. No gate has been accepted and no audio was downloaded by the protocol branch.

Public descriptions differ by release/version: the current Hugging Face card and the GitHub project page report different corpus sizes and speaker/hour totals. Do not merge these statistics or assume a config name, speaker-ID meaning or per-row licence. Pin an exact accepted revision and inspect its actual schema first.

The existing PR #3 protocol deliberately:
- preserves publisher train rows;
- excludes valid rows for any speaker overlapping train;
- derives speaker-disjoint development and test partitions only from eligible publisher-valid speakers;
- labels those partitions as derived, not official publisher test;
- requires operator attestation, private HMAC pseudonyms and per-row licence provenance;
- stops if speaker identity semantics cannot be verified.

Keep these safeguards. Do not weaken them to make an experiment run.

### Data selection policy

Prefer a smaller, carefully selected training mixture over indiscriminate ingestion:
- balance by language, dialect/region, speaker, domain and recording channel;
- deduplicate by waveform/audio fingerprints and transcript similarity;
- filter clipped, corrupted, misaligned and low-confidence transcripts;
- preserve hard examples rather than dropping every noisy or accented recording;
- use residual/error buckets to oversample underrepresented graphemes, phoneme contrasts, names, numbers, code-switch boundaries and acoustic conditions;
- cap the contribution of any single speaker, source and language;
- keep synthetic/TTS speech as a separately tagged augmentation source, never as a substitute for natural conversational speech;
- audit consent, privacy, copyright, dataset and model licences before training or redistribution.

## 4. Proposed model research architecture

Do not lock a final architecture until the teacher benchmark and data audit are complete. The leading student hypothesis is:

**A compact multilingual Conformer/Zipformer-family encoder with dual CTC + streaming transducer/TDT objectives, language-aware adapters or conditional routing, and a shared script-capable tokenizer.**

Why this is a strong hypothesis:
- CTC provides fast non-autoregressive decoding and efficient distillation/alignment.
- RNNT/TDT supports incremental streaming and reduces dependence on full-utterance context.
- A shared encoder supports cross-lingual transfer; small adapters or conditional experts can specialize where evidence shows language-specific needs.
- A single shared tokenizer should cover native scripts and code-switching without forcing transliteration.
- A shallow-fusion language model or rescoring stage can be optional. It must not silently rewrite the audio evidence or hallucinate plausible content.

### Training objectives to test

- Supervised CTC and transducer/TDT losses.
- Teacher-to-student sequence/logit distillation, with separate blank/nonblank CTC treatment where justified.
- Confidence-calibrated teacher consensus and abstention for pseudo-labels.
- Contrastive/self-supervised representation learning only where it improves held-out transfer.
- Targeted augmentation: speed, room impulse response, background noise, codecs, clipping robustness and channel simulation.
- Language/script auxiliary prediction only if ablations show it helps without damaging code-switching.

### Parameter-efficient adaptation

Compare frozen base, full fine-tuning, parameter-matched LoRA and DAMA. DAMA's published method uses depth-aware capacity allocation, SVD-based initialization and a frozen middle-layer basis; its paper reports strong low-resource results with fewer trainable parameters. A faithful reproduction must use the paper's Whisper large-v2 backbone and implementation details. A port to a CTC/Conformer encoder must be labelled DAMA-inspired, not paper-faithful.

The original SOVEREIGN PRISM 0.2.6 kernel has not been recovered from the available archives or repository. The 0.2.8 harness describes adaptive rank, language routing, residual-informed sampling, dynamic routing and factorized CTC distillation, but does not contain the original kernel math/source. Keep the original PRISM experiment blocked until the exact kernel or complete versioned specification is recovered. Do not substitute ordinary LoRA or an approximate SVD adapter and call it PRISM.

## 5. Controlled experiment sequence

### Phase 0 — Freeze evaluation and provenance
1. Freeze audio preprocessing, transcript normalization and metric implementations.
2. Pin all model/dataset revisions and hashes.
3. Build exact audio-SHA matched manifests.
4. Separate DEV from speaker-disjoint TEST; use DEV for all selection.
5. Report per-language and macro/micro results with paired speaker-cluster confidence intervals.

### Phase 1 — Frontier teacher matrix
Run each candidate on identical recordings and references:
- SraVaani 1.5 official/verified runtime and INT8 conversion.
- IndicConformer-600M hybrid model.
- IndicConformer 120M INT8 specialist exports.
- Pravega greedy and beam+LM.
- OmniASR CTC-300M and, where feasible, a language-conditioned OmniASR LLM.
- Whisper large-v2 as a strong research reference.

Include all 22 scheduled languages where supported, plus dialects and code-switching. Do not compare systems on different subsets and report a pooled winner.

### Phase 2 — Error complementarity and selective inference
- Measure paired substitutions, deletions and insertions by language, grapheme, phoneme, word class and acoustic condition.
- Estimate calibrated per-model error risk on DEV.
- Compare single-best models, confidence selection, transcript consensus, token-level edit alignment, rescoring and sequential cascades.
- Include model-load time, peak RAM and contention in end-to-end latency.
- Promote a selector only if it improves a predeclared quality/latency objective on untouched data.

### Phase 3 — Data-efficient student
- Build a compact, high-quality, balanced labelled subset rather than maximizing raw hours.
- Generate teacher predictions from diverse architectures.
- Retain only high-confidence consensus pseudo-labels; abstain on disagreement and route those clips to human review or supervised-only training.
- Train a dual-head multilingual student with controlled baselines: frozen, full fine-tune, LoRA, DAMA and PRISM only if recovered.
- Use equal search budgets, multiple seeds and language-stratified ablations.

### Phase 4 — Deployment optimization
- Export ONNX and test INT8, mixed precision where supported, dynamic/static quantization, pruning and structured sparsity.
- Measure p50/p95 latency, RTF, cold-start, peak RAM, model bytes, CPU utilization, energy where measurable, first partial latency and partial revision stability.
- Test on at least one ordinary Windows CPU laptop and one constrained/mobile-class CPU before claiming edge readiness.

### Phase 5 — Independent final validation
Freeze weights, decoding, normalization, router and thresholds before opening the held-out test set. Run once, report all languages and failure slices, and preserve the raw prediction/metric provenance without uploading source audio.

## 6. Acceptance criteria

No model is called "best" on a single aggregate score. Publish a Pareto frontier across:

**Recognition quality**
- micro and macro WER;
- micro and macro grapheme CER;
- per-language WER/CER;
- substitutions, deletions, insertions and hallucinated insertions;
- code-switch and named-entity accuracy;
- robustness by speaker, region, accent, domain and channel.

**Efficiency**
- model/checkpoint size;
- peak RAM and accelerator memory;
- cold-start and warm p50/p95 latency;
- RTF and first-partial latency;
- CPU thread scaling and energy where available.

**Trust and openness**
- exact model/data licences and provenance;
- reproducible scripts, revisions, hashes and seeds;
- no hidden test leakage;
- no unsupported claims of superiority;
- a documented path for users to reproduce results on free CPU infrastructure.

A release candidate must improve the chosen objective with paired uncertainty supporting the gain, show no unacceptable per-language regression, pass licence/provenance checks and reproduce from a clean environment.

## 7. Immediate execution priorities

1. Extend the current model matrix to include the latest SraVaani 1.5 conversion and official inference path, IndicConformer-600M, the 120M INT8 specialist exports, OmniASR CTC-300M and Whisper large-v2.
2. Resolve why the public SraVaani 1.5 model card's broad results and our small FLEURS sample differ; compare the exact same audio, transcript normalization and decoder settings.
3. Finish the IndicVoices access/schema/speaker/licence gate only after the account holder reviews the terms.
4. Build a second evaluation track on naturally spoken and code-switched data; do not let FLEURS alone determine the model.
5. Run a small student pilot only after teacher complementarity and data quality are established. Do not start a large training job yet.
6. Keep all work on isolated research branches. Do not merge into main until the acceptance gates pass.

## 8. Key external references

- SraVaani 1.5: https://vaani.iisc.ac.in/models/sravaani-1.5
- AI4Bharat IndicConformer: https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual
- IndicConformer speaker-disjoint evaluation (AACL 2026): https://aclanthology.org/2026.aacl-srw.38/
- OmniASR CTC-300M: https://huggingface.co/facebook/omniASR-CTC-300M
- OmniASR Transformers model card: https://huggingface.co/hf-audio/omniasr-ctc-300m-v2
- DAMA paper: https://aclanthology.org/2026.findings-acl.827/
- IndicVoices dataset: https://huggingface.co/datasets/ai4bharat/IndicVoices
- Indic ASR Eval: https://huggingface.co/datasets/ayush-shunyalabs/Indic_ASR_Eval
- Open ASR Leaderboard / Monsoon benchmark overview: https://huggingface.co/blog/open-asr-leaderboard-global-south

---

**Current conclusion:** SOVEREIGN has already demonstrated that a language-specialist INT8 model can beat the general baseline on matched validation clips while running substantially faster. The next leap is not another arbitrary router or a huge training run. It is a speaker-disjoint, multi-domain teacher benchmark, followed by carefully controlled data-efficient distillation into a compact multilingual streaming model.


## Phase 3 update — teacher complementarity (29 December 2026)

A transcript-level analysis was completed on GitHub Actions Run 10 (960 predictions, 360 unique FLEURS validation recordings; pinned revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd). It compared Pravega greedy, Pravega beam+LM and SraVaani INT8.

- Pravega beam+LM: 22.07% micro-WER / 8.77% micro-CER.
- Pravega greedy: 25.45% / 9.94%.
- SraVaani INT8: 27.16% / 18.13% on its eight-language overlap.
- Pravega beam+LM and SraVaani had only 6.7% exact normalized transcript agreement on 240 matched clips. Each uniquely produced a zero-word-error transcript on some recordings (13 clips only Pravega; 10 only SraVaani).
- A reference-informed per-clip oracle reached 19.36% WER / 7.55% CER, but is not deployable.
- Five-fold within-language cross-fitted word/grapheme ROVER did not show a statistically decisive improvement over a fold-selected best-single baseline; its paired clip-bootstrap intervals crossed zero.

**Decision:** model diversity is real, but naïve text voting is not justified as a production router. The next higher-value experiment is multi-teacher distillation with abstention and disagreement-aware sample selection, using posterior/logit targets where available. Preserve exact per-clip predictions for the INT8 IndicConformer Assamese/Gujarati/Urdu candidate and the Odia specialist so those teachers can be included in the same analysis. All current confidence intervals are clip-level because the pinned FLEURS sample did not expose speaker IDs; the test split remains sealed.


## Distillation implications from Phase 3 and current literature

The Run 10 study shows that transcript-level diversity exists but simple weighted ROVER has not demonstrated a statistically decisive gain. Therefore the next research step should consume teacher diversity **during student training**, not add another hand-tuned inference-time voting layer.

Relevant methods to adapt and test (not assume will transfer unchanged to Indic speech):

1. **Language-specialized multi-teacher on-policy distillation (LS-MOPD, 2026).** The paper studies separate language-specialized teachers feeding a multilingual student through language routing and token-level distillation on student-generated outputs. Its reported experiments cover Mandarin, sub-dialects, Cantonese and English—not IndicVoices—so SOVEREIGN should treat the method as a hypothesis and test it on matched Indian-language development data. Reference: https://arxiv.org/abs/2608.03610.
2. **Self-adaptive multi-teacher distillation (Interspeech 2021).** The paper chooses the best teacher by language and weights distillation using student/teacher confidence while retaining ground-truth learning. This is a strong low-compute baseline for our language imbalance and teacher quality differences. Reference: https://www.isca-archive.org/interspeech_2021/leal21_interspeech.html.
3. **Factorized/progressive CTC distillation (Speech Communication 2024).** Because CTC posteriors are blank-dominated, the paper separates blank/nonblank supervision and progressively transfers classification, representation and posterior knowledge. This is a relevant experiment if the SOVEREIGN student and teacher expose compatible CTC heads. Reference: https://www.sciencedirect.com/science/article/pii/S0167639324000438.
4. **Data-efficient on-policy ASR distillation (2026).** A recent study reports improvements from teacher-guided on-policy training on a much smaller labelled-audio budget than a larger encoder pretraining recipe. It is evidence that student-generated trajectories may be valuable, not a guarantee that 100k hours or any particular scale is needed for Indic languages. Reference: https://arxiv.org/abs/2605.28139.

### Proposed distillation experiment arms

- **S0 supervised baseline:** identical compact student architecture, ground-truth only.
- **S1 best-teacher per language:** one teacher selected on DEV for each language, hard sequence targets plus ground-truth.
- **S2 confidence/self-adaptive:** dynamically weight teacher and ground-truth objectives using calibrated teacher/student confidence, with a minimum ground-truth anchor.
- **S3 multi-teacher sequence KD:** combine aligned transcript/token targets from multiple teachers; abstain on high disagreement and retain disagreement examples for review.
- **S4 CTC factorized KD:** blank/nonblank factorized posterior/representation objectives, only for teacher-student heads with compatible token inventory and time alignment.
- **S5 on-policy token KD:** student-generated hypotheses/prefixes receive token-level feedback from the most suitable teacher. Use only where the teacher API exposes comparable conditional token distributions and the prefixes are compatible.
- **S6 ablations:** no confidence weighting, no teacher routing, no abstention, no ground-truth anchor, no CTC factorization, and single-teacher controls.

### Critical interoperability rule

Do not average raw logits from Pravega, SraVaani, IndicConformer and OmniASR merely because all output text. They have different tokenizers, output topologies, temporal strides and decoder semantics. Posterior/logit distillation requires explicit token mapping, compatible alignment and calibration. Otherwise use sequence-level targets, transcript alignment, confidence-weighted pseudo-labels or teacher-specific loss heads. Keep each teacher's model, tokenizer, revision and licensing provenance attached to every target.

### Acceptance gate

The student must beat a matched supervised baseline and the best single teacher on a predeclared objective in held-out speaker-disjoint DEV/TEST, with paired uncertainty, per-language disclosure and no severe regression. A higher oracle ceiling alone does not justify fusion. Freeze teacher selection, thresholds, normalization and checkpoint selection before TEST. No training run begins until legal data access, immutable revisions, speaker isolation and target reproducibility are verified.


## Phase 4 implementation update — Multi-Teacher Distillation v1 (29 December 2026)

The isolated research branch now contains an executable data preparation and CTC student baseline:

- `experiments/distillation_data.py`: ground-truth-first target generation; otherwise language-specific teacher weighting from a separate speaker-disjoint DEV reliability table; weighted sequence-level consensus; abstention/review queue; exact audio hash pairing; HMAC speaker split, row-level licence and immutable revision validation.
- `experiments/train_ctc_student.py`: a configurable Hugging Face CTC student training baseline with confidence-weighted per-example CTC, mandatory separate DEV evaluation, language-level metrics, best-DEV checkpoint selection, supervised-only and uniform-weight ablations, and CPU default.
- `experiments/ctc_distillation.py`: weighted CTC plus optional factorized blank/nonblank posterior KL. Posterior KD itself requires both tokenizer SHA-256 hashes and exact time-frame count inside the loss function; no implicit cross-tokenizer averaging or frame interpolation is allowed.
- `experiments/test_distillation_v1.py`: nine synthetic tests covering pseudo-label reference isolation, ground-truth priority, disagreement abstention, speaker leakage, audio path traversal, speaker-disjoint DEV reliability, CTC gradients, posterior-KD identity and compatibility, and objective combination.
- `.github/workflows/sovereign-distillation-v1.yml`: CPU-only static/unit validation; it downloads no speech data or model weights.

The target score is a heuristic training weight, **not a calibrated probability**. Teacher reliability is estimated separately on speaker-disjoint DEV and never from TRAIN or TEST. The training loop uses hard sequence-level CTC targets; posterior KD is a separate optional primitive and is not yet integrated because current teacher token inventories and temporal strides are incompatible.

**Validation:** the first clean GitHub Actions run (ID 52448658589) completed successfully: dependency install, static compilation, all nine distillation tests and the seven teacher-complementarity regression tests passed. A newer run after hardening the posterior-KD API is queued (ID 52448767356).

**Not done yet:** no student checkpoint was chosen, no audio manifest was available with verified licensing/speaker HMAC provenance, and no model training was launched. The official IndicVoices/SraVaani/IndicConformer gates remain unaccepted. The next valid action is to materialize the lawful canonical dataset export and speaker-disjoint DEV reliability table, then run a short CPU smoke experiment against a pinned compatible CTC checkpoint before scaling.


A further Phase 4 safeguard was added: `experiments/export_teacher_reliability.py` builds the required language-specific teacher calibration table from a canonical manifest and exact-matched DEV predictions. It rejects cross-split speaker overlap and TEST predictions, pins the dataset revision, requires at least two teacher systems per language, and exports only HMAC speaker counts (not identifiers). Its three synthetic tests cover successful export, TEST rejection and speaker leakage.


**Latest Phase 4 CI:** GitHub Actions run [52448994851](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52448994851) completed successfully, including all three DEV-reliability-exporter tests, nine distillation/CTC tests, seven teacher-complementarity regression tests, static compilation and dependency installation. The subsequent lightweight workflow run [52449120184](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52449120184) also completed successfully against the final branch revision after removing the unused Transformers stack from unit-test CI.


## 7. Latest reproducibility and Student Experiment 001 update (2026-12-29)

The expanded CPU teacher-complementarity reproduction completed successfully in GitHub Actions run [52447185990](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52447185990). It generated 960 prediction records for 360 exact-matched FLEURS validation clips across Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu and Urdu. The pinned dataset revision was `70bb2e84b976b7e960aa89f1c648e09c59f894dd`. Speaker IDs were unavailable and the test split was not accessed.

On this run:
- Pravega beam: 22.071% micro-WER / 8.748% micro-CER, 360 clips.
- Pravega greedy: 25.448% / 9.916%, 360 clips.
- SraVaani INT8: 26.209% / 17.509%, 240 clips over its eight-language overlap.
- Five-fold WER-weighted ROVER: 22.056% / 8.985%. Its paired WER confidence interval versus the fold-selected single-teacher baseline crosses zero. This does not justify a production router.
- The reference-informed oracle floor is 19.168% WER / 7.496% CER and is not deployable.

These remain clip-level FLEURS validation development results. They are useful for teacher complementarity and experiment design, not a replacement for speaker-disjoint spontaneous-speech validation.

### Student Experiment 001 is implemented

The branch now includes:
- `experiments/run_student_ablation.py` — runs three matched arms: S0 ground-truth-only, S1 ground truth plus accepted multi-teacher pseudo-labels with uniform weights, and S2 the exact same target rows with confidence weights;
- `experiments/test_student_ablation.py` — validates speaker/audio leakage checks, actual audio SHA-256 integrity, path containment, revision consistency, matched run arguments and paired DEV comparisons;
- `docs/SOVEREIGN_STUDENT_EXPERIMENT_001_2026-12-29.md` — protocol and commands for a 20-update smoke run followed by a 100-update, three-seed comparison.

The runner records manifest/trainer fingerprints, reports per-seed and per-language DEV WER/CER, uses paired seed differences, and never accepts TEST input. It explicitly notes that S0 has fewer distinct examples than S1/S2, so the comparison matches optimizer updates rather than unique-example exposure.

Latest branch CI [52455324015](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52455324015) passed all 29 unit/regression tests (10 ablation, 3 reliability-exporter, 9 distillation/CTC and 7 teacher-complementarity tests).

### Current execution gate

No student training has launched. The next valid action is still to create the canonical rights-checked TRAIN/DEV export with immutable revision, row-level licence source, audio hashes and HMAC speaker pseudonyms; generate the DEV-only teacher reliability table; then select and pin a compatible multilingual CTC student checkpoint. The current FLEURS benchmark cannot supply speaker-disjoint reliability because speaker IDs were not available. Do not use its references to construct TRAIN pseudo-labels or treat clip folds as speaker folds.


## North Star reset — competitive frontier programme (29 December 2026)

The project goal has been strengthened: SOVEREIGN is not a Tamil-only student or a Pravega/SraVaani router. It is an Indian multilingual, real-world ASR frontier programme, with broader multilingual extension after the Indian-language benchmark is won.

The full current directive is [SOVEREIGN North Star — Competitive Speech Model Programme](SOVEREIGN_NORTH_STAR_COMPETITIVE_PROGRAMME_2026-12-29.md). The pinned candidate inventory is [competitive_model_registry_2026-12-29.json](../experiments/competitive_model_registry_2026-12-29.json).

### New priority findings

- Indic-Transcribe Core/Flex is now a primary challenger. Its publisher describes 1.2B-parameter FastConformer + Transformer models covering 25/27 Indian language and dialect variants, code-mixing and multiple script modes. Its publisher-reported Voice of India OIWER table reports 8.7 average for Core, 11.3 for Flex, 10.7 for Saaras V3 and 17.8 for IndicConformer. This is not an independent SOVEREIGN reproduction. The model's separate Indic Open Model License has share-alike, attribution and hosted-service conditions; do not treat it as a permissive open-source base.
- IndicVoices is the new primary data candidate: its current Hugging Face card reports 23.7K hours total, 11.2K hours transcribed, 51K speakers, 400+ districts and 22 languages. It is CC BY 4.0 but access-gated. The account holder must review and accept the current conditions. Exact revision, schema, speaker-ID semantics and audio mapping must be verified before a training manifest is created.
- The Common Voice 28 Tamil pilot remains a controlled smoke track. A new four-language Common Voice 28 path for Assamese, Bengali, Hindi and Odia now stages publisher TRAIN only, applies a shared HMAC speaker partition across locales, and keeps publisher DEV/TEST plus the internal held-out TEST unopened by the benchmark. It is read-speech only; language volume is uneven (Assamese/Odia have only about 2.8 validated hours each) and Bengali's archive is large, so this does not represent conversational ASR or a balanced Indic test set.
- The competitive runner now has pinned Pravega beam/greedy, SraVaani INT8 on Bengali/Hindi only, and OmniASR CTC-300M v2 (Apache-2.0) at revision `fb9c4942543c9f3dbfa09df7d448618dd47cd1b5`. The adapter is CI-tested, but no real Common Voice benchmark score is claimed yet.
- Nirantar is a high-priority natural-speech candidate: 3,240 hours of transcribed extempore/conversational speech, 22 languages and 208 districts, with speaker IDs and episodic train/valid/replay manifests. The inspected public repository did not declare a dataset licence; do not train on it before rights-holder confirmation.
- Add the AACL 2026 speaker-disjoint IndicVoices comparison and Spashta Audio-Bench to the independent benchmark protocol. Their results show why a single corpus cannot define a universal winner.
- The generic HF CTC student trainer is now only a baseline harness. The main architecture search must include hybrid CTC+RNNT/TDT Conformer systems and encoder-decoder FastConformer systems with code-switch and script control.

### Superseding immediate priority order

1. Run the new Common Voice 28 four-language read-speech pipeline on internal DEV rows carved only from publisher TRAIN; keep its internal held-out TEST sealed. The benchmark command and conversion steps are in `docs/SOVEREIGN_FOUR_LANGUAGE_BASELINE_PROTOCOL_2026-12-29.md`.
2. Compare Pravega beam/greedy, OmniASR CTC-300M v2 across all four languages, and SraVaani INT8 only on its supported Bengali/Hindi subset. Publish model coverage rather than imputing missing scores.
3. Add Indic-Transcribe Core/Flex, IndicConformer-600M and official SraVaani only after the account holder reviews the current access gates and exact licence terms. Add public Whisper/BuzzASR and Qwen3-ASR only on the supported-language intersection; Qwen3-ASR is a Hindi-only comparator in this initial four-language track.
4. Review IndicVoices terms through the account holder; verify exact revision, data schema, speaker semantics and audio mapping. Keep Nirantar blocked until its licence is explicit.
5. Reproduce publisher claims on identical recordings and references, recording per-language scores, exact revisions, script modes and full runtime cost.
6. Expand to 22-language coverage and add separate natural/conversational, code-switch and noisy-speech benchmarks; Common Voice read-speech results do not substitute for these tracks.
7. Choose the best legally usable backbone only after the competitive sweep. Then compare fine-tuning, sequence distillation and hybrid CTC+RNNT/TDT development. Keep Common Voice Tamil as a small regression track, not the main SOVEREIGN foundation.

The release gates and benchmark definitions in the new North Star directive supersede earlier narrower interpretations of the Tamil-only pilot. No new model superiority claim or actual training run is asserted by this update.


## First matched FLEURS development evidence (29 December 2026)

The completed CPU screen [52466906772](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52466906772) evaluated 30 identical recordings per language across Assamese, Bengali, Hindi and Odia. Pravega beam+LM achieved 20.75% four-language macro WER / 20.59% micro WER. OmniASR CTC-300M v2 achieved 43.08% macro WER / 42.37% micro WER, with a paired sentence-group improvement interval of −25.48 to −19.52 points versus Pravega (lower means worse for the candidate). SraVaani INT8 covered Bengali/Hindi only and was 1.64 WER points worse than Pravega on that shared two-language subset; its 95% interval crossed zero. These results select Pravega as the current FLEURS development baseline only; FLEURS has no speaker IDs here and is not evidence of conversational performance.

A new pinned adapter is added for OpenAI Whisper large-v3-turbo at revision `41f01f3fe87f28c78e2fbf8b568835947dd65ed9`. It supports Assamese, Bengali and Hindi in the upstream tokenizer, but not Odia. The runner explicitly skips unsupported Odia and marks the model as partial coverage; it must never be assigned a four-language macro WER. The next FLEURS run will compare it against Pravega on the exact same three-language intersection. The project still requires an independent speaker-disjoint and natural-speech track before selecting a production model.


## New Indic model challenger — Vakya / Hima-ASR (29 December 2026)

The four-language FLEURS runner now includes a pinned ASR-only adapter for `ashishkblink/vakya-asr` at revision `3841cd6e8b38a7f1866a4be6bb5e5baa6ccbf2e0`. The model lists Assamese, Bengali, Hindi and Odia, accepts explicit ISO-style language codes and native-script output, and is about 0.46B parameters. The model card's 12.7% average FLEURS WER is self-reported on its own TEST split; it is not an independent SOVEREIGN result.

The model is a derivative of Gemma 3 270M: its licence is `apache-2.0-and-gemma`, so Google Gemma Terms and use restrictions apply. The runner has a strict `--allow-gemma-derived-vakya` explicit operator-attestation gate and excludes it from defaults/workflows. The account holder must review the model's NOTICE and current Gemma Terms before any model download or inference. No weights have been accessed, and no Vakya result is claimed.

Once that legal review is complete, run the same-audio four-language FLEURS validation comparison with Pravega; then reproduce it on speaker-disjoint Common Voice DEV and licensed natural-speech data. This is a targeted Indic ASR challenger worth prioritising over another generic multilingual model, but its legal conditions must remain explicit.

## 29 December 2026 update — current hosted frontier comparator

Add Google's `gemini-3.5-transcribe` as the primary external hosted comparator, separate from the open-weight teacher pool; retain `gemini-transcribe-1` only as a previous-generation secondary comparison. Gemini 3.5's published language table includes Assamese, Bengali (India), Hindi and Oriya/Odia with experimental readiness for the first, second and fourth, and supported readiness for Hindi. The batch endpoint uses GenerateContent, supports VERBATIM transcription with explicit language hints, and allows audio-file processing up to 15 minutes; it is proprietary and cannot become the offline CPU SOVEREIGN runtime. Use `docs/SOVEREIGN_GEMINI_35_TRANSCRIBE_COMPARISON_PROTOCOL_2026-12-29.md`. The adapter accepts `GOOGLE_API_KEY`/`GEMINI_API_KEY` for testing or `GOOGLE_CLOUD_PROJECT` plus Application Default Credentials, and requires `--allow-gemini-api`; it is excluded from default CI. A separate manual GitHub Actions job is default-off and checks the `GOOGLE_API_KEY` repository secret before sample loading or API calls. The exact 120-clip sample is estimated at about US$0.122 using Google's published blended audio-minute rate (23.925 minutes); actual billing may differ. Do not send audio to the external API without explicit opt-in and billing/data-handling review.

The Whisper Turbo FLEURS screen has completed but failed badly on the chosen sample: 126.74% Assamese WER, 90.50% Bengali WER and 34.54% Hindi WER over 30 clips/language; Odia is unsupported by this tokenizer path. Its mechanism is unresolved because the previous artifact retained metrics without transcript strings. The benchmark runner now exports reference and hypothesis text for future transcript-level diagnosis. Keep Whisper as a diagnostic challenger only until rerun and prompt/tokenizer review are complete.






## SraVaani third-party INT8: 100-clip replication closes the accuracy-routing question

The matched 100-clip/language FLEURS validation run [52519216815](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52519216815) evaluated Pravega beam+LM and the third-party Sherpa-ONNX SraVaani 1.5 INT8 conversion on the same Bengali/Hindi audio hashes. Shared macro WER was 17.71% for Pravega and 21.59% for SraVaani; the paired sentence-group bootstrap improvement for Pravega was 3.88 pp (95% CI [-6.03, -1.93]). SraVaani mean RTF was lower (0.117 vs 0.249), but micro-CER was 13.23% vs 6.47%.

This is strong enough to reject the **third-party INT8 conversion** as an accuracy route on this benchmark. It remains a fast-only comparator. It does not test the official, gated SraVaani 1.5 checkpoint or official ONNX distribution, and does not invalidate the publisher's different multi-dataset evaluation. See [full report](SOVEREIGN_SRAVAANI_INT8_100_CLIP_REPLICATION_2026-12-29.md).



## Humyn strict two-speaker conversational result — retain both CTC and RNNT

The recording-balanced Humyn run [52527909740](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527909740) completed 20 clips per language across two source recordings each for Assamese, Bengali and Hindi. The public release has no Odia rows and no publisher-held-out split. It is a diagnostic sample only.

Macro WER/CER:
- Pravega beam+LM: 37.34% / 30.07%, mean RTF 0.180.
- IndicConformer CTC: 37.04% / 29.69%, mean RTF 0.110.
- IndicConformer RNNT: 35.96% / 30.10%, mean RTF 0.129.

Paired 5,000-replicate recording-cluster bootstrap against Pravega gives CTC +0.30 pp WER improvement (95% CI [-0.70, +1.79]) and RNNT +1.38 pp (95% CI [+0.07, +3.35]). The RNNT point estimate and interval favour it on this sample, but two source recordings per language make the uncertainty coarse. CTC remains fastest and best CER. Retain two explicit CPU head options; no automatic routing or default change. See `docs/SOVEREIGN_HUMYN_MULTISPEAKER_NATURAL_RESULTS_2026-12-29.md`.

## 120M per-language IndicConformer CTC candidate

The public CC-BY-4.0 repository `sulabhkatiyar/indicconformer-120m-onnx` exports one ~120M CTC-only ONNX model (~470MB) and vocabulary per language for 12 Indian languages, including the four SOVEREIGN pilot languages. The model card gives exact NeMo-compatible preprocessing and CTC decoding; it is not yet independently evaluated. The pinned repository revision is in the model registry. Integrate it with CPU-only ONNX Runtime and lazy language session loading, then compare same-audio accuracy, RSS/peak RAM, cold start and RTF against the 600M CTC/RNNT heads. It must remain an opt-in until measured.

## Natural conversational speech pilot — preliminary preference for IndicConformer CTC

Completed workflow [52521591730](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52521591730) evaluated 41 eQOURSE segments across four target languages. Only one recording per language exists; no train/DEV/TEST split is declared. The results are descriptive and cannot support inferential or speaker-disjoint claims.

Macro WER/CER: Pravega beam+LM 63.44%/51.98%; IndicConformer CTC 55.80%/40.52%; IndicConformer RNNT 56.67%/42.98%; SraVaani 1.5 Q8 GGUF 69.75%/64.90%. Mean RTF was 0.253, 0.154, 0.218 and 0.113 respectively. The Q8 GGUF conversion is fastest but has clearly unacceptable accuracy in this tiny sample. IndicConformer CTC leads the aggregate point estimates and is faster than Pravega; this aligns with, but does not prove, the FLEURS CPU result.

Per-language results are in [the natural conversational pilot report](SOVEREIGN_NATURAL_CONVERSATIONAL_SPEECH_PILOT_2026-12-29.md). Priorities: scale to multiple independent recordings/speakers per language; evaluate code-switch and mixed-script references explicitly; verify on IndicContextEval and another conversational dataset before model selection. Do not tune a router or student on 41 segments.

## Priority revision — official SraVaani 1.5 is the strongest open Indic reference (29 December 2026)

The official Project Vaani/IISc December 2026 evaluation reports SraVaani 1.5 at 20.1% average WER over 18 Indic languages, versus 35.7% for Gemini 3.5 Transcribe on the same nine public/research test sets. It reports the same direction on all four SOVEREIGN pilot languages: Assamese 13.70% vs 20.90%, Bengali 14.49% vs 17.09%, Hindi 11.73% vs 12.14%, and Odia 22.33% vs 28.74%. This is publisher-reported evidence, not a SOVEREIGN matched test; differences under one point are within the publisher's noise note. See https://vaani.iisc.ac.in/models/sravaani-1.5 and https://huggingface.co/ARTPARK-IISc/SraVaani-1.5.

The official checkpoint is approximately 458M parameters, MIT-tagged, supports all 22 scheduled languages and more regional languages, and is published for CPU/mobile use. Official distributions include an FP16 TorchScript checkpoint (~940 MB) and an INT8 ONNX export (~590 MB). The Hugging Face model repository is gated for an information-sharing agreement; no official weights have been downloaded or evaluated by SOVEREIGN.

Do not conflate the official checkpoint with the third-party Sherpa-ONNX INT8 conversion currently in SOVEREIGN's benchmark. That conversion covers only eight languages and produced 23.83% Bengali / 16.88% Hindi WER on our small 30-clip FLEURS validation pilot, worse than Pravega on that subset. The publisher's official 14.49%/11.73% multi-set numbers are different splits and a different artifact. The immediate research action is to compare official SraVaani FP16 and official ONNX INT8 with Pravega on exact identical audio hashes, then measure RAM, latency, RTF and code-switching quality.

A secondary research candidate is the community Qwen3-ASR Indic 22-language LoRA: a 19 MB rank-16 adapter over a 1.7B Qwen base, Apache-2.0-tagged, with publisher-reported 40-clip/language held-out results. It is only an interim checkpoint (60,000/142,137 training steps), relies on a multi-source 35,200-hour training-data claim that requires provenance review, has a visible PEFT configuration warning, and is not currently an 8 GB CPU release candidate. Keep it as a secondary teacher/challenger pending loader, provenance and CPU-feasibility checks.

**Research priority:** official SraVaani 1.5 → same-audio/CPU comparison → SOVEREIGN-specific failure analysis and distilled compact student. Gemini is a valuable hosted comparator, but current published evidence shows that an open Indic-specific system can already beat it on the publisher's matched Indian-language test collection. The SOVEREIGN goal is to beat the strongest open and closed systems on independently frozen real-world Indian speech, not merely to beat Gemini.

## Gemini execution attempt (29 December 2026)

The one-time external comparison attempt [52518138479](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52518138479) reached the GitHub Actions credential preflight and stopped because no Google API-key secret or Cloud project/ADC credentials were configured. It stopped before FLEURS sample loading; no source audio was sent to Google and no API spend occurred. The workflow now supports both a Google API key and ADC and is ready for one-click manual dispatch once a credential is configured.

## Larger SraVaani INT8 replication — run 52519216815

A separate CPU-only FLEURS workflow is now running 100 deterministic validation clips per language for Pravega beam+LM and the existing third-party SraVaani Sherpa-ONNX INT8 conversion. It uses 5,000 paired sentence-group bootstrap replicates and exports transcript audit text without audio. See [GitHub Actions run 52519216815](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52519216815). This isolates whether our earlier 30-clip result is stable; it does not evaluate the official gated SraVaani checkpoint or reproduce the publisher's nine-set comparison.

## CPU frontier: IndicConformer-600M CTC/RNNT INT8 export (29 December 2026)

A public MIT-tagged ONNX export (\`yashwork-byte/indic-conformer-600m-int8-onnx\`, revision \`9c590ef62f537c30de47df62e525539938549f13\`) completed a matched four-language FLEURS validation CPU comparison against Pravega. The ONNX encoder is dynamic INT8; the decoder heads are FP32. Exact 120-clip metrics:

| Variant | Macro WER | Macro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|
| Pravega beam+LM | 20.75% | 6.81% | 0.232 | 2.66 s |
| IndicConformer CTC | 19.53% | 6.78% | 0.081 | 0.93 s |
| IndicConformer RNNT | 18.54% | 6.87% | 0.121 | 1.37 s |

Paired sentence-group intervals for macro-WER improvement over Pravega are [-0.99, 3.16] pp for CTC and [-0.25, 4.33] pp for RNNT. Neither excludes zero. CTC is about 2.9x faster by mean RTF and has lower CER, but its Odia WER is worse than Pravega; RNNT is about 1.9x faster and has lower WER point estimates, with slightly higher macro CER. The result establishes a strong CPU candidate/Pareto trade-off, not a confirmed accuracy victory.

Artifacts: [run 52516353699](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52516353699) and [rebase run 52515351774](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52515351774). The data is FLEURS read-speech DEV; no reliable speaker IDs, so no speaker-disjoint claim.

Strategic implication: retain CTC and RNNT as separate candidate heads. Test a language-wise selector only if its improvements survive a speaker-disjoint multi-domain set. The model is promising for a CPU-first release, but must not be marketed as the best model until uncertainty and out-of-domain behaviour are addressed.

## Compact CPU option — SraVaani 1.5 GGUF Q8_0 (29 December 2026)

A ~540 MB public GGUF Q8_0 conversion of SraVaani 1.5 was evaluated on the same 120 FLEURS clips as Pravega. It ran with `transcribe-cpp` 0.6.0 pinned to `fcdf11ce393741db1bf7a84c9d3b6d74c6684866`, explicit CPU backend, four threads.

- GGUF: 20.72% macro WER, 10.76% macro CER, mean RTF 0.1131, p50 latency 1.28 s.
- Pravega beam+LM: 20.75% macro WER, 6.81% macro CER, mean RTF 0.2420, p50 latency 2.78 s.
- Paired sentence-group WER improvement: +0.03 points, 95% CI [-1.64,+1.83]; not decisive.
- The Q8 conversion is ~2.14× faster by mean RTF and ~2.18× faster by p50 latency, but CER is ~3.96 points worse, worse in all four languages.

The candidate is a useful low-latency compact CPU option, not the default accuracy choice. Its conversion is separate from the official gated SraVaani checkpoint and from the third-party Sherpa INT8 export. The conversion card warns that punctuation/capitalization are omitted and long audio, Urdu and Kashmiri have limitations. Full report: `docs/SOVEREIGN_SRAVAANI15_GGUF_Q8_CPU_RESULTS_2026-12-29.md`.

## 29 December 2026 — results beyond the 30-clip FLEURS screen

### 100-clip-per-language SraVaani Sherpa INT8 replication

Run [52519216815](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52519216815) increased the FLEURS validation sample to 100 clips per language and used 5,000 sentence-group bootstrap replicates. On the exact 100 Bengali and 100 Hindi clips supported by the third-party Sherpa conversion, Pravega beam+LM scored 17.71% shared-language macro WER, against 21.59% for SraVaani Sherpa INT8. The paired Pravega-minus-SraVaani improvement was -3.88 pp (95% CI [-6.03,-1.93]). SraVaani was ~2.13× faster by mean RTF, but its CER was also substantially worse. This rejects the third-party Sherpa INT8 conversion as an accuracy teacher on this read-speech subset; it does not evaluate the official gated checkpoint or Q8 GGUF. Keep it as a fast reference only.

### Natural conversational-speech pilot

Run [52521591730](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52521591730) tested four CPU systems on 41 short segments from `eQOURSE/multilingual-speech` (CC BY 4.0): 9 Assamese, 11 Bengali, 12 Hindi and 9 Odia, from one source recording per language. No train/dev/test split is declared and no independent speaker split exists. Descriptive macro results:

| System | Macro WER | Macro CER | Mean RTF |
|---|---:|---:|---:|
| Pravega beam+LM | 63.44% | 51.98% | 0.253 |
| IndicConformer INT8 CTC | 55.80% | 40.52% | 0.154 |
| IndicConformer INT8 RNNT | 56.67% | 42.98% | 0.218 |
| SraVaani 1.5 GGUF Q8_0 | 69.75% | 64.90% | 0.113 |

CTC is strongest overall on this very small smoke sample; RNNT has stronger WER point estimates in Bengali/Hindi, while Pravega is marginally best on Odia. A coarse Latin-script-reference heuristic (13 segments) reports 82.0% WER CTC, 74.9% RNNT, 92.5% Pravega and 92.5% Q8_0; it is not token-level code-switch evaluation. All systems struggle badly on this sample.

**Decision:** use CTC as the leading CPU model for deeper conversational error analysis, but do not implement an automatic router based on a single recording per language. Prioritize licensed multi-recording, multi-speaker conversational data and annotated language spans. Do not pool these figures with FLEURS read-speech scores. See `docs/SOVEREIGN_NATURAL_INDIC_CONVERSATIONAL_PILOT_2026-12-29.md`.

## Humyn multi-speaker natural-speech track — actual three-language coverage

The pinned CC BY 4.0 Humyn dataset release contains Assamese, Bengali and Hindi, but no usable Odia rows. The first attempted four-language job [52526282888](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52526282888) failed before ASR inference when it correctly detected zero Odia recordings. The benchmark is now explicitly three-language and will not claim Odia coverage.

The strict natural-speech sampler requires two-speaker source recordings, at least two recording groups per language, at least two utterances per selected recording, and a balanced per-recording clip count. Confidence intervals resample complete source recordings within language. The dataset has a single publisher train split, so this is an evaluation-only diagnostic sample—not publisher-held-out or speaker-disjoint validation. The metrics artifact exports no audio, raw transcript or hypothesis.

The strict-sampler retry [52527909740](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527909740) is the authoritative run; 20 segments per language, 5,000 recording-group bootstrap replicates. The older three-language run [52527241826](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527241826) used an earlier sampler and is preliminary only. The main CPU CI [52527763686](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527763686) passed 112 tests after adding the strict sampler and language-coverage safeguards.

## Speaker-clustered IndicContextEval — clean rerun confirms a narrow RNNT lead

The corrected clean rerun [52551984895](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52551984895) completed every step and uploaded artifact `18158193378`. It supersedes the initial formatter-failed run [52524831906](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52524831906). The protocol and selected sample are unchanged: 228 evaluation-only segments from 30 Bengali, 30 Hindi and 19 Odia speakers, with a paired 2,000-replicate speaker-cluster bootstrap.

Clean rerun native-script metrics:

| System | Macro WER | Micro WER | Macro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|---:|
| Pravega beam+LM | 18.30% | 17.84% | 5.47% | 0.138 | 1.58 s |
| IndicConformer INT8 CTC | 17.78% | 17.19% | **5.01%** | **0.075** | **0.87 s** |
| IndicConformer INT8 RNNT | **17.22%** | **16.49%** | 5.08% | 0.107 | 1.22 s |
| SraVaani 1.5 Q8 GGUF | 24.13% | 24.03% | 17.08% | 0.096 | 1.16 s |

RNNT improves over Pravega by **1.10 WER percentage points** (paired speaker-cluster 95% CI **[+0.25, +1.92]**), with the interval excluding zero. The gain is concentrated in Bengali (+1.59 pp; CI [+0.32,+2.91]) and Hindi (+2.30 pp; CI [+1.11,+3.46]). Odia does not improve by point estimate (-0.61 pp; CI [-2.37,+1.20]). CTC is the fastest and lowest-CER point estimate, but its aggregate WER interval [-0.45,+1.40] crosses zero. The community Q8 GGUF conversion is materially worse than Pravega in native WER/CER.

**Decision:** keep `indiccontext-preview` as an explicit opt-in research route: RNNT for Bengali/Hindi, Pravega beam fallback for Odia and Assamese. Keep CTC available for latency-sensitive experiments. Do not alter the default route, and do not report this as a four-language win: IndicContextEval has no Assamese. See [the clean speaker-clustered report](SOVEREIGN_INDICCONTEXTEVAL_SPEAKER_CLUSTERED_RESULTS_2026-12-29.md).

## Next locked external test — Indic DiarBench

The next external natural-speech gate is the public `sarvamai/indic-diarbench` test set, pinned to revision `2edac741ebf5aa3b669dfef9a584ddb344d210e4`, with declared CC BY 4.0. It has 22 language configurations and a single test split, with 1,164 clips from 590 source recordings. The four SOVEREIGN pilot languages provide approximately 27.9 hours: Assamese 1.5, Bengali 12.6, Hindi 10.7 and Odia 3.1. The target-language test shards are approximately 3.12 GB in total. The dataset exposes source `recording_id`, a time-aligned `annotated_transcript`, and `dataset_type` (near-field, far-field, in-the-wild). See [the locked evaluation protocol](SOVEREIGN_INDIC_DIARBENCH_LOCKED_TEST_PROTOCOL_2026-12-29.md).

Important constraints:
- This is the locked test set. Do not train, tune, pseudo-label, calibrate or select model variants on these rows.
- Aggregate and bootstrap by `recording_id`, never by clip. Multiple clips from the same recording are dependent.
- The current SOVEREIGN backends output text but not diarization. The first planned score is ASR-only oracle-turn crop WER/CER on non-overlapping speaker turns. It must not be labelled DER, cpWER, WDER or full speaker-attributed ASR.
- Exclude overlapping turns from the primary turn-crop score and report overlap exclusions. Do not pretend local in-the-wild speaker labels are stable across recordings.
- Keep results separate by language and acoustic condition. Never fill missing condition/language scores.
- No audio, transcript text, sample IDs, recording IDs, speaker IDs or demographics may be included in GitHub artifacts.

A metadata-only preflight has passed:
- Runner: [Actions run 52566974313](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52566974313), artifact `18163564528`.
- Code: `experiments/indic_diarbench_preflight.py`; tests: `experiments/test_indic_diarbench_preflight.py`; workflow: `.github/workflows/sovereign-indic-diarbench-preflight.yml`.
- All 22 language configs declare the locked `test` split. The four target Parquet footer schemas were checked with HTTP range reads, with zero row batches/audio/transcript values read. All 12 unit tests passed.
- Footer metadata reports 27 Assamese, 104 Bengali, 94 Hindi and 48 Odia test clips (273 total) across four Parquet files and 32 row groups. It confirms the required source `recording_id` and nested `speaker_id`, `transcript`, `start_time`, `end_time` fields. Audio is a Parquet struct containing `bytes` and `path`.
- The dataset README's usage snippet has an inconsistent alias (`sarvam/indic-diarbench-new`); use only the canonical repository `sarvamai/indic-diarbench` and pinned revision above.

## Frozen evaluator and next gate

The shared contract, evaluator and synthetic tests are implemented:
- Contract: `experiments/indic_diarbench_contract.py`.
- Runner: `experiments/indic_diarbench_evaluator.py`.
- Synthetic tests: `experiments/test_indic_diarbench_evaluator.py`.
- Synthetic-only CI: `.github/workflows/sovereign-indic-diarbench-evaluator-tests.yml`.
- Manual synthetic-silence model-cache preflight: `.github/workflows/sovereign-indic-diarbench-model-preflight.yml`.
- Manual locked-test workflow: `.github/workflows/sovereign-indic-diarbench-locked-evaluation.yml`.

The evaluator implements two distinct scoring tracks. Track A is the primary non-overlapping ASR track, with 150 ms context padding. Track B scores cross-speaker-overlapping turns as a separate stress test; it is never pooled into Track A. Both tracks use matched crop hashes, per-language/per-condition aggregates and paired recording-cluster bootstrap intervals. The first runnable model matrix is Pravega beam+LM plus the third-party public IndicConformer INT8 ONNX CTC/RNNT export; this is not the official NeMo checkpoint or a complete publisher comparator matrix.

**Synthetic-only CI passed** in [Actions run 52575114432](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52575114432): compilation, 20 synthetic tests (including Unicode extended-grapheme CER) and the no-dataset/no-model-network guard. Audio crops use a temporary disk spool and one-crop-at-a-time inference, with cleanup on success or failure. **CPU-only model-cache preflight passed** in [Actions run 52575295100](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52575295100), artifact `18168230772`: PyTorch `2.6.0+cpu`, four threads, all 27 active ONNX sessions on `CPUExecutionProvider`, peak RSS 2,812.71 MB, IndicConformer load 8.98 s. Synthetic one-second silence mean inference was 0.212 s CTC, 0.219 s RNNT and 0.414 s Pravega beam; these are warmup readiness timings, not representative speech latency. The manifest confirms zero dataset rows/audio/transcripts accessed. Publisher TEST rows remain unopened.

## Current strategic priority

1. Review the passed model-preflight manifest against the competitive registry and frozen evaluator SHA. The local CPU backends are cached and synthetic-smoke-tested, with all ONNX sessions explicitly on CPU.
2. Before opening the publisher TEST set, make a deliberate one-shot decision. The manual-only workflow requires the explicit `RUN_ONCE` input; do not dispatch automatically or during code validation.
3. Once explicitly authorized, run the one-time full 273-clip evaluation offline and publish only the aggregate summary. If authorization is not given, keep TEST unopened and retain this milestone as a reproducible readiness result.
4. Preserve Track A as the primary score and Track B as a separate overlap stress result. Report per-language/per-condition denominators, recording-cluster intervals, overlap exclusions, RTF, p50/p90 latency and peak RSS. Do not use the results for tuning, model selection or default routing.
5. Continue student work only from the legal/data provenance gate and DEV protocol. The Whisper-Tiny experiment is a plumbing smoke test, not a competitive model; the S0/S1/S2 multi-teacher ablation remains blocked on its speaker-disjoint training manifest.

No global superiority claim against Sarvam, Gemini or all 22-language systems follows from the current evidence. All changes remain on the isolated research branch; `main` is untouched.
