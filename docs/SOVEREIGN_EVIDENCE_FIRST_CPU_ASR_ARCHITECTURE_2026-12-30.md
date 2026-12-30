# SOVEREIGN — evidence-first, CPU-first ASR architecture

**Date:** 30 December 2026  
**Initial scope:** Assamese, Bengali, Hindi and Odia  
**Status:** research hypothesis and executable CPU prototype; no accuracy gain is claimed

## Executive decision

Stop treating a free-GPU fine-tuning run as the next critical milestone. The next milestone is to build and test an **evidence-first recogniser system** around the strongest existing local models.

The first implementation is a CPU-trained, speaker-safe **adaptive evidence router**. It learns from human-gold TRAIN examples which pinned recogniser is most trustworthy for each kind of utterance, then selects a recogniser using confidence, peer disagreement, script consistency, duration, SNR, domain and model/language reliability. It is evaluated on speaker-disjoint DEV against the best single recogniser selected using TRAIN only and against an explicitly non-deployable oracle upper bound.

This is not a new acoustic recogniser and does not yet beat Gemini, Saaras, TinyASR, SraVaani or another system. It is a falsifiable route to improving the complete CPU recognition system without training a large neural acoustic model.

## First principles

An ASR output is the result of at least three sources of evidence:

1. **Acoustic evidence:** what the waveform supports—phonetic sequence, timing, speaker overlap, channel/noise and prosody.
2. **Language evidence:** which word sequence is plausible in the language, dialect, domain and code-switch context.
3. **Decision evidence:** which available candidate is reliable for this utterance, and when extra compute or human review is justified.

Making one recogniser larger improves only part of this chain. It does not guarantee that the recogniser is best on every speaker, dialect, recording condition or domain. A second recogniser is useful only when its errors differ from the first recogniser's errors.

Before building an ensemble, measure **oracle headroom**: on exactly the same utterances, how much lower could WER be if the best existing candidate were selected for each utterance? This score is an upper bound, not a usable system. If the upper bound is close to the best single system, there is little value in a complicated combiner. If there is material headroom, a learned router or later span-level combiner may be worthwhile.

## Why this direction is grounded in evidence

### SOVEREIGN measurements show conditional model strength

On the current 228-segment, 79-speaker IndicContextEval sample (Bengali, Hindi and Odia; read/extempore and native/code-mixed slices), the measured macro native WERs were:

| Candidate | Macro WER | Mean latency |
|---|---:|---:|
| IndicConformer INT8 RNNT | 17.06% | 2.23 s |
| IndicConformer INT8 CTC | 17.78% | 2.02 s |
| Pravega beam + LM | 18.30% | 3.76 s |
| Telegram TinyASR INT4 | 20.98% | 0.89 s |
| Community SraVaani Q8 GGUF | 24.02% | 2.50 s |

RNNT is a supported aggregate improvement over Pravega on this sample, but the per-language pattern is not uniform: RNNT improves Bengali and Hindi while Odia remains a gap. TinyASR is much faster, but its Hindi regression makes it unsuitable as a universal accuracy teacher. The sample does not include Assamese and is not a full turn-taking benchmark. These are research measurements, not a deployment promotion.

The earlier FLEURS read-speech and Common Voice speaker-grouped results also show that TinyASR can be useful on some tasks while failing on contextual Hindi. Those already-consumed evaluation sets must not be reused for router fitting, model selection, pseudo-labelling or calibration.

### External research changes our training assumptions

- Mahapatra and Jana's 2026 AACL-IJCNLP study evaluated eight systems on speaker-disjoint IndicVoices Assamese, Bengali, Hindi and Odia. It reports unfine-tuned IndicConformer-600M as the strongest overall in-domain reference; among evaluated fine-tuned audio-language models, Phi-4-Multimodal-Instruct led on three of four languages. This is an external paper result, not a SOVEREIGN reproduction. https://aclanthology.org/2026.aacl-srw.38/
- Sequential Adapter Stacking (2026) reports 5–8% relative WER reductions over full fine-tuning for unsupported low-resource languages including Assamese, with gains persisting at one hour of target data. It supports careful transfer/adapter experiments, not the idea that a new small acoustic model can be trained from scratch on a few clips. https://arxiv.org/abs/2609.15758
- CAFE (2026) reports that feature-distillation losses can help some low-resource languages while damaging others if they alter shared representations. Its 254M student still trails its 600M teacher and the work uses very large training resources. This is a reason not to add feature losses blindly or claim distillation is compute-free. https://arxiv.org/abs/2610.19134
- A 2026 SR-CEM paper reports that beam token score/rank features can calibrate token/word confidence better than raw softmax confidence on its evaluated English/Dutch settings. That evidence motivates the optional `beam_score_per_token`, `beam_margin_mean` and `beam_rank_mean` fields in this prototype; it does **not** establish that these summary features transfer to Assamese, Bengali, Hindi or Odia. We must test their incremental value against confidence-only features on speaker-disjoint Indic DEV. https://arxiv.org/abs/2607.29299
- A 2026 Agentic Data Sampling Framework uses error-driven linguistic analysis (phonological, morphological and syntactic) to prioritize multilingual ASR training examples. It motivates our planned human-review queue, but the approach is not a SOVEREIGN result and its training loop uses a different backbone/resource setting. https://arxiv.org/abs/2610.36538
- Model-output voting is not new: NIST's ROVER system has combined independent ASR hypotheses since 1997. Later ASR quality-estimation work ranks hypotheses before combination. SOVEREIGN must not claim invention of voting or confidence-based system combination. https://www.nist.gov/publications/post-processing-system-yield-reduced-word-error-rates-recognizer-output-voting-error and https://arxiv.org/abs/1706.07238

The proposed research contribution is the particular **CPU-first, speaker-safe, version-pinned, language/domain-conditioned decision pipeline** and its measured behaviour on the four Indic languages. Whether that integration is sufficiently novel for a research claim remains unproven and requires a separate literature review.

## Architecture: SOVEREIGN Evidence-First Router

### Stage 1 — candidate generation

For the research/training pass, run at least two genuinely different recognisers on the same speech segment. This complete candidate fan-out lets us measure complementarity and oracle headroom. Initial candidates are local/offline systems already present in the SOVEREIGN evaluation stack:

- IndicConformer RNNT and CTC: separate decoders, not aliases for one output.
- Pravega beam + language model.
- TinyASR INT4: include only where its language/domain evidence justifies it; never assume Hindi reliability.
- Official SraVaani 1.5 may be added after the account holder's gate and licence review. A community GGUF/INT8 conversion is not a substitute.

Candidate weights, code/runtime revisions and decoding settings must be pinned. A hosted system such as Gemini or Saaras can be added only as an explicitly authorised comparison: same audio, reference policy and normalizer, with external audio transfer and any billing approved first. No hosted API request is made by this CPU prototype.

### Stage 2 — learn reliability from human-gold TRAIN only

For each utterance and candidate, derive privacy-safe features from candidate outputs and non-identifying recording metadata:

- confidence, normalised using TRAIN-only statistics for that model and language;
- beam-search evidence where the decoder exposes it: mean per-token log score, mean top-vs-alternative margin, and mean token rank, each standardized separately per model/language with missing-value flags;
- average textual agreement with other candidates;
- target-script and Latin-script fractions, without treating code-switching as automatically wrong;
- relative transcript length and token count;
- recording duration and optional SNR;
- model's historical language-specific WER prior, computed leave-one-speaker-out while creating TRAIN features;
- fixed language, domain and candidate-system indicators.

The target for each TRAIN utterance is the candidate (or tied candidates) with the lowest WER against its **human-gold** reference. A small listwise-softmax model is fitted with ordinary CPU arithmetic. No acoustic weights are updated. Pseudo-labels are not accepted as references for training this gate.

This is a selection problem, not majority voting. Raw confidence from different models is not compared directly; it is standardized within each model/language using TRAIN only.

**Compute boundary:** the current prototype is a candidate selector, not yet a compute-saving cascade. Its research pass consumes all candidate outputs for a clip. A later production cascade should run one inexpensive first-pass recogniser, accept high-confidence clips, and invoke a second specialist only for clips predicted to be risky. That fast-path/escalation gate must be separately calibrated and shown to reduce end-to-end CPU cost without sacrificing accuracy. Do not claim this saving until it is implemented and measured.

### Stage 2.5 — spend annotation effort where the system is uncertain

Once the initial TRAIN/DEV split is frozen, run candidate engines over additional approved TRAIN-only speech. Build a private review queue from:
- high disagreement between recognisers;
- low or poorly calibrated confidence;
- mismatch between predicted language and native-script evidence;
- under-covered language/domain/speaker groups;
- rare code-switch, named-entity, accent, channel and phonological conditions.

Select review clips with explicit language/domain quotas and speaker diversity. Have a human create or correct the gold transcript. Teacher agreement is a prioritisation signal, never a replacement for ground truth. Never put publisher TEST or the locked final set into this queue. This active-acquisition stage is a planned extension; it is not yet implemented by the current router.


### Stage 3 — measure on speaker-disjoint DEV

The tool reports three distinct results:

1. **Train-selected static route:** best single candidate per language, selected only by TRAIN WER.
2. **Adaptive CPU route:** the trained policy selects a candidate per DEV utterance without seeing its gold reference.
3. **Oracle upper bound:** the lowest-error candidate is selected per DEV utterance using the DEV reference. This is diagnostic only and must never be deployed or used for tuning.

The adaptive-versus-static difference is accompanied by a paired speaker-cluster bootstrap interval. The report includes per-language WER, selected-system counts and latency where supplied. It does not include hypotheses, references, clip IDs or speaker HMACs.

### Stage 4 — escalate only where evidence says it is useful

If the oracle upper bound is not materially better than the static route, stop ensemble work: the available models do not have enough complementary errors to justify extra complexity. Improve the acoustic candidate, data coverage or domain match instead.

If oracle headroom is material and the adaptive route captures it on speaker-disjoint DEV, add a second-stage **hard-span verifier**:

- identify only spans where candidates disagree or confidence is poorly calibrated;
- re-run a stronger local decoder on a context-padded crop, not the entire recording;
- retain competing native-script/akshara sequences where the acoustic decoder exposes them;
- use a local language model or domain lexicon only to re-rank acoustically supported candidates;
- never insert a word solely because it is linguistically plausible;
- preserve English/Indic code switches and named entities as separate evaluation slices.

A span-level acoustic lattice is a later experiment, not part of the current router. Do not implement it until oracle headroom has been measured and selected runtimes expose usable timestamps, logits or N-best hypotheses.

### Stage 5 — build a genuinely owned recogniser only after the system-level win

The adaptive cascade is not the final SOVEREIGN-owned acoustic model. It is a CPU-first way to find where each existing model succeeds, collect reliable error maps and create better training targets. Once lawful speaker-diverse gold data and high-quality teacher outputs exist, transfer the measured behaviour into an independently owned model:

- start with an already strong speech encoder; avoid another tiny from-scratch GRU/CTC experiment;
- use language-routed adapters or sequential adapter stacking as ablations, preserving shared layers that transfer well;
- use sequence-level distillation first; add feature distillation only if gradient/ablation evidence supports it;
- keep human gold and teacher pseudo-labels separate; pseudo-label TRAIN only and require model revision provenance;
- measure every language/domain/seed; do not let high-resource Hindi dominate Assamese or Odia;
- quantify compression only after float-precision quality passes.

A full new multilingual acoustic foundation model cannot be honestly promised on CPU-only resources. The current CPU route can improve the **system** and train its small decision layer; it does not make large-scale acoustic pretraining free.

## Executable prototype

Implementation: experiments/evidence_first_router.py  
Tests: tests/test_evidence_first_router.py  
CI: .github/workflows/sovereign-evidence-first-router.yml

The prototype:

- accepts a private JSONL with TRAIN/DEV rows and human-gold references;
- rejects TEST and pseudo-reference rows;
- requires speaker HMACs and rejects TRAIN/DEV speaker overlap;
- requires pinned candidate revisions and refuses revision drift;
- trains the selector on TRAIN only, with leave-one-speaker-out reliability priors;
- evaluates adaptive/static/oracle WER on DEV and performs speaker-cluster bootstrap;
- supports inference-time candidate selection without a reference;
- writes an aggregate-only report and a small CPU policy; no per-row text, clip IDs or speaker HMACs are exported.

This tool is a research prototype. Its built-in Unicode WER normalizer is not a replacement for the official SOVEREIGN benchmark scorer. External comparisons must use identical audio, transcript normalization, language coverage, segmentation and reference policy.

### Private input schema and CPU command

The input is one JSON object per clip. Keep this entire file on protected local storage because it contains human references and per-model hypotheses. Use an opaque clip ID and the existing 64-character speaker HMAC from the local data auditor.

Required row fields: `clip_id`, `language`, `split` (`train` or `dev`), `speaker_hmac`, `reference_gold`, `reference_source` (must be `gold`), and at least two hypotheses. Each hypothesis has `system_id`, `model_revision` (a 40/64-character SHA or exact pinned release identifier), and `text`. Optional fields include model `confidence`, `beam_score_per_token` (mean per-token log score, -100 to 0.01), `beam_margin_mean` (non-negative top-vs-alternative margin), `beam_rank_mean` (mean token rank, 1–10000), `latency_ms`, clip `duration_seconds`, `snr_db`, and controlled `domain` (`read`, `extempore`, `conversation`, `code_mixed`, `telephony`, `noisy`, `broadcast_news` or `unknown`).

Run locally after producing the same-audio candidate hypotheses:

```bash
python experiments/evidence_first_router.py \
  --input /secure/data/evidence_hypotheses.jsonl \
  --policy-out /secure/output/evidence_router_policy.json \
  --summary-out /secure/output/evidence_router_report.json \
  --bootstrap-reps 2000
```

Do not commit or upload the input JSONL, candidate hypotheses, reference transcripts, clip IDs or speaker HMACs. Only the policy file and aggregate-only report are candidates for review. The existing CLI prints the aggregate report only.


## Local matched-hypothesis generation

Runner: `experiments/generate_evidence_hypotheses.py`

This runner connects the CPU router to the local `sovereign_fast.transcribe` API from the competitive inference branch. That package must be present in the local checkout (it is currently part of the separate competitive-programme PR #4; the evidence-router PR does not silently vendor or copy it).

It supports these pinned local candidate routes:

| Candidate flag | Backend | Availability |
|---|---|---|
| `indicconformer-rnnt` | IndicConformer 600M INT8 RNNT ONNX | Assamese, Bengali, Hindi, Odia |
| `indicconformer-ctc` | IndicConformer 600M INT8 CTC ONNX | Assamese, Bengali, Hindi, Odia |
| `pravega-beam` | Pravega beam + LM | Four target languages |
| `pravega-greedy` | Pravega greedy | Four target languages |
| `sravaani-1.5` | SraVaani 1.5 INT8 | Bengali and Hindi only |

The source manifest is private JSONL with one row per clip and required fields `clip_id`, `language`, `split` (`train`/`dev`), `speaker_hmac`, `reference_gold`, `reference_source=gold`, and local `audio_path`. Optional fields are `domain`, `duration_seconds`, and `snr_db`. Audio must already have been lawfully acquired and placed on protected local storage. The tool rejects TEST/pseudo rows, missing audio, unsupported domains, speaker overlap and duration mismatch.

Example, from the research checkout where `sovereign_fast` exists:

```bash
python experiments/generate_evidence_hypotheses.py \
  --input /secure/data/indic_train_dev_gold.jsonl \
  --output /secure/data/indic_candidate_hypotheses.jsonl \
  --summary /secure/data/indic_candidate_summary.json \
  --candidates indicconformer-rnnt pravega-beam indicconformer-ctc \
  --threads 2
```

Add `--offline` to forbid model downloads and use cached pinned weights only. The runner asks for no GPU, hosted API or paid service. It loads one candidate at a time to bound memory, reuses the shared IndicConformer model across the four languages within a candidate pass, and writes an aggregate-only summary separately.

**Privacy boundary:** the generated hypotheses JSONL contains the human reference, model outputs, clip IDs and speaker HMACs. Keep it local. Never commit it, upload it as a CI artifact, or attach it to this chat. Only the aggregate summary is safe to review.

**Score availability:** the existing inference wrapper returns top-1 text and elapsed time, but does not currently expose model token probabilities, beam ranks or token-level margins. Therefore this runner does not fabricate confidence or beam fields. Those optional router features remain missing until a decoder interface provides real scores. A later adapter change must capture genuine decoder evidence and be tested for numerical meaning before it is used.

## Data, privacy and benchmark contract

- Build TRAIN/DEV from newly approved data, preferably a speaker-grouped internal split from IndicVoices TRAIN after access, rights and schema checks.
- Do not tune on already-consumed FLEURS/Assamese/Common Voice/IndicContextEval or publisher TEST splits used by earlier SOVEREIGN work.
- Keep source audio, references, raw speaker IDs, HMAC keys and per-row hypotheses on protected local storage.
- Use only non-identifying speaker HMACs in private manifests; public CI uses synthetic fixtures only.
- Use immutable corpus/model revisions. Keep one exact decoder configuration per candidate.
- If a hosted comparator is added, do not send audio or incur charges without explicit approval.
- Any final test must be newly collected or demonstrably untouched, frozen before the final model/policy is chosen, and evaluated once.

## Promotion gates

The adaptive route remains research-only until all of these pass:

1. The speaker-cluster 95% CI for adaptive-vs-static macro WER improvement has a lower bound above zero on speaker-disjoint DEV.
2. No language regresses materially; target a maximum 0.5 absolute WER-point regression per language unless a pre-registered task-specific trade-off is justified.
3. The adaptive route captures a meaningful fraction of oracle headroom; report the oracle gap rather than hiding it.
4. CPU latency, p95 latency, peak memory and model loading overhead are measured on the same hardware as static candidates.
5. The result repeats on a new locked speaker-disjoint final set with no tuning.
6. The production CLI has explicit opt-in preview routing until the evidence gate is met. Defaults remain untouched.

## Immediate run sequence

1. Use the Kaggle CPU notebook experiments/kaggle_indicvoices_access_preflight.ipynb to verify account-approved IndicVoices access and freeze its revision. This step does not require a GPU.
2. Build private speaker-grouped TRAIN/DEV manifests from approved TRAIN material; independently audit publisher VALID speaker overlap before deciding whether it can serve as DEV.
3. Run pinned local candidates over the same TRAIN/DEV clips. Keep each hypothesis local and attach exact model revision, language, confidence if available, latency and decode settings.
4. Run evidence_first_router.py against the private manifest. Inspect per-language results, oracle headroom and speaker-cluster CI.
5. If the gate does not win, keep the best single system and improve the actual acoustic/data gap.
6. If it wins and repeats, add hard-span verification. Only later distil the measured system into a standalone SOVEREIGN acoustic student.

## Research references

- Mahapatra & Jana (2026), AACL-IJCNLP: https://aclanthology.org/2026.aacl-srw.38/
- Dang, Qian & Knill (2026), Sequential Adapter Stacking: https://arxiv.org/abs/2609.15758
- Liu et al. (2026), CAFE: https://arxiv.org/abs/2610.19134
- Fiscus (1997), NIST ROVER: https://www.nist.gov/publications/post-processing-system-yield-reduced-word-error-rates-recognizer-output-voting-error
- Jalalvand et al. (2017), ASR system quality estimation: https://arxiv.org/abs/1706.07238
