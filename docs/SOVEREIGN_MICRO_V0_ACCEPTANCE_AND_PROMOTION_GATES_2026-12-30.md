# SOVEREIGN Micro-v0 — acceptance and promotion gates

**Date:** 30 December 2026  
**Status:** The corrected 64-update pretrained Indic Zapformer adaptation is **rejected for promotion**. Its EMA seed bug is fixed and live/EMA tensors now track (relative L2 0.004998), but on the same 90 FLEURS DEV clips the corrected adapted EMA INT4 scored 19.111% macro WER / 4.702% macro CER, behind the upstream INT4 reference at 18.826% / 4.640%. The corrected EMA INT8 scored 19.272% / 4.762%; live-weight exports regressed further. Keep the upstream INT4 pack as the only validated deployment reference. A corrected replay-balanced follow-up is now running with native CPU evaluation at beam 4 and beam 1; no adapted checkpoint is promoted.  
**Scope:** Four-language compact student candidate: Assamese (`as`), Bengali (`bn`), Hindi (`hi`) and Odia (`or`).

This document turns the existing benchmark evidence into explicit decisions for the first genuine Zapformer-v10/TDT student. It is deliberately conservative: code compilation, a dry-run, a falling training loss, a successful checkpoint save, and a synthetic CI test are not ASR-quality evidence.

## 1. Current evidence and what it actually says

| Evidence set | Matched result | Interpretation and limitation |
|---|---|---|
| FLEURS VALIDATION, 120 clips (30/language) | TinyASR INT4 macro WER 17.53%; IndicConformer INT8 CTC 19.91%; Pravega beam 20.75% | TinyASR is a strong read-speech/CPU challenger. The paired interval against IndicConformer includes zero. FLEURS rows do not provide stable speaker IDs; this is sentence-group uncertainty, not speaker-disjoint natural-speech proof. |
| Common Voice 19, 454 matched clips / 287 speakers | TinyASR improved macro WER by 4.41 pp over Pravega; speaker-cluster 95% CI 2.64–6.38 pp | Encouraging read-speech result, but the publisher TEST sample has been consumed for this candidate. It is permanently excluded from later training, tuning, routing and checkpoint selection. |
| IndicContextEval, 228 segments / 79 speakers | IndicConformer RNNT 17.06% macro native WER; Pravega 18.30%; TinyASR INT4 20.98%. TinyASR was 2.68 pp worse than Pravega (speaker-cluster 95% CI: 0.98–4.62 pp worse). | This is stronger contextual evidence for Bengali, Hindi and Odia. It contains no Assamese and is not a complete two-speaker/noisy-field benchmark. Hindi is a clear TinyASR regression; Odia remains unresolved. |
| Initial SOVEREIGN BiGRU/CTC student | 100% WER on TRAIN and VALIDATION; 99.94% blank top-1 frames in the 16-clip gold-only test | Rejected negative control. Do not scale or revive this CTC recipe by adding updates. |
| IndicConformer-600M partial CTC adaptation | FLEURS DEV macro WER 16.87% → 16.32%; Assamese 18.88% → 19.36% | Useful warm-start signal, but not promotion-eligible; Assamese regressed and the adapter still requires the 2.52 GB base checkpoint. |
| Zapformer-v10/TDT Micro-v0 | 128 CPU scratch TDT diagnostic updates and corrected 64-update pretrained adaptation completed. The warm-start converter now seeds both `model` and `model_avg` with identical pretrained tensors; a synthetic round-trip test verifies equality. Pretrained and adapted INT8/INT4 TZF7 exports load in the native C API after shared-vocabulary metadata correction. | The corrected 64-update checkpoint was evaluated by native C API on the same 90 FLEURS DEV clips (30 each Assamese/Bengali/Odia), beam 4, two CPU threads. Upstream pretrained INT4: 18.826% WER / 4.640% CER; exported pretrained INT4 reproduces it. Pretrained INT8: 19.441% / 4.763%; adapted live INT8: 21.768% / 5.640%; adapted live INT4: 23.674% / 6.429%; corrected adapted EMA INT8: 19.272% / 4.762%; corrected adapted EMA INT4: 19.111% / 4.702%. Corrected live-vs-EMA relative L2 is 0.004998 across 574 tensors. The EMA initialization bug is fixed, but the adaptation still trails upstream INT4 by 0.285 pp WER and 0.062 pp CER; **no promotion**. The earlier 24-clip Python DEV improvement is diagnostic only and does not override native results. Publisher TEST was not accessed. A new 5-language replay-balanced 32-update workflow now includes the same EMA-seed patch, exports both baseline and adapted weights, and compares native CPU output at beam 4 and beam 1 on 90 matching DEV clips; run #52997226324 is in progress. All adaptation runs remain CPU FP32 TDT diagnostics, not CUDA/T4 training claims. |

Sources and artifacts:
- [Competitive gap review](SOVEREIGN_COMPETITIVE_GAP_REVIEW_2026-12-30.md)
- [Speaker-grouped IndicContextEval results](SOVEREIGN_INDICCONTEXTEVAL_SPEAKER_CLUSTERED_RESULTS_2026-12-29.md)
- [TDT data plan](SOVEREIGN_INDICVOICES_TDT_DATA_PLAN_2026-12-30.md)
- [TinyASR student runbook](SOVEREIGN_TINYASR_MICRO_TRAINING_RUNBOOK.md)
- [IndicContextEval × TinyASR workflow](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52721515888)
- [FLEURS matched TinyASR workflow](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52682848577)
- [Common Voice speaker-grouped workflow](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52717296674)

## 2. Research priority decision

Do not assume a small student trained from scratch is the shortest path to flagship quality.

**Track A — high-accuracy foundation (priority):** start from the strongest lawfully usable in-domain pretrained foundation that can be reproduced locally. The current leading candidate is the official AI4Bharat IndicConformer-600M hybrid checkpoint, subject to exact checkpoint/source pinning and training-stack reproduction. Fine-tune on verified human-gold, speaker-audited natural speech first. Keep CTC and RNNT as separate decoder/branch ablations. The previous partial CTC adapter is not a successful final result.

**Track B — compact offline student (parallel, gated):** retain Zapformer-v10/TDT Micro-v0 as a research candidate. Do not call it a flagship or spend on large-scale training until the actual four-language data bundle and CUDA/k2/icefall environment pass preflight. Compare scratch training with a correctly compatible pretrained/warm-start path where licensing and model-family boundaries allow it. Hindi Zipformer weights must never be copied into a Zapformer model.

**Distil only after a teacher wins:** a compact student should learn from a validated high-accuracy model and human-gold speech. TinyASR agreement is a noise filter, not truth. Hindi TinyASR pseudo-labels remain disabled for natural/contextual speech until a separate Hindi DEV qualification passes.

## 3. Data and split gates

Before any real training:

1. Pin the full immutable dataset revision, source license and preparation code for every corpus.
2. Use only permitted TRAIN examples for optimization and pseudo-labelling. IndicVoices `valid` and FLEURS `validation` are development-only. Do not invent an IndicVoices publisher TEST split.
3. HMAC speaker IDs with a private key. Keep raw IDs, audio, transcripts, per-clip hypotheses and keys out of public CI artifacts.
4. Audit TRAIN/DEV speaker overlap and cross-corpus duplicates by audio hash. If a speaker appears in both TRAIN and DEV, remove the overlap or hold out the complete speaker before any teacher inference.
5. Keep development audio and references fixed across every candidate model. Record audio hashes, corpus revision, language, duration, reference version, normalizer version, model revision and decoding configuration.
6. Keep publisher TEST and any previously consumed test sample locked. A fresh, never-consumed speaker-disjoint final set is required for a release-level claim.

The current 2,048-clip IndicVoices archive sample is only an engineering smoke cap, not a sufficient final training corpus. It must first be materially prepared from the real source, validated, converted to Lhotse and audited. The 12-clip FLEURS decode is only a data-access smoke test.

## 4. Matched evaluation protocol

Every evaluated system must receive the exact same waveform bytes and the same permitted language hint, task mode and reference. Pin each open model and runtime to an immutable revision. For hosted models, record endpoint/model generation, region, prompt/decoding options, timestamp and API version. Do not compare publisher leaderboard numbers against our own scores.

Report the following independently:

- **Read speech:** FLEURS and a fresh speaker-disjoint read-speech DEV set.
- **Extempore and conversational speech:** speaker-disjoint natural speech with verified human references.
- **Code-switching:** native-script references, with language-switch slices reported separately.
- **Noisy and multi-speaker speech:** only where the data has reliable annotations and suitable task definitions.
- **Per-language:** Assamese, Bengali, Hindi and Odia, not just an aggregate.

Primary metric is native-script WER using a frozen, documented Unicode normalizer. Report native-script CER as a co-primary quality guard, including the exact definition (code points, whitespace handling and punctuation policy). Also report macro (equal language weight) and micro scores, plus each language/domain cell. Do not transliterate references or silently normalize away script errors.

Use paired bootstrap resampling over speakers, stratified by language, with at least 2,000 replicates. Use the same bootstrap draws for every system on the same recordings. Sentence-group resampling may be shown for FLEURS, but must not be described as speaker-cluster confidence intervals. Publish denominators, speaker counts, model coverage and missing-language cells.

### Required comparison set

At minimum, include the strongest measured in-scope baseline for every matched domain:

- TinyASR INT4 and Pravega greedy/beam as compact/offline references.
- IndicConformer CTC and RNNT as the strongest currently measured contextual baselines.
- The official SraVaani 1.5 checkpoint, not merely an unverified community conversion, after the required gated access and license review.
- Saaras V4 and Google's current dedicated Transcribe generation only after the account holder explicitly authorizes audio transfer and any billing. Keep Gemini 3.5 Transcribe as a separately labelled prior-generation comparator, not a substitute for the current endpoint.
- Other models only where exact language coverage, license, task and model revision are verified.

No external API request, gated download, license acceptance or paid compute is implied by this protocol.

## 5. Promotion gates

### Gate 0 — executable candidate

- Actual model training has completed and produced a checkpoint with a recorded SHA-256.
- Training data, code, config, tokenizer and environment are pinned.
- The checkpoint can be loaded from a clean environment and transcribes real held-out clips without blank-output collapse, decoder failure or language-ID leakage.
- A falling loss or successful trainer exit alone does not pass this gate.

### Gate 1 — four-language development qualification

Run the candidate on a fresh, speaker-disjoint DEV set covering all four target languages and the domains above.

For a candidate to advance:

1. Four-language macro WER must beat the strongest eligible matched baseline on the primary natural-speech DEV set by at least **1.0 absolute percentage point**.
2. The paired speaker-cluster 95% confidence interval for the macro-WER improvement must exclude zero in the candidate's favour.
3. No language may regress by more than **1.0 absolute WER point** versus its strongest eligible matched baseline.
4. No language may regress by more than **0.5 absolute CER point**. Any WER/CER trade-off must be disclosed and reviewed, not hidden behind an aggregate.
5. Read-speech and natural-speech outcomes must be reported separately. A read-speech win cannot compensate for a contextual or code-switch regression.
6. The result must be reproducible from the pinned manifests and command, with at least two independent inference reruns. Training-seed variability is reported; final release qualification should use at least three training seeds where compute permits.

These are predeclared project acceptance thresholds, not a claim that any current candidate meets them.

### Gate 2 — locked final confirmation

- Freeze a new speaker-disjoint final set before examining model outputs.
- Confirm the same direction of improvement on the locked set without tuning on it.
- Test all four languages and each required domain; missing language coverage blocks a four-language claim.
- Publish per-language and macro WER/CER, paired confidence intervals, sample/speaker counts, model/checkpoint hashes and all evaluation settings.
- Keep all raw audio, reference text and per-record hypotheses private unless redistribution is explicitly permitted.

### Gate 3 — compact release and runtime

Only after Gate 2:

- Export/quantize the accepted float model; measure the actual pack size (the 20 MiB Micro target is a target, not a measured result).
- Re-run the same locked evaluation after quantization.
- Report CPU model, thread count, peak RAM, cold-start time, warm latency, real-time factor and streaming latency at defined chunk sizes.
- Require quantization to remain within the same per-language quality non-regression limits.
- Check redistribution rights for every model component, tokenizer, decoder and dataset-derived artifact.

## 6. Claim language

Allowed before the gates: “SOVEREIGN has a reproducible benchmark and training pipeline under development.”

Allowed after a limited DEV result: “SOVEREIGN outperformed [named baselines] on [named languages, dataset, split and task] under a matched evaluation.”

Not allowed without broad locked evidence: “SOVEREIGN beats every speech model,” “best in India,” “outperforms Gemini/Saaras,” or “supports all Indian languages.”

The current experimental scope is four languages. Expand to additional Indian languages only after acquiring suitable licensed data and repeating the language-specific training, speaker-disjoint evaluation and promotion gates. A 22-language claim requires evidence in every claimed language.

## 7. Immediate execution order

1. Complete the real, local four-language corpus materialization and speaker/duplicate audit. No real IndicVoices audio has been processed by the existing synthetic CI tests.
2. Verify the exact 600M foundation checkpoint and environment, then run a bounded, authorized GPU smoke using the already prepared notebook and human-gold TRAIN/DEV manifests. No Kaggle credentials or GPU session is currently verified; no paid job is authorized.
3. Run the first real foundation fine-tune and evaluate the untouched base versus the adapted checkpoint on the exact same speaker-disjoint DEV waveforms.
4. Continue the TDT Micro-v0 path only as a compact-student experiment with a valid real-data bundle and compatible upstream training stack.
5. Distil/quantize only after a foundation model passes Gate 1; use Gate 2 for any public superiority claim.

**Current blocker:** the account holder must make gated dataset access available and provide an authorized free GPU session or explicitly approve a bounded paid compute budget. The GitHub CPU checks cannot substitute for those resources. Do not bypass the blocker by claiming that the existing dry-run trained a model.
