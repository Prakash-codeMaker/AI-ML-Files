# SOVEREIGN Indian ASR frontier: measured evidence and model-v2 plan

**Research date:** 2 January 2027  
**Status:** Research only. No production route or protected checkpoint is changed.  
**Purpose:** Establish the actual competitive position, separate comparable results from publisher claims, and define the shortest evidence-led path to a genuinely leading Indian-language speech model.

## Executive decision

SOVEREIGN is currently a fast local CPU speech runtime built around upstream TinyASR INT4 packs. The measured advantage is local inference speed and offline deployment. It is **not yet an accuracy leader**, and it is not yet an independently trained SOVEREIGN foundation model.

The most important matched result is now the 900-clip Vistaar/Kathbath comparison: SOVEREIGN is 3.72 absolute macro-WER points behind Saaras V4, and Saaras is better on all six tested languages. SOVEREIGN remains about 2.35x faster in that particular CPU-runtime versus hosted-service comparison. This is a useful edge-runtime trade-off, not a model-quality win.

**Recommended strategy:** preserve SOVEREIGN Edge as the small offline baseline; develop a separate SOVEREIGN Quality model using a strong lawful Indian-speech teacher, speaker-safe natural-speech data, and a hybrid TDT/RNNT + auxiliary CTC training recipe. Do not force the 20 MiB target or replace the working runtime until a candidate passes accuracy and deployment gates.

## 1. Audited SOVEREIGN results

Lower WER/CER is better. Results from different datasets or splits must not be combined into one leaderboard.

### 1.1 Vistaar/Kathbath: 900 matched clips, six languages

Completed GitHub Actions run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53315827299

- Dataset subset: 150 clips each in Bengali, Gujarati, Hindi, Marathi, Odia and Punjabi.
- Both systems received the same mono 16 kHz waveforms.
- Scoring used the official Vistaar language normalizers.
- The inspected manifests contain no speaker IDs; the confidence interval is utterance-level, not speaker-clustered.

| Metric | SOVEREIGN upstream TinyASR INT4 | Saaras V4 |
|---|---:|---:|
| Macro WER | 16.959% | **13.237%** |
| Macro CER | 5.290% | **3.398%** |
| Micro WER | 16.917% | **13.158%** |
| Mean latency per clip | **0.170 s** | 0.399 s |

Paired utterance-bootstrap results (2,000 replicates, stratified by language):
- Saaras minus SOVEREIGN macro-WER delta: -3.720 percentage points; 95% CI [-4.412, -3.050].
- Saaras minus SOVEREIGN macro-CER delta: -1.892 points; 95% CI [-2.288, -1.542].
- Saaras has lower WER in all six languages.

Estimated Saaras usage was ₹44.54 excluding GST for 90.894 audio minutes; this is an estimate, not an invoice. The workflow's cost cap was ₹500 excluding GST. No training or production routing changed.

Limitations: public subset, 150 clips per language, no speaker IDs, and no private conversational blind test. The result does not represent the full Vistaar suite.

### 1.2 FLEURS DEV: 120 matched clips, four languages

Completed run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53307600790

| Metric | SOVEREIGN | Saaras V4 |
|---|---:|---:|
| Macro WER | 16.080% | **12.954%** |
| Macro CER | 4.391% | **3.032%** |
| Mean latency per clip | **0.550 s** | 2.071 s |

Saaras's paired macro-WER advantage was 3.131 points (95% CI [-4.340, -1.869]). It was better on all four tested languages. This corroborates the Vistaar result on a separate read-speech sample. FLEURS has no speaker IDs in the pinned revision used here; this is an utterance-level DEV comparison, not speaker-independent evidence.

### 1.3 FLEURS TEST: 160 clips vs IndicConformer-600M

Completed run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53305146744

| Metric | SOVEREIGN | IndicConformer-600M |
|---|---:|---:|
| Macro WER | 16.890% | **16.676%** |
| Macro CER | 5.900% | **5.135%** |
| Mean latency per clip | **0.578 s** | 1.524 s |

The paired utterance-level WER interval includes zero (-1.075 to +1.605 points). This run does not establish an accuracy winner or equivalence. SOVEREIGN ran about 2.64x faster on this CPU runner. Public TEST exposure and lack of speaker IDs limit generalisation claims.

### 1.4 Natural speech warning

An earlier exploratory Bengali/Odia natural-speech pilot recorded approximately 45.5% macro WER. It is a small, separate pilot and cannot be compared numerically with FLEURS or Kathbath. It does show that clean read-speech performance is not sufficient evidence for real conversations, dialect variation, noisy recordings or telephony.

### 1.5 Local challengers

A separate 120-clip FLEURS DEV run using the same manifest measured Hima-ASR Q4 at 15.529% WER versus SOVEREIGN at 16.080%; the paired interval crossed zero. Hima was roughly 3.6x slower in that run. Earlier 120-clip results also put TinyASR ahead numerically of IndicConformer-600M and Pravega, but the aggregate interval versus IndicConformer included zero and Hindi was a material weakness. These small read-speech samples do not override the larger Saaras comparisons.

## 2. Current frontier: what the public evidence says

### 2.1 SraVaani 1.5 — first open teacher to qualify

Project Vaani describes SraVaani 1.5 as covering all 22 scheduled Indian languages plus other regional languages and dialects, trained using about 39,000 hours of transcribed speech. It supports automatic language identification and code-switching, and uses a FastConformer encoder with a hybrid CTC/TDT decoder. The project reports a 20.1% average WER across 18 languages and nine test sets, versus 20.9% for Saaras V4 and 35.7% for Gemini 3.5 Transcribe; the publisher says differences under one point are within noise. These are the publisher's aggregate results, not an independent SOVEREIGN head-to-head. Source: https://vaani.iisc.ac.in/models/sravaani-1.5

The repository's current Q8_0 comparison uses an **unofficial third-party GGUF conversion**, not the official SraVaani FP16/NeMo/ONNX export. The conversion metadata states that the auxiliary CTC head and language-restriction mechanism are absent. Any result from this track must be labelled as the specific Q8_0 conversion/runtime combination. It must not be presented as the official SraVaani result.

Current same-audio run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53318310937  
At the last inspection, setup, CPU runtime build, model checksum and contract tests had passed; the job was still retrieving the frozen Bhojpuri evaluation WAVs. An earlier attempt failed on Hugging Face Dataset Viewer HTTP 429 while paging the dataset, before inference. No new SraVaani WER/CER result is available in this record.

Next: preserve the completed Q8_0 run; separately qualify the official export or a documented official CPU/ONNX route before making claims about SraVaani 1.5 itself.

### 2.2 Gemini Transcribe 1 — correct current Google target

The current Google products are **Gemini Transcribe 1** for batch audio and **Gemini Transcribe Live 1** for streaming, announced 10 December 2026. Google reports 2.2% non-streaming WER for Transcribe 1 and 2.6% streaming WER for Live 1 on Artificial Analysis. Those are global benchmark figures, not scores on SOVEREIGN's Indian-language manifests, and must not be compared directly with the 13–17% FLEURS/Vistaar scores above. Source: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-transcribe-1/

Google's current readiness table lists Hindi and Indian English as Supported. Assamese, Bengali (India), Gujarati, Kannada, Malayalam, Marathi, Oriya and Punjabi are Experimental; Telugu is also Experimental. Google lists the model's Cloud multi-regions as US and EU, with no global endpoint. Source: https://docs.cloud.google.com/gemini/platform/models/gemini/transcribe-1/

Required comparison:
- Run batch Transcribe 1 and Live 1 as separate tracks; do not conflate them.
- Use the exact same FLEURS manifest, same normalisation/scorer, language hint and transcript policy for batch comparisons.
- Evaluate streaming on a separate streaming protocol with first-token/final latency, chunk stability and interruption metrics.
- Use only public benchmark audio on a Free-tier route. The repository's runbook notes that Free-tier content may be used to improve Google's products. Do not send private or customer audio on that route.
- Paid API or Cloud runs must be explicit, budget-capped and separately recorded. Never silently fall back from a free route to paid inference.

No matched SOVEREIGN-versus-Gemini Transcribe 1 result is established in this report.

### 2.3 Indic-Transcribe Core — evaluate, but don't rank from its card

The Hugging Face card describes a 1.2B Canary/FastConformer-Transformer model for 25 languages, with automatic language identification and code-mixing. It reports an 8.53% average OIWER over 283,668 clips across 14 languages. OIWER is an orthographically informed, multi-reference metric and is not ordinary WER; it is not directly comparable with the SOVEREIGN results above. The card lists a 4.6 GB checkpoint, no streaming feature and a non-standard "other" license field. Treat it as an evaluation candidate, not a teacher or redistributable dependency, until exact license and derivative rights are reviewed. Source: https://huggingface.co/spark-ux/indic-transcribe-core

### 2.4 Saaras V4 and IndicConformer

Saaras V4 is currently the strongest directly measured commercial comparator in our matched data. The 900-clip Kathbath result is more persuasive than the earlier 120-clip comparison, although still not speaker-independent.

IndicConformer-600M remains an important open reference. The recent speaker-disjoint IndicVoices study identifies it as a strong in-domain reference but does not rank it in the main cross-model leaderboard because training-data overlap with test data could not be ruled out. It should stay in the comparison matrix, with its data-overlap caveat visible.

## 3. What SOVEREIGN should build next

### Track A — SOVEREIGN Edge (preserve)

Keep the upstream TinyASR INT4 packs and the native CPU runtime as a clearly labelled edge baseline. Continue validating:
- Windows and Linux install reliability.
- Cold start, model load, p50/p95 latency, real-time factor and peak RSS on real low-cost CPUs.
- Per-language routing and explicit unsupported-language behaviour.
- Quantised package checksums and model provenance.

Do not promote an accuracy change just because it is faster or smaller.

### Track B — SOVEREIGN Quality (new model)

Use a high-quality, legally cleared Indian-speech teacher and a substantial, speaker-diverse training corpus. First qualification order:

1. Official SraVaani 1.5 export: first open teacher candidate because it is India-first, supports code-switching and has public model weights and a documented training/evaluation story.
2. IndicConformer-600M: independent open reference and a second teacher candidate, after confirming its exact train/dev/test provenance.
3. Other open candidates only after reproducible inference, language coverage and licensing checks.
4. Saaras V4 and Gemini can be evaluation-only commercial references. Do not turn their outputs into training labels unless their terms explicitly permit that use.

Recommended architecture hypothesis:
- Shared multilingual FastConformer/Zipformer-style encoder.
- Streaming TDT/RNNT primary decoder with an auxiliary CTC objective; do not replace the transducer stack with a generic CTC model.
- Script-aware multilingual tokenizer and language/domain adapters only where ablations show a gain.
- Sequence-level teacher distillation first. Keep teacher disagreement and confidence as metadata; teacher agreement is not ground truth.
- Gold-only control and separate experiments for gold/pseudo sampling ratios.
- Quantisation after a float checkpoint clears per-language quality gates; Edge and Quality are separate deliverables.

This is a design hypothesis to test, not a claim that the student already exists or has passed.

### Data plan

Prioritise:
- IndicVoices training data after accepting the dataset terms and completing a private, speaker-HMAC split audit.
- Project Vaani training data and approved licensed public speech corpora, subject to source-level license and consent review.
- Human-verified natural speech for dialects, code-switching, names, numbers, noisy field audio and 8 kHz telephone audio.
- Global speaker disjointness across TRAIN/DEV/TEST. Keep every publisher TEST split locked; no test pseudo-labeling.
- A private, human-verified blind test set kept outside GitHub artifacts and all provider APIs.

The repository's earlier IndicVoices plan records millions of TRAIN rows across Assamese, Bengali, Hindi and Odia, but these are row counts—not verified hours—and gated data was not downloaded in that work. Do not report those counts as hours or as an acquired corpus.

## 4. Promotion gates

A checkpoint becomes a SOVEREIGN candidate only after all gates pass:

1. At least 1.0 absolute WER-point improvement in macro WER on fresh speaker-disjoint natural-speech DEV data.
2. Paired speaker-cluster 95% confidence interval excludes zero in favour of the candidate.
3. No evaluated language regresses by more than 1.0 WER point or 0.5 CER point.
4. Results are separately published for read speech, spontaneous conversation, code-switching, noise and telephony.
5. The exact exported native-runtime package reproduces the score.
6. Model size, peak memory, p50/p95 latency and real-time factor are measured on physical low-cost devices.
7. Dataset, checkpoint, tokenizer, derivative and deployment licenses are cleared.
8. A final private blind evaluation is run after all tuning is frozen.

These are project acceptance gates, not external industry standards. A claim such as "best Indian ASR" additionally requires broad coverage across all 22 scheduled languages and independent reproduction on a locked, representative benchmark.

## 5. Honest public positioning

### What can be said today

"SOVEREIGN is building local-first speech infrastructure for Indian languages. Its current TinyASR-based Edge runtime is fast and offline-capable on CPU. Matched public benchmarks show a speed/accuracy trade-off against leading systems; we are developing a higher-accuracy multilingual model and publishing the limitations as well as the wins."

### What must not be said yet

- "We beat Gemini" or "we are close to Gemini" — no matched Gemini Transcribe 1 run exists.
- "Best speech model in India" — Saaras has beaten current SOVEREIGN on the 900-clip Vistaar and 120-clip FLEURS samples.
- "SOVEREIGN model trained from scratch" — the shipping quality baseline is upstream TinyASR; the proposed Micro/TDT student has not passed its promotion gate.
- "Speaker-independent Vistaar result" — the inspected manifests do not provide speaker IDs.

### Evidence card for every public release

Publish model provenance and license, exact model quantisation, dataset/revision and split, language coverage, per-language WER/CER, macro/micro scores, sample sizes, confidence intervals, CPU/GPU hardware, latency/RTF, peak memory, streaming metrics where relevant, and limitations. Keep publisher claims visibly separate from SOVEREIGN's independently reproduced results.

## 6. Immediate execution order

1. Finish the currently running SraVaani 1.5 Q8_0 same-audio evaluation. If the HF Dataset Viewer rate limit repeats, replace the 33,616-row page scan with a bounded, reproducible source-file or filtered-row retrieval path; do not weaken the exact-audio/speaker checks.
2. Qualify the official SraVaani 1.5 export separately from the unofficial GGUF conversion.
3. Run the existing Gemini Transcribe 1 Free-tier workflow only when the key's no-billing Free-tier status is verified; otherwise leave it disabled. Keep Saaras disabled in that run.
4. Add the matched six-language Vistaar/Kathbath subset to the comparison ledger and extend it only when the source provides defensible coverage.
5. Unlock and audit IndicVoices TRAIN/DEV through the account owner's dataset acceptance and private token configuration; never put credentials in chat or commits.
6. Train a gold-only TDT/RNNT student baseline, then compare multi-teacher distillation and sampling ratios.
7. Quantise and run the complete promotion gates on physical CPUs before changing defaults.

## 7. Release and safety invariants

- No main-branch merge or production route/checkpoint promotion is implied by this research document.
- No paid provider call is triggered by this plan.
- Free-tier Gemini receives public benchmark audio only and must be explicitly confirmed as a no-billing project.
- No private recordings, transcripts, speaker identifiers, API keys or raw per-clip hypotheses belong in public CI artifacts.
- Commercial API outputs are not training labels unless the provider's terms explicitly permit model training and derivative use.
