# SOVEREIGN vs Sarvam Saaras v4 — outperformance plan

**As of:** 1 January 2027  
**Branch:** `sovereign-tinyasr-student-distill-2026-12-30`  
**Status:** Matched Saaras v4 evaluation completed on 1 January 2027 (workflow run [#53138254700, attempt 2](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53138254700)). The workflow verified secret presence without displaying or reading the key value, then sent the selected public FLEURS validation audio to Saaras. No model is promoted by this document.

## Executive decision

SOVEREIGN is **not currently demonstrated to outperform Sarvam Saaras v4**. The first matched run is now complete: on the same 90 FLEURS validation clips, Saaras v4 scored 15.223% macro WER / 3.492% macro CER versus SOVEREIGN upstream INT4 at 18.826% / 4.640%. The paired utterance-bootstrap intervals for Saaras-minus-SOVEREIGN WER and CER both exclude zero on this slice. SOVEREIGN was about 4.15× faster per clip in the same hosted CPU run. This is a narrow read-speech diagnostic, not a speaker-disjoint natural-speech qualification or a general product ranking.

The credible strategy is not to promise a universal victory over Saaras. It is to earn one or more clearly scoped wins:

1. **Offline and privacy-first deployment:** local inference with no per-minute API call or network dependency.
2. **Small-model efficiency:** meet a genuinely small package/RAM target while retaining accuracy on target devices.
3. **Language-specific quality:** improve the measured Odia weakness without losing SOVEREIGN's Assamese/Bengali performance.
4. **A chosen vertical:** finance/customer support, civic services, education, or another domain where a domain-specific speech model and vocabulary can beat a general API on task success, entity accuracy, latency, and cost.

The product claim should be “best measured offline Indic ASR for a defined device, language and domain” before it becomes “better than Saaras overall.”

## 1. What is actually measured today

### Current SOVEREIGN baseline

- Runtime: upstream TinyASR INT4, native CPU C API, two CPU threads.
- Evaluation: 90 FLEURS validation clips, 30 each Assamese, Bengali and Odia.
- Macro WER/CER: **18.826% / 4.640%**.
- Mean latency in the latest pinned error-profile run: **0.2366 seconds per clip**, RTF **0.01945** (about 51× real time on that particular GitHub runner).
- Publisher TEST was not accessed in this run. The exact evaluation manifest SHA-256 is `f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d`.
- The three-language INT4 package is approximately 42.8 MB in the previously measured Linux build. The **20 MiB Micro-v0 size is a design target, not an achieved measurement**.

### Pinned Hima-ASR comparison

The same 90-clip manifest was evaluated with the pinned Hima-ASR q4 ONNX CPU model:

| System | Macro WER | Macro CER | Mean latency / clip | RTF |
|---|---:|---:|---:|---:|
| SOVEREIGN upstream INT4 | 18.83% | 4.64% | 0.237 s | 0.0195 |
| Hima-ASR q4 ONNX | 18.05% | 4.51% | 0.847 s | 0.0697 |
| Hima minus SOVEREIGN | -0.80 pp | -0.13 pp | +0.611 s | +0.0502 |

The 2,000-replicate paired, language-stratified utterance bootstrap interval for Hima-minus-SOVEREIGN macro WER is **[-2.548, +0.958] percentage points**; for CER it is **[-0.958, +0.658] pp**. Both include zero. These results do not establish a statistically reliable accuracy winner.

Per-language WER:

| Language | SOVEREIGN | Hima | Hima minus SOVEREIGN |
|---|---:|---:|---:|
| Assamese | 18.75% | 19.93% | +1.18 pp |
| Bengali | 15.66% | 15.47% | -0.19 pp |
| Odia | 22.07% | 18.74% | -3.33 pp |

This suggests a possible Assamese strength, a Bengali near-tie, and an Odia gap. The sample is small, read-speech only and not a speaker-disjoint natural-speech qualification. The Hima comparison is a local comparator, **not a Sarvam comparison**.

The per-language beam sweep also failed to improve the fixed beam-4 baseline on its held-out slice: selected beams (Assamese 6, Bengali 6, Odia 2) yielded 19.010% WER / 4.929% CER against 18.826% / 4.640% for fixed beam 4. Keep beam 4; further beam-only experimentation is low priority.

### What has not been proven

- The first same-audio Saaras v4 result exists, but only for 90 read-speech FLEURS validation clips with explicit language hints. Automatic language detection, noisy speech, spontaneous conversation, code-switching and telephony have not been evaluated in this matched run.
- No current SOVEREIGN compact student has qualified as an improvement over the upstream INT4 runtime.
- No genuine GPU-scale Zapformer/TDT student training run has completed and passed native quality evaluation.
- No model has been shown to run at the 20 MiB target.
- No smartphone, ARM, low-RAM edge device or 8 kHz telephony deployment benchmark has been completed.
- Automatic language identification, streaming partials, diarization, word timestamps and keyterm biasing have not been qualified as end-to-end SOVEREIGN features.

## 2. What Saaras v4 means as a competitor

Sarvam's current official documentation describes `saaras:v4` as its latest/default STT model. It supports 23 languages (22 Indian languages plus English), automatic language detection, five output modes (transcribe, translate, verbatim, transliterate and code-mixed), REST for clips up to 30 seconds, Batch for longer files up to two hours, and real-time WebSocket streaming. Saaras v4 also supports keyterm prompting with up to 50 distinct terms. Sarvam positions it for voice agents, 8 kHz telephony, call analytics and code-mixed speech.

Sarvam's 25 September 2026 release announcement describes an audio encoder plus a 3B hybrid state-space LLM decoder and makes broad quality claims across Indian languages, noisy audio and English benchmarks. Those are publisher claims; they are not independent measurements on our SOVEREIGN manifest.

Official references:
- Saaras model overview: https://docs.sarvam.ai/api/api-guides-tutorials/models/saaras
- Speech-to-text overview and API choices: https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/overview
- REST API and request contract: https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/rest-api
- Keyterm prompting: https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/how-to/keyterms
- Pricing and billing: https://docs.sarvam.ai/api/getting-started/pricing
- Saaras v4 announcement (25 September 2026): https://www.sarvam.ai/blogs/introducing-saaras-v4

At pay-as-you-go prices currently published by Sarvam, speech-to-text is ₹0.49/minute, billed per second, excluding GST; the published pricing page also says new verified users receive ₹100 in credits. This is inexpensive enough that a small matched evaluation should be done before optimizing an API-cost argument. For the existing 90-clip FLEURS slice (about 18.24 minutes of audio), the nominal STT rate implies roughly ₹8.94 before GST, subject to account credits, billing rules and actual charged duration. A real run still requires an account/API key and explicit authorization to send the selected audio.

## 3. Completed experiment: first matched Saaras v4 run

The live comparison was executed by `experiments/benchmark_indic_competitors.py` through workflow [#53138254700, attempt 2](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53138254700). The full aggregate report and artifact are recorded in [SOVEREIGN vs Saaras v4 — matched benchmark results](SOVEREIGN_SAARAS_V4_MATCHED_BENCHMARK_2027-01-01.md).

| System | Macro WER | Macro CER | Mean latency / clip | RTF |
|---|---:|---:|---:|---:|
| SOVEREIGN upstream INT4 | 18.826% | 4.640% | 0.492 s | 0.04043 |
| Saaras v4 | **15.223%** | **3.492%** | 2.042 s | 0.16790 |

Saaras had lower WER and CER in Assamese, Bengali and Odia individually. The paired, language-stratified 2,000-replicate utterance bootstrap (seed 20261231; paired by audio SHA-256) reports Saaras-minus-SOVEREIGN macro WER delta **-3.573 pp**, 95% CI **[-5.116, -1.889] pp**, and macro CER delta **-1.139 pp**, 95% CI **[-1.868, -0.470] pp**. SOVEREIGN's mean latency was approximately 4.15× lower.

Important protocol detail: this first live run used explicit BCP-47 language hints (`as-IN`, `bn-IN`, `od-IN`), REST `transcribe` mode and no keyterms. It did **not** test Saaras automatic language detection. A no-hint run must be a separately labelled ablation, not silently mixed with these results.

The run used the pinned 90-clip FLEURS validation manifest (18.243 minutes, CC-BY-4.0); publisher TEST data was not accessed. The artifact stores aggregate metrics and audio hashes, not raw audio, reference text or per-utterance hypotheses. The recorded API estimate is approximately ₹8.94 before GST; the artifact does not establish the final amount billed or any credits applied.

The artifact sets `promotion_eligible=false`. Keep upstream INT4 as the only validated SOVEREIGN release baseline. Do not claim SOVEREIGN outperforms Saaras on this slice, and do not use these 90 clips for repeated tuning while continuing to call them held out.

## 4. Research priorities that can create a genuine win

### Priority A — fix the measured Odia gap

The pinned error profile shows Odia is the clearest near-term weakness: Hima had fewer word-error clips on 13, SOVEREIGN on 2, and 15 tied. SOVEREIGN's Odia word substitutions total 91 (51 with a character edit distance of at least 3), versus Hima's 77 (36 distant); both models show the same six occurrences of `ORIYA LETTER VA` → `ORIYA LETTER WA`. That shared confusion is unlikely to be solved by a SOVEREIGN-only spelling patch. The larger difference is SOVEREIGN's additional distant word substitutions, so first investigate acoustic coverage, lexical coverage and human adjudication on the exact Odia errors. In Assamese, SOVEREIGN has the better WER point estimate (18.75% vs 19.93%); Bengali is effectively tied (15.66% vs 15.47%). These are diagnostic counts from 30 clips per language, not stable population estimates.

Actions:
- Expand Odia natural-speech gold data with speaker diversity, accents, age and regional coverage, and varied recording conditions.
- Separate orthographic normalization from acoustic model errors. Keep a raw faithful transcription target; score normalization variants as separate, pre-registered tracks.
- Audit vowel diacritics, conjunct/letter confusions, digits, named entities and word segmentation with human adjudication.
- Keep training and evaluation speakers disjoint; build a large hidden DEV/TEST partition that is never used for pseudo-label selection or tuning.
- Tune Odia independently first, then validate that shared encoder changes do not regress Assamese/Bengali.

### Priority B — use stronger, independent teachers; do not train on agreement alone

The SraVaani teacher track is prepared but gated: no SraVaani checkpoint has been downloaded or fine-tuned. Its model access and training checkpoint still require lawful account access. A compact student should not learn from a single teacher alone.

Use:
- human-gold transcripts as the authority and a gold-only student control;
- at least two genuinely independent teacher families when licence/access allow;
- teacher-specific calibration on a separate gold speaker-disjoint calibration slice;
- per-language and per-domain confidence thresholds, not one universal agreement threshold;
- sequence-level targets first; do not apply token-logit KL across incompatible tokenizers without a valid alignment method.

The new multi-teacher pseudo-label builder now rejects duplicate votes from the same teacher across files, prevents one teacher name from mixing model revisions/licenses, requires speaker-HMAC protection, and has a passing synthetic CI run. This is data-pipeline hardening only; no real pseudo-label corpus has yet been created.

### Priority C — do actual TDT training, not another tiny update-count experiment

The 64-update warm-start experiments are diagnostics, not a realistic adaptation budget. Icefall's `model_avg` is a cumulative average from the original absolute training step, not a fine-tune-only EMA; the prior step-1000 to step-1064 run was therefore about 94% anchored to the initial checkpoint. A separate cooldown-tail checkpoint-soup workflow has been prepared, but has not run.

For the next GPU training cycle:
- complete the real speaker-audited IndicVoices gold TRAIN/DEV bundle;
- train a stable gold-only control first;
- compare gold + 10%, 30% and 50% accepted pseudo-label data with fixed optimizer, sampler, seed and training budget;
- save periodic checkpoints through the learning-rate cooldown and uniformly average the final 3–5 live checkpoints per TinyASR's pinned recipe;
- export float, INT8 and INT4; evaluate only through the native runtime;
- use a bounded 100-step T4 smoke only to validate the environment, then schedule a meaningful 5k–20k-step run only after data quality, loss stability and per-language DEV checks pass.

A successful notebook launch, decreasing loss or saved checkpoint is not evidence of ASR quality. The native held-out WER/CER gate is mandatory.

### Priority D — win on a defined product vertical

A general benchmark is not the only useful market. Select one deployment wedge and build its own gold DEV set:
- finance: account names, amounts, dates, UPI references, IFSC/bank terms, company/stock names and numbers;
- customer support: product names, regional pronunciations, complaint categories, addresses and call-centre telephony;
- public services: names, locations, form vocabulary, low-literacy speech and background noise;
- education: classroom audio, code-switching, child/teacher turns and subject vocabulary.

Measure entity accuracy and task completion in addition to WER. For example, a finance model that transcribes the sentence fluently but changes a ₹ amount or account identifier has failed the task even when sentence WER looks acceptable.

### Priority E — add the capabilities users actually compare

Saaras already offers five output modes, automatic language detection, streaming, diarization and keyterm prompting. SOVEREIGN must either implement and independently qualify equivalents or deliberately target a narrower offline use case. The near-term feature backlog is:

1. language identification and safe route selection across supported model families;
2. chunked/streaming inference with partial transcript stability and measured time-to-first-token;
3. word/segment timestamps;
4. vocabulary/keyterm biasing with false-insertion safeguards;
5. optional speaker diarization on a separate model path;
6. faithful, transliteration and code-mixed outputs as separately scored modes.

Do not sacrifice baseline transcription quality just to tick feature boxes.

## 5. Promotion criteria — what “outperform” must mean

No candidate is promoted on a point estimate from 90 read-speech clips.

A claim that SOVEREIGN beats Saaras v4 on a defined target must satisfy all of these:

- **Paired accuracy:** same audio hashes, segmentation, normalization and evaluation references. Report macro and micro WER/CER with paired speaker-cluster 95% confidence intervals overall and per language. The overall WER improvement interval must exclude zero; no target language may have an unexplained material regression.
- **Robustness:** a hidden speaker-disjoint natural-speech set with clean, noisy, 8 kHz telephony and code-switched subsets. Keep the held-out test inaccessible to training, teacher threshold tuning, keyterm selection and decoder selection.
- **Task quality:** human-reviewed entity accuracy for numbers, names, dates, amounts, addresses and domain-specific terms.
- **Deployment:** measured package size, peak resident memory, p50/p95 latency, RTF and energy on named low-cost CPU/ARM/mobile targets. The 20 MiB target remains unproven.
- **Privacy/offline:** demonstrable offline operation with no audio leaving the device, with logs and caches audited.
- **Reproducibility:** immutable model, code, tokenizer, dataset and manifest revisions; checkpoint hashes; exact quantization/export recipe; native-runtime evaluation.

The first legitimate win can be narrower: for example, SOVEREIGN may eventually be the preferred offline Assamese/financial-support model on a named CPU target even if Saaras remains better for broad multilingual streaming and diarization. State that precisely rather than claiming all-round superiority.

## 6. Current next-action order

1. Run a separately labelled Saaras v4 no-language-hint ablation to evaluate automatic language detection; keep it distinct from the completed language-hinted result. Then prioritize a larger hidden speaker-disjoint natural-speech evaluation rather than tuning on the 90-clip validation slice.
2. Build a larger speaker-disjoint IndicVoices DEV gold set and inspect the Odia error profile with human adjudication.
3. Secure lawful SraVaani access or a second independent licensed teacher; produce audited TRAIN-only hypotheses.
4. Run a gold-only TDT control and calibrated pseudo-label ratios on actual GPU training.
5. Compare cooldown-tail soup, INT8 and INT4 through native runtime.
6. Repeat the evaluation on an actual target edge device, then qualify LID, streaming and keyterms.

**Release decision:** keep the upstream TinyASR INT4 runtime as the only validated SOVEREIGN release baseline. The current adapted candidates remain research-only. No Sarvam superiority claim, merge or production promotion is authorized by this plan.
