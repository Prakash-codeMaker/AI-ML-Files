# SOVEREIGN — first-principles research audit and competitive model strategy

**Research date:** 2 January 2027  
**Repository:** Prakash-codeMaker/AI-ML-Files  
**Research branch:** sovereign-tinyasr-student-distill-2026-12-30  
**Status:** Decision memo. This is an evidence audit and execution plan, not a claim that a new SOVEREIGN checkpoint has won.

## Executive decision

SOVEREIGN has become a working local-first ASR runtime and research programme. It has not yet become a newly trained speech model that leads the Indian-language frontier.

The deployable preview currently wraps pinned upstream TinyASR INT4 packs; it is not yet a newly trained SOVEREIGN checkpoint. Seven language routes (Assamese, Bengali, Gujarati, Hindi, Marathi, Odia and Punjabi) pass runtime smoke checks on Linux x86_64 and Windows x64. Project-specific matched quality evidence now covers all seven routes through public FLEURS (Assamese, Bengali, Hindi, Odia) and a six-language Vistaar Kathbath subset (Bengali, Gujarati, Hindi, Marathi, Odia, Punjabi). This broadens coverage evidence, but it is still limited public-sample evaluation rather than speaker-disjoint, spontaneous or field-speech proof.

The central finding from the research history is that the project has learned a lot about the problem, but the student-model experiments have not yet earned promotion:

- The baseline is fast on local CPU and competitive on some clean read-speech samples.
- Saaras v4 beat the baseline on all three languages in the completed matched 90-clip FLEURS validation comparison. A later 120-clip four-language FLEURS DEV run measured SOVEREIGN at 16.080% macro WER versus Saaras v4 at 12.954%; Saaras' paired advantage was 3.131 pp (95% CI [−4.340, −1.869]), while SOVEREIGN was about 3.77× faster in that specific local-versus-hosted run. This is a small public read-speech DEV result, not a natural-speech ranking.
- The completed 900-clip Vistaar Kathbath matched comparison across Bengali, Gujarati, Hindi, Marathi, Odia and Punjabi measured SOVEREIGN at 16.959% macro WER / 5.290% macro CER versus Saaras V4 at 13.237% / 3.398%. Saaras' paired advantage was 3.720 pp macro WER (95% utterance-bootstrap CI [−4.412, −3.050]) and 1.892 pp macro CER (95% CI [−2.288, −1.542]); Saaras had lower WER in all six languages. SOVEREIGN averaged 0.170 s/clip vs 0.399 s for Saaras (about 2.35× faster in this runner). Estimated Saaras usage was ₹44.54 ex GST, below the ₹500 cap; invoice-level billing was unavailable. This is a 150-clips/language public Kathbath subset, not speaker-disjoint conversational evidence.
- The completed 160-clip public FLEURS TEST comparison against IndicConformer-600M found a near tie: SOVEREIGN 16.890% macro WER / 5.900% macro CER versus IndicConformer-600M CTC 16.676% / 5.135%. The paired macro-WER delta was +0.220 pp (95% utterance-bootstrap CI [−1.075, +1.605]), so no accuracy winner is established. On the same CI runner, SOVEREIGN averaged 0.381 s/clip and IndicConformer 1.412 s/clip (about 3.7× faster for SOVEREIGN). This is read speech only, has no speaker-disjoint guarantee and is not a generalization claim.
- Hima-ASR Q4 and IndicConformer-120M are close on that read-speech slice; neither has a statistically decisive overall improvement, while SOVEREIGN was faster in that runner.
- SOVEREIGN's natural-speech pilot is much worse than its read-speech results. The 80-clip Bengali/Odia pilot reached 45.467% macro WER and 34.088% macro CER.
- Speaker-clustered contextual evaluation also showed TinyASR behind IndicConformer RNNT and Pravega on the evaluated Bengali/Hindi/Odia subset.
- The attempted small CTC student collapsed to blank outputs. TinyASR fine-tuning and replay variants have not shown a reproducible, across-language native-runtime improvement over the pretrained INT4 baseline.
- No same-audio SOVEREIGN-versus-Gemini Transcribe 1 or SOVEREIGN-versus-SraVaani 1.5 result exists. Project Vaani's December 2026 release reports SraVaani 1.5 as a 458M-parameter, 67-language/dialect open model with all 22 Scheduled Languages; its own nine-set evaluation reports 20.1% average WER across 18 languages versus Saaras V4 20.9% and Gemini 3.5 Transcribe 35.7%. Those are same-suite provider-reported results for a different test suite, not scores that can be mixed with SOVEREIGN's FLEURS DEV figures.
- No new SOVEREIGN-trained checkpoint is approved for distribution or production routing.

**Recommended strategy:** preserve TinyASR INT4 as the fast offline baseline; run a rigorous teacher bake-off with SraVaani 1.5, IndicConformer-600M and (after license review) Indic-Transcribe Core; build a natural-speech training corpus with verified speaker separation; then distil the strongest lawful teacher system into a compact, streaming-capable multilingual student. Do not select the student architecture or claim an accuracy win before the teacher and data evidence exists.

---

## 1. First principles: what does “best speech model” mean?

A speech recognizer is not good because it has the most parameters, the most languages listed on its card, or the lowest single WER on one clean dataset. It is good when it converts the intended speech into faithful text across the operating conditions that matter, at a cost and latency that users can accept.

The project should optimize a **measured Pareto frontier**, not one marketing metric.

| Dimension | What must be measured | Why it matters |
|---|---|---|
| Recognition quality | Native-script WER and CER, macro and micro, every language separately | A pooled score can hide catastrophic performance on a low-resource language. |
| Orthographic fairness | OIWER or documented multi-reference scoring alongside strict WER/CER | Spoken words can have accepted spelling variants; relaxed scoring must never replace strict scoring silently. |
| Error shape | Insertions, deletions, substitutions, hallucinated words, numbers, names and domain terms | Two models with similar WER can have very different consequences. |
| Domain robustness | Read, extempore, conversational, code-switched, noisy, reverberant and telephony audio | FLEURS alone does not predict call or field performance. |
| Speaker robustness | Speaker- and recording-disjoint intervals; accent/region slices where lawful | Utterance-level confidence intervals overstate certainty when speakers repeat. |
| Language behaviour | Known-language accuracy, language identification, mid-utterance switching and script choice | Multilingual claims must include language switching and mixed-script behaviour. |
| Streaming | First partial latency, stable partial latency, revision rate, chunk/look-ahead sensitivity | “Streaming” requires useful partial transcripts before the utterance ends. |
| Efficiency | Model bytes, cold-start, p50/p95 latency, RTF, peak RSS, CPU utilisation, energy | Edge claims must be measured on named physical devices. |
| Deployment | Offline operation, API surface, Windows/Linux/ARM support, reliability | A model that scores well but cannot run in the target environment may not solve the product problem. |
| Trust and openness | Dataset/model lineage, licenses, hashes, reproducibility, privacy and test-set integrity | A “sovereign” product needs defensible ownership and provenance, not only a name. |

### The right optimization objective

For each domain and language, keep a complete scorecard. A candidate only dominates another when it improves a predeclared objective without unacceptable quality, latency, memory, coverage or licensing regressions. Use WER/CER as primary recognition metrics, but keep task-specific metrics separate: diarization error rate for diarization, timestamp error for alignment, LID accuracy for language identification and streaming delay/revision metrics for live transcription.

The final release should publish a Pareto chart and per-language table rather than one “winner” number.

---

## 2. What exists today: product truth

### Runtime and packaging

The current SOVEREIGN preview has real engineering value:

- Seven explicit language codes are routed through two pinned upstream TinyASR INT4 model packs.
- Linux x86_64 and Windows x64 preview packages passed clean hosted-runner build, integrity, CLI and API smoke tests.
- The runtime exposes a CLI, an importable Python transcription function and an optional localhost FastAPI interface; a Docker path is also present.
- The local inference path does not need to send audio to a hosted transcription API.
- The SOVEREIGN wrapper has a scoped Apache-2.0 notice. That notice does not relicense every file in the mixed repository or override any upstream model, tokenizer, VAD or data terms.

Important boundaries:

- The current deployable model is upstream TinyASR INT4 integrated by SOVEREIGN. It is not a newly trained SOVEREIGN foundation model.
- Assamese, Bengali, Gujarati, Hindi, Marathi, Odia and Punjabi are runtime-enabled, but only Assamese, Bengali, Hindi and Odia have project-specific quality evidence.
- The physical Windows/Linux consumer-device checks are still outstanding. Hosted CI success does not prove performance on a user's laptop.
- The preview does not yet establish mobile/ARM64, macOS, browser/WASM, automatic language identification, diarization or a production-grade WebSocket streaming interface.
- A 20 MiB student model has been a target, not a measured model or a passed quality result.

### The model-family constraint

The TinyASR upstream family includes different model families and checkpoint formats. The Assamese/Bengali/Odia-side Zapformer and Hindi-side Zipformer weights are not interchangeable. The earlier research correctly preserved this boundary. Do not merge weights or token IDs across model families merely because their runtime interfaces look similar.

### What this means

The most honest product description today is:

> SOVEREIGN is an early local-first Indic speech-recognition toolkit with seven CPU runtime routes, reproducible packaging and a published evaluation programme. Its current engine uses upstream TinyASR INT4; a new SOVEREIGN-trained model is still under research.

That is a credible developer-preview story. It is not yet an accuracy-leadership story.

---

## 3. Evidence ledger: where we lead, tie, and trail

The experiments below use different datasets, splits and sample sizes. Do not merge their scores into a fake global leaderboard.

### 3.1 Controlled read speech: FLEURS, 90-clip matched validation sample

The 90-clip manifest contains 30 Assamese, 30 Bengali and 30 Odia utterances. Models were paired on the same audio hashes and scored with the same normalization.

| System | Macro WER | Macro CER | Mean latency per clip | What it establishes |
|---|---:|---:|---:|---|
| SOVEREIGN upstream TinyASR INT4 | 18.826% | 4.640% | 0.492 s in Saaras comparison; 0.476 s in later local CPU comparison | Fast local reference baseline. |
| Saaras v4 | 15.223% | 3.492% | 2.042 s | Better WER and CER in all three languages on this sample. |
| Hima-ASR Q4 ONNX | 18.154% in the later free CPU run | 4.638% | 1.687 s | Lower point WER; paired WER/CER intervals cross zero. |
| IndicConformer-120M CTC ONNX | 18.714% | 4.815% | 0.585 s | Close point estimate; no statistically decisive macro improvement. |

**Read-speech verdict:** we do not lead on accuracy against Saaras v4. Saaras improved macro WER by about 3.6 percentage points and macro CER by about 1.14 points; its paired intervals excluded zero on the selected sample. Hima's WER point estimate was about 0.68 points lower than ours, but the 95% paired interval crossed zero. IndicConformer-120M was nearly tied and also had confidence intervals crossing zero. SOVEREIGN was the fastest local model in the free CPU comparison.

The Saaras API timing includes a hosted service path and must not be described as a controlled CPU-to-CPU speed comparison. The local Hima/IndicConformer comparisons are more relevant for CPU efficiency, but remain specific to the GitHub runner and its dependency/model-load setup.

Sources: SOVEREIGN Saaras matched benchmark report; SOVEREIGN free CPU ASR benchmark report; artifact 18446861648.

### 3.2 Four-language FLEURS and other controlled read-speech results

Earlier pinned FLEURS validation work measured:

- On a 120-clip four-language sample, TinyASR INT4 recorded 17.53% macro WER / 5.98% macro CER. IndicConformer INT8 CTC recorded 19.91% / 6.93%, and Pravega beam 20.75% / 6.81%. The interval versus IndicConformer included zero.
- On a separate 90-clip Assamese/Bengali/Odia native-runtime sample, TinyASR recorded 18.83% macro WER / 4.64% macro CER.
- A Common Voice 19 speaker-clustered comparison reported TinyASR 4.41 WER points better than Pravega on 454 matched clips / 287 speakers (95% speaker-cluster interval 2.64 to 6.38 points). That particular publisher TEST sample has been consumed for that experiment and is permanently excluded from further tuning or checkpoint selection. It cannot be reused as fresh final proof.

These results suggest that TinyASR can be a strong small CPU read-speech baseline. They do not establish superiority on conversational speech, nor do they resolve conflicts between different datasets.

#### Completed public FLEURS TEST: SOVEREIGN vs IndicConformer-600M (160 clips)

GitHub Actions run [#53315827279](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53315827279) completed on 2 January 2027. Both systems processed the same 40 selected utterances per language (Assamese, Bengali, Hindi and Odia), with the publisher's known language label supplied to both. The pinned public FLEURS TEST revision was byte-pinned; speaker IDs were absent in the actual streamed schema.

| System | Macro WER | Macro CER | Micro WER | Mean inference latency/clip |
|---|---:|---:|---:|---:|
| SOVEREIGN upstream TinyASR INT4 | 16.890% | 5.900% | 16.623% | **0.381 s** |
| IndicConformer-600M NeMo CTC | **16.676%** | **5.135%** | **16.247%** | 1.412 s |

Paired utterance bootstrap, stratified by language and publisher gender label (2,000 replicates), gives a SOVEREIGN-minus-IndicConformer macro-WER delta of **+0.220 percentage points** with 95% interval **[−1.075, +1.605]**; the interval crosses zero. Macro-CER delta is +0.772 pp with 95% interval [−0.417, +2.157], also crossing zero. There is no statistically decisive accuracy winner on this sample. The point estimate slightly favours IndicConformer; SOVEREIGN is about **3.7× faster** in this same hosted CPU runner, not a controlled consumer-device benchmark.

Per-language WER: Assamese SOVEREIGN 20.290% vs IndicConformer 22.266% (SOVEREIGN lower); Bengali 16.141% vs 15.637%; Hindi 14.463% vs 12.777%; Odia 16.667% vs 16.026% (IndicConformer lower in the latter three).

**Interpretation limits:** this is public read speech, not spontaneous conversation; the pinned FLEURS revision exposes no stable speaker ID, so the uncertainty interval is utterance-level rather than speaker-clustered; the sample comes from a public TEST split, not a hidden/private gold set; both systems receive known language codes. It cannot establish natural-speech quality or “best in India” status. Aggregate report artifact was uploaded by the workflow; no hypotheses, references, IDs or audio were exported.

### 3.3 Public Vistaar Kathbath: six-language matched Saaras V4 comparison (900 clips)

GitHub Actions run [#53315827299](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53315827299) completed on 2 January 2027. The benchmark sampled 150 clips per overlapping SOVEREIGN language (Bengali, Gujarati, Hindi, Marathi, Odia and Punjabi), used the official AI4Bharat Vistaar normalizer/scorer logic, and sent identical resampled mono 16 kHz waveforms to SOVEREIGN and Saaras V4.

| System | Macro WER | Macro CER | Micro WER | Mean inference latency/clip |
|---|---:|---:|---:|---:|
| SOVEREIGN upstream TinyASR INT4 | 16.959% | 5.290% | 16.917% | **0.170 s** |
| Sarvam Saaras V4 | **13.237%** | **3.398%** | **13.158%** | 0.399 s |

Paired utterance bootstrap (2,000 replicates), stratified by language and paired by waveform SHA-256, defines delta as Saaras minus SOVEREIGN. Saaras' macro-WER advantage is **−3.720 pp** (95% interval **[−4.412, −3.050]**); its macro-CER advantage is **−1.892 pp** (95% interval **[−2.288, −1.542]**). Both intervals exclude zero. Saaras has lower WER in all six tested languages:

| Language | SOVEREIGN WER | Saaras V4 WER |
|---|---:|---:|
| Bengali | 12.168% | 11.550% |
| Gujarati | 18.847% | 14.566% |
| Hindi | 13.900% | 8.041% |
| Marathi | 19.652% | 14.919% |
| Odia | 21.791% | 18.785% |
| Punjabi | 15.398% | 11.563% |

SOVEREIGN averaged **0.170 s/clip** versus Saaras' **0.399 s/clip** (about **2.35× faster** in this particular CPU-versus-hosted benchmark path). This confirms a meaningful local-latency advantage, but it does not offset the statistically clear WER/CER gap on the sampled Kathbath audio. Estimated Saaras usage was **₹44.54 ex GST** under a **₹500** cap with 15% cost headroom; actual provider invoice data was unavailable.

**Interpretation limits:** the matched sample is only 150 clips per language, not the full Vistaar suite; the Kathbath manifests contain no speaker IDs, so the bootstrap is utterance-level and cannot establish speaker-disjoint generalisation; both systems receive the known language hint; audio was resampled to mono 16 kHz, so this is not an exact reproduction of every original Vistaar system's preprocessing. The archive contains 12 language manifests but current SOVEREIGN routes overlap only six of them. This is evaluation-only and does not authorize training from the source audio.

### 3.4 Natural conversational speech: the critical weakness

The 80-clip Bengali/Odia Indic DiarBench pilot used a published test split and 20 recording clusters per language:

| System | Macro WER | Macro CER | Mean latency per clip |
|---|---:|---:|---:|
| SOVEREIGN INT4 | 45.467% | 34.088% | 0.109 s |
| Hima-ASR Q4 ONNX | 41.107% | 25.440% | 0.534 s |

Hima's recording-cluster WER improvement was 4.292 points, but its 95% interval narrowly crossed zero. Its CER improvement was 8.595 points and the interval excluded zero. Hima was about 4.92 times slower in that pilot.

This does **not** qualify Hima for routing or prove population-level superiority; it is an exploratory single-release sample. It does establish a major warning: SOVEREIGN's clean read-speech scores cannot be marketed as conversational or call-centre readiness.

A separate 60-clip Humyn multi-speaker experiment contained only two source recordings per language for Assamese, Bengali and Hindi, with no Odia. IndicConformer RNNT had the best three-language macro WER point estimate (35.96%), while Pravega beam+LM was 37.34% and IndicConformer CTC 37.04%. The recording-cluster count was too small for a broad generalisation claim, and SOVEREIGN was not the matched baseline in that report. Treat it as contextual evidence, not a SOVEREIGN win/loss.

### 3.5 Speaker-disjoint contextual speech

On the 228-segment / 79-speaker IndicContextEval evaluation (Bengali, Hindi and Odia; Assamese absent), the reported macro native-script WER was:

| System | Macro WER |
|---|---:|
| IndicConformer RNNT | 17.06% |
| Pravega | 18.30% |
| TinyASR INT4 | 20.98% |

TinyASR was 2.68 points worse than Pravega; its speaker-clustered 95% interval for the difference was 0.98 to 4.62 points worse. This is a more important counter-signal than an isolated read-speech win because it uses speaker-grouped contextual recordings. It still does not represent every Indian-language domain.

### 3.6 Student-model experiments: what failed and what was learned

| Experiment | Observed result | Decision |
|---|---|---|
| Tiny BiGRU/CTC student | Blank-output collapse; 100% WER on the audited TRAIN/VALIDATION clips and 99.94% blank top-1 frames in the gold-only probe | Rejected. Do not revive this generic CTC recipe by simply adding more updates. |
| IndicConformer-600M partial CTC adaptation | FLEURS DEV macro WER moved 16.87% to 16.32%, but Assamese regressed and the adapter still required the 2.52 GB base checkpoint | Research signal only; not a compact standalone model and not promotion-eligible. |
| TinyASR corrected 64-update adaptation | Native beam-4 EMA INT4 scored 19.111% / 4.702% versus pretrained INT4 18.826% / 4.640% | Rejected for promotion; still worse on both aggregate metrics. |
| Replay-balanced TinyASR variants | Some beam-1 improvements and tiny beam-4 changes, but mixed language/CER behaviour and no statistically established all-language win | Research only; no promotion. |

The crucial lesson is that a successful training job, falling loss, positive small Python smoke, model export or clean CI test is not a speech-quality result. Use the official native decoder and the exact deployment export to evaluate every candidate. The current upstream INT4 package remains the only validated release baseline.

### 3.7 Direct comparison status

| Competitor | Same-audio SOVEREIGN result? | Current conclusion |
|---|---|---|
| Saaras v4 | Yes, 90-clip FLEURS validation, 120-clip four-language FLEURS DEV, and 900-clip six-language Vistaar Kathbath | Saaras has a statistically clear WER/CER advantage on the 120-clip FLEURS DEV and 900-clip Kathbath matched samples; SOVEREIGN is faster in local-vs-hosted CPU latency. |
| Hima-ASR Q4 | Yes, 90 FLEURS validation and exploratory 80-clip natural speech | Near-tie/uncertain aggregate WER on FLEURS; Hima CER better in natural pilot; no promotion. |
| IndicConformer-120M | Yes, 90 FLEURS validation | Near tie; no decisive quality gain. Provenance/license of this conversion remains unresolved. |
| IndicConformer-600M | Yes, 160 FLEURS TEST utterances across four languages | Near accuracy tie; paired macro-WER interval crosses zero. SOVEREIGN about 3.7× faster in the same CI CPU runner. |
| SraVaani 1.5 | No completed same-audio project comparison | Highest-priority open teacher candidate. Project Vaani reports 67 languages/dialects and all 22 Scheduled Languages; its own nine-set average WER is 20.1% across 18 languages. |
| Indic-Transcribe Core/Flex | No completed same-audio project comparison | Strong publisher-reported candidate; license and deployment conditions require review. |
| Gemini Transcribe 1 | No same-audio project comparison | No accuracy claim. Paid Developer API route is implemented but blocked until the repository GEMINI_API_KEY secret is added. |
| Pravega | Several matched DEV/context comparisons; new FLEURS TEST run is not yet complete | Retain as a reproducible CPU and decoding baseline. |

### Current FLEURS TEST run

GitHub Actions run [#53315827279](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53315827279) completed the matched four-language SOVEREIGN vs IndicConformer-600M FLEURS TEST comparison. Its aggregate-only report was retrieved and inspected; the 16.890% vs 16.676% macro-WER point estimates and paired interval are listed in §3.2 above. This does not make the public TEST sample speaker-disjoint or promotion-eligible.

---

## 4. The current frontier: who we must beat

The landscape is not limited to TinyASR, Pravega and the two local ONNX challengers.

### Tier 1 — essential Indic foundation/teacher models

**SraVaani 1.5 — first priority for a clean open teacher bake-off**

- Official Project Vaani materials describe a ~458M FastConformer with hybrid TDT/CTC, ~67 Indian languages and dialects, code-switched output, word timestamps and local CPU/mobile deployment.
- The official model card is MIT-tagged. It is distributed as FP16 TorchScript (~940 MB) and an INT8 ONNX package (~590 MB).
- The model is reported to be fine-tuned on around 39,000 hours of speech; the Project Vaani page documents the stages and language coverage.
- It is much closer to the desired deployment profile than a multi-billion-parameter API-only system.
- It still needs to be evaluated on exactly the same waveforms and references. Published averages are not our own head-to-head result.

**Indic-Transcribe Core/Flex — highest-priority next in-domain benchmark after licence acceptance**

- The official Core card describes a 1.2B-parameter FastConformer/Transformer system built on Canary-1B-v2, 25 languages, native-script output, code-mixing and automatic language ID. AI4Bharat's IndicConformer model card now explicitly directs users to Indic-Transcribe as the newer, higher-quality system.
- The publisher's Voice of India comparison reports 8.7 OIWER for Core and 11.3 for Flex, versus 17.8 for IndicConformer; OIWER uses orthographic variants and multiple references, so do not compare these figures directly with our plain Vistaar/FLEURS WER.
- Access is gated and requires accepting the Indic Open Model License v1.0. The publisher says quantisation, distillation and modification are permitted, but derivatives must remain under the same license; hosting it as an API for third parties needs prior written permission unless the stated exceptions apply; and the Canary-1B-v2 base-model licence must also be checked. Accept those terms before downloading or integrating.
- The model card says its single-pass path refuses audio longer than 45 seconds (use its chunking helper), it is trained for single-speaker input, and automatic LID is uneven for Hindi-belt languages. Our first comparison should supply explicit language hints and score single-speaker clips, then test LID/code-switching separately.
- It is a promising teacher and distillation target, not an automatic production choice or a released SOVEREIGN component.

**IndicConformer-600M — essential in-domain reference**

- 600M multilingual hybrid CTC+RNNT model for 22 scheduled languages, with MIT metadata on the official model card.
- The model card now points readers to Indic-Transcribe as the newer, higher-quality option.
- A speaker-disjoint IndicVoices study reports this model as the strongest unfine-tuned system among its evaluated systems for Assamese, Bengali, Hindi and Odia.
- The project has already seen promising CTC adaptation movement, but the partial adapter regressed Assamese and was not standalone.
- Benchmark both CTC and RNNT paths where available. Do not assume the 120M community ONNX export is the official 600M checkpoint.

**Indic-Transcribe Core — high-accuracy upper-bound reference**

- Publisher card lists 25 languages, code-mixing, native-script output and automatic language identification.
- It is a 1.2B FastConformer/Transformer model based on Canary-1B-v2 and a 4.6 GB checkpoint.
- The publisher's Voice of India table reports 8.7 average OIWER for Core; this is a publisher-specific metric and cannot be compared numerically with the project's FLEURS WER.
- Its Indic Open Model License permits broad internal use, commercial self-hosting and internal fine-tuning/distillation, but a derivative shared with third parties carries the same license; third-party hosted inference has prior-approval conditions, and other scale/use restrictions apply. The base Canary component has its own terms too.
- Use it as a benchmark/teacher only after the account holder reviews and accepts its gates and a legal review resolves distribution/hosting implications. It is not automatically the best foundation for a differently licensed SOVEREIGN derivative.

**Indic-Transcribe Flex — output-format comparator**

- Same broad 1.2B Canary-derived model family; 27 languages.
- Adds native-script, mixed-script and romanized outputs.
- Evaluate separately from Core because output mode and task requirements differ; don't mix its score with native-script Core.

### Tier 2 — API and general multilingual comparators

**Sarvam Saaras v4** has now beaten SOVEREIGN on both the small matched FLEURS DEV slice and the 900-clip six-language Vistaar Kathbath sample, with paired intervals excluding zero on the latter. It remains a useful commercial quality ceiling, but API calls should be opt-in and cost-recorded.

**Gnani Prisma v3.0** is another essential commercial comparator. Gnani's published provider benchmark reports 17.05% macro WER over seven datasets and nine languages, just behind Saaras V4 at 16.62%; it also publishes Kathbath and Kathbath-noisy results. These are provider-published suite results, not directly comparable to our six-language 900-clip subset.

**Gemini Transcribe 1** is a different generation from Gemini 3.5 Transcribe. Google's December 2026 model card describes batch transcription up to eight hours, word-level timestamps, up to eight speakers on recordings under 15 minutes, and a separate Live model for real-time/8 kHz telephony. It supports more than 85 languages according to current documentation. There is no SOVEREIGN head-to-head result. The project's Free-tier experiment must remain limited to public data and a confirmed no-billing project because free-tier content may be used to improve Google's products.

**Meta Omnilingual ASR** provides an Apache-2.0 model family for more than 1,600 languages, including 300M CTC and 300M–7B LLM variants. Include a verified Indic-capable checkpoint as a broad-coverage stress comparator; do not assume high accuracy for a particular Indic language from a 1,600-language headline.

**Qwen3-ASR** supports Hindi among its listed languages, with offline and streaming modes and Apache-2.0 release according to its repository/report. It is a useful Hindi/global comparator, but not a 22-language Indic solution. AACL's speaker-disjoint study reports comparatively weaker Qwen3-ASR-1.7B results in its four-language experiment.

### Competitive reality

SOVEREIGN should not try to win every category with one small checkpoint immediately. The near-term opportunity is an excellent local CPU deployment path, plus language/domain specialist quality where the evidence supports it. The long-term opportunity is a strong open student distilled from the best Indic teachers and carefully selected natural speech.

---

## 5. What we should build: the recommended SOVEREIGN model system

Do not equate “one model file” with “one model system”. Build a staged system with clear teacher, student and deployment roles.

### A. Teacher layer: establish a trustworthy quality ceiling

Run a matched bake-off with:
1. SOVEREIGN/TinyASR INT4 (fixed reference).
2. SraVaani 1.5 official local checkpoint (TDT/CTC paths and INT8 export).
3. IndicConformer-600M CTC and RNNT.
4. Pravega greedy and beam+LM.
5. Indic-Transcribe Core/Flex where access and terms are cleared.
6. Saaras v4 and Gemini Transcribe 1 only on public test audio with explicit user-approved API use and full cost/privacy accounting.

For every system: pin revision/hash, input waveform, sample rate, language hint, output mode, normalization, decode parameters and runtime. Record missing language/model cells rather than dropping them from the macro.

### B. Data layer: make natural speech the centre of gravity

As of the latest run review, a same-audio Gemini Transcribe 1 result still does not exist. The paid Gemini Developer API route is now implemented using GEMINI_API_KEY, with a US$5 estimated-usage cap plus 15% headroom; the first run stopped at preflight because that repository secret was absent, before any audio was staged or sent. The separate Cloud WIF route also remains available, and the no-billing Free-tier route must only be used with a verified project without billing. The current evidence gap is not solved by more FLEURS clips. Build a legally auditable, speaker-diverse speech mixture:

- Use permitted IndicVoices TRAIN after account-owner gate acceptance and schema/speaker/license verification. Make speaker-HMAC and recording-level separation global across language configurations.
- Keep publisher VALID/DEV for development only and any true TEST split sealed. Do not fabricate an IndicVoices publisher TEST if the release does not provide one.
- Use Common Voice 28.0 TRAIN only after the account holder accepts Mozilla Data Collective terms and supplies credentials privately. The currently recorded validated training counts are highly imbalanced: 860 Assamese, 18,927 Bengali and 782 Odia. This is useful controlled read speech but insufficient as the only training source for natural speech.
- Keep Humyn and other single-split corpora strictly within the purpose permitted by their license and data card. A single train split is not automatically a clean held-out test set.
- Maintain gold human references. Teacher agreement is a filtering signal, not ground truth. Keep teacher disagreement clips for human review or supervised-only learning.
- Track exact audio hashes, transcript source, speaker HMAC, domain, sample rate, source license and split. Deduplicate across corpora before splitting.
- Balance by language, speaker, region/accent, domain, channel and recording quality. Do not let Bengali volume or clean read speech dominate the low-resource languages.
- Keep synthetic/TTS augmentation separate and labelled; never let synthetic speech substitute for natural-speech evaluation.

### C. Student architecture: a credible first candidate

**Recommended hypothesis:** one multilingual, streaming-capable Conformer/Zipformer-family encoder with a shared script-aware tokenizer, an auxiliary CTC head and a TDT/RNNT streaming head.

Why this is the most defensible direction:

- The CTC head supports efficient alignment, fast greedy decode and a useful auxiliary training signal.
- TDT/RNNT provides incremental decoding and a natural route to low-latency streaming.
- A shared encoder can learn cross-language acoustic features; small language/domain adapters should be introduced only if ablations demonstrate a real advantage.
- The tokenizer must handle all target scripts, combining marks, mixed-language tokens and names without transliteration being silently forced.
- Explicit language conditioning can improve known-language tasks; automatic LID and mid-utterance code switching must be benchmarked as separate capabilities.
- A shallow-fusion LM or optional rescoring stage can help vocabulary, but must not hallucinate plausible text unsupported by audio.

Do not revive the generic BiGRU/CTC student. Do not copy Hindi Zipformer weights into a Zapformer student. Start from the actual upstream training recipe and a model family with compatible checkpoints/tokenizer/decoder.

### D. Distillation: use teacher diversity, not teacher voting alone

A controlled training sequence:

1. Gold-only baseline using human-labelled TRAIN data.
2. Teacher-only inference on TRAIN audio with SraVaani, IndicConformer and one independent architecture where allowed.
3. Alignment-aware, confidence-calibrated pseudo-label selection. Keep teacher identities, disagreements and confidence internally.
4. Sequence-level distillation first, with gold + accepted pseudo-label mixtures.
5. Optional token/logit KL only when teacher and student distributions are available on matching prefixes; do not approximate logits from transcript text.
6. Replay broad-language and hard-domain examples to prevent catastrophic forgetting.
7. Train multiple seeds, average checkpoints only according to pre-registered rules, export through the intended native runtime.
8. Test float, INT8 and INT4 packages separately. Quantization is part of the model and must pass the same per-language quality gate.

### E. Don't force one package size before quality is known

The former 20 MiB goal should remain an experiment, not an architectural constraint. First measure full-precision student quality, then search a Pareto frontier across parameter count, bytes, peak RAM, RTF, p95 latency and WER/CER. A slightly larger model that actually works across languages is a better first release than an ultra-small model that collapses or needs a 2.5 GB base checkpoint.

A practical future product may expose two validated tiers:
- **SOVEREIGN Edge:** smallest model that passes per-language non-inferiority and local CPU limits.
- **SOVEREIGN Quality:** a larger local model for better accuracy and optional streaming.
Both must share the same audio normalization, API and benchmark registry.

---

## 6. The benchmark programme that can prove a win

### Freeze the protocol

For every benchmark set, publish:
- exact dataset, source revision, license and split;
- exact audio-hash manifest and language/domain counts;
- speaker/recording counts and split-overlap audit;
- model/runtime revisions and asset hashes;
- sample rate, channel handling, VAD, normalization and decoder settings;
- metric code version and normalization;
- model load, cold/warm latency, RTF, p50/p95, peak RSS and actual package size;
- 2,000+ paired speaker-cluster bootstrap replicates for natural speech (utterance bootstrap only for corpora without safe speaker identity);
- complete per-language tables and missing-result cells.

### Required tracks

| Track | Minimum purpose | Must not be confused with |
|---|---|---|
| FLEURS read speech | Reproducible cross-language sanity and published benchmark comparability | Spontaneous speech readiness |
| Common Voice speaker-disjoint | Controlled read-speech robustness | Real conversational domain |
| IndicVoices natural/ex tempore | Primary Indian speech qualification | A hidden test unless the split is genuinely locked |
| Code-switch and mixed script | Hinglish and intra-utterance switching | Monolingual WER |
| Noise/telephony/8 kHz | Real deployment robustness | Clean 16 kHz microphone quality |
| Multi-speaker | Diarization + per-speaker WER | Single-speaker ASR |
| Streaming | First stable partial, revisions and latency | Full-context transcription speed |

### Promotion gates

Retain the project's existing conservative thresholds as a minimum:

1. Candidate completes real training and clean native-runtime inference; no blank collapse or export mismatch.
2. On a fresh speaker-disjoint primary natural-speech DEV set, the candidate improves macro WER by at least 1.0 absolute percentage point versus the strongest matched baseline, with the paired speaker-cluster 95% interval excluding zero in its favour.
3. No target language regresses by more than 1.0 WER point or 0.5 CER point.
4. Read, conversational, code-switch and noisy outcomes remain separate; one track cannot compensate for another.
5. At least two independent inference reproductions; use multiple training seeds where compute permits.
6. Exported INT8/INT4 package passes the same quality gates and measured target-hardware limits.
7. Model, data and derivative licensing is cleared for the exact distribution/hosting plan.

The 1-point rule is a project gate, not an industry standard. It prevents shipping a model based on tiny or statistically ambiguous movements.

---

## 7. Immediate execution order

### Priority 0 — close existing evidence

1. Finish workflow #53276335405: SOVEREIGN vs Pravega on the pinned FLEURS TEST split. Publish the artifact only if inference succeeds. It is a public test reproduction, not blind evaluation.
2. Keep its result separate from the 90-clip validation manifest and all previous benchmark runs.
3. Add per-language progress output and terminal completion reporting to future workflows. Avoid a single opaque long inference step.

### Priority 1 — teacher bake-off

4. Benchmark official SraVaani 1.5 on the same 90-clip manifest and on a separate natural-speech DEV set, if account-owner model access is accepted.
5. Benchmark official IndicConformer-600M CTC and RNNT on those exact waveforms.
6. Run Indic-Transcribe Core/Flex only after terms, derivative rights, base-model obligations and inference hardware requirements are reviewed.
7. Compare the exact same open models on local CPU hardware; compare APIs in a separately labelled end-to-end hosted-latency/cost track.

### Priority 2 — unlock real training data

8. The IndicVoices workflow currently requires the account owner's private HF_TOKEN and acceptance of the gated model/data terms. The prior preflight stopped before accessing audio because the token was absent. No workaround should bypass the gate.
9. Common Voice 28 requires owner acceptance of the dataset terms and private MDC credentials. Do not paste API keys or HMAC salts into chat.
10. Establish the first gold natural-speech dataset with speaker/recording split verification and manual transcript quality checks.

### Priority 3 — train the student

11. Train a gold-only baseline first.
12. Add multi-teacher pseudo-labels as a controlled ablation, never training on DEV/TEST.
13. Compare a full-capacity multilingual TDT baseline to a compact encoder sweep. Keep CTC-only negative control retired.
14. Evaluate the native exported runtime, not only Python model output.
15. Quantize only after float quality wins.

### Priority 4 — public release

16. Run a genuine speech recording on physical consumer hardware (Windows and Linux), not a tone.
17. Publish exact ZIP hashes, a durable tagged release, dependency/SBOM report, model card, dataset/model notices, security reporting path and changelog.
18. Keep the preview clearly marked as a developer release with known limitations.
19. Publish a fresh leader-board-like report only after matched, speaker-disjoint results are verified.

---

## 8. How to present SOVEREIGN to the world

### Positioning now

**Recommended headline:**

> SOVEREIGN — local-first speech recognition for Indian languages, built for transparent evaluation and CPU deployment.

**Supported one-line description:**

> An early developer toolkit exposing seven Indian-language runtime routes for offline CPU transcription on Linux and Windows, with reproducible benchmarks and openly documented limitations.

The story should be engineering honesty:
- We made local CPU transcription easy to run.
- We exposed seven language routes in one package.
- We publish model provenance and matched benchmark methods.
- We learned that fast read-speech inference does not automatically translate into conversational quality.
- We are building a better teacher-to-student model path with natural-speech, speaker-disjoint evaluation.

### Do not say yet

- “Best Indian ASR”, “beats every model”, “beats Gemini”, “Gemini-level accuracy”, or “state of the art”.
- “All 22 Indian languages” or “all seven languages accuracy validated”.
- “Call-centre ready”, “telephony grade”, “noise robust” or “conversation ready”.
- “SOVEREIGN-trained model” for the current upstream TinyASR baseline.
- “Mobile”, “ARM”, “macOS” or “browser ASR” for the current preview.
- “20 MiB model” as a measured result.
- Any publisher leaderboard number as if it were our matched result.

### Evidence card to publish today

| Item | Public claim |
|---|---|
| Runtime routes | 7: Assamese, Bengali, Gujarati, Hindi, Marathi, Odia, Punjabi |
| Quality-validated languages | 4 on small project-specific read-speech samples |
| Local packages | Linux x86_64 and Windows x64 hosted-runner validation passed |
| Current model | Pinned upstream TinyASR INT4 integrated by SOVEREIGN |
| Best demonstrated trait | Fast local CPU inference on the tested runner |
| Biggest gap | Natural conversational speech and broader speaker-disjoint proof |
| New student | Not promoted; current baseline remains the reliable runtime |
| Gemini Transcribe 1 | No same-audio result |

### Launch sequence

**Phase 0 — developer preview:** release the current local runtime only after physical-device validation, durable artifacts and exact release checks. Invite developers to test specific languages and contribute benchmark recordings/references under documented consent and license terms.

**Phase 1 — research release:** publish the teacher matrix, natural-speech results, error slices, bootstrap intervals and data lineage. Make the benchmark reproducible.

**Phase 2 — model release:** publish a SOVEREIGN-trained checkpoint only when the acceptance gates pass. Include model card, training/evaluation data statement, checkpoint hash, export hashes, quantization results and known limitations.

**Phase 3 — category leadership:** only claim leadership within the measured scope—for example, “lowest WER among evaluated offline CPU systems on the locked Odia speaker-disjoint set at X RTF”—with the exact model list, test definition, sample and confidence interval.

### Suggested public narrative

> We started with a practical question: can Indian-language transcription run locally on ordinary CPUs without every recording being sent to a hosted API?
>
> SOVEREIGN now packages seven language routes for Linux and Windows and publishes its evaluation methods. Our early results show the trade-off clearly: the current TinyASR-based runtime is fast, but clean read-speech scores do not guarantee conversational accuracy. In matched testing, some hosted and larger Indic systems are more accurate; in local CPU testing, SOVEREIGN is competitive on speed.
>
> We are now moving from a runtime integration to an actual model research programme: benchmarking the strongest Indic teachers, building a legally auditable natural-speech dataset, and distilling a compact streaming model with speaker-disjoint evaluation.
>
> We will publish the wins, the regressions and the limits. The goal is not a headline claim; it is a speech system developers can reproduce and trust.

---

## 9. Final verdict

**Are we overtaking the frontier today? No.**

We have an honest and useful deployment advantage in local CPU operation. We have not established accuracy leadership against Saaras, SraVaani, Indic-Transcribe or Gemini Transcribe 1. On conversational and contextual speech, the evidence identifies a major gap. The current student has not beaten the validated upstream baseline in a promotion-grade native-runtime evaluation.

**What is the most promising path?** Stop iterating blindly on the smallest student. First obtain the strongest lawful Indic teacher baseline on identical audio. SraVaani 1.5 and IndicConformer-600M are the cleanest first open teacher candidates to test; Indic-Transcribe Core is an important quality reference but its license and derivative/hosting obligations require care. Then train on speaker-diverse gold natural speech, add multi-teacher distillation, and optimize the student for CPU/streaming only after quality is established.

**What should the world hear now?** SOVEREIGN is building transparent, local-first Indic speech infrastructure. The present preview is real; the future SOVEREIGN model is still a research goal. Being explicit about that distinction is the strongest possible foundation for credibility.

---

## Sources and linked experiment records

### Repository evidence
- SOVEREIGN Saaras matched benchmark report (1 Jan 2027)
- SOVEREIGN free CPU ASR benchmark report (2 Jan 2027)
- SOVEREIGN Indic DiarBench pilot results (1 Jan 2027)
- SOVEREIGN Humyn multi-speaker natural results (29 Dec 2026)
- SOVEREIGN IndicContextEval speaker-clustered results (29 Dec 2026)
- SOVEREIGN Indic ASR error-analysis decision (1 Jan 2027)
- SOVEREIGN Micro-v0 acceptance and promotion gates (30 Dec 2026)
- SOVEREIGN Indic ASR teacher-student roadmap (1 Jan 2027)
- SOVEREIGN Gemini Transcribe 1 gap analysis (2 Jan 2027)
- SOVEREIGN open-source release readiness (1 Jan 2027)
- SOVEREIGN 0.1 global preview launch kit (2 Jan 2027)
- [Natural-speech benchmark workflow #53170097217](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53170097217)
- [Current Pravega held-out FLEURS run #53276335405](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53276335405)

### External model and research sources
- [Project Vaani — SraVaani 1.5](https://vaani.iisc.ac.in/models/sravaani-1.5)
- [SraVaani 1.5 official model card](https://huggingface.co/ARTPARK-IISc/SraVaani-1.5)
- [AI4Bharat IndicConformer-600M model card](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)
- [Bodhan AI Indic-Transcribe Core model card](https://huggingface.co/bodhan-ai/indic-transcribe-core)
- [Bodhan AI Indic-Transcribe Flex model card](https://huggingface.co/bodhan-ai/indic-transcribe-flex)
- [Indic Open Model License v1.0](https://github.com/Bodhan-AI/bodhan-model-info/blob/main/licenses/indic-open-model-license/v1/Indic_Open_Model_License.md)
- [Gemini Transcribe 1 model card](https://deepmind.google/models/model-cards/gemini-transcribe-1/)
- [Meta Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr)
- [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)
- [Speaker-disjoint Indic ASR evaluation, AACL 2026](https://aclanthology.org/2026.aacl-srw.38/)
- [Spashta Audio-Bench, Interspeech 2026](https://www.isca-archive.org/interspeech_2026/dutta26_interspeech.html)
