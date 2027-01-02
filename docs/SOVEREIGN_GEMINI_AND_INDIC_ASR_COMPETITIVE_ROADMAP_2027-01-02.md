# SOVEREIGN: Gemini and Indian ASR Competitive Gap & Roadmap

**Date:** 2 January 2027  
**Status:** Research strategy; no release or leadership claim  
**Scope:** Compare the current SOVEREIGN/TinyASR-derived system with current global and India-focused ASR systems, then define the evidence and engineering work required to become best-in-class for Indian speech.

## Executive assessment

SOVEREIGN is not currently close enough to claim parity with Gemini Transcribe 1 or the best India-focused systems. We do not yet have a valid matched benchmark against Gemini Transcribe 1. The current public FLEURS fallback has reached model setup but has not completed inference; the latest run is being checked after a zero-quota validation fix.

The most relevant India-focused reference is Sarvam Saaras V4. A third-party Vistaar results page, last modified 30 December 2026, reports Saaras V4 at **16.62% macro WER** over seven datasets and nine Indian languages (66,133 clips). More directly, our matched 120-clip, four-language FLEURS DEV run measured **12.954% macro WER for Saaras V4 versus 16.080% for SOVEREIGN**, a 3.131 pp paired difference with 95% CI [−4.340, −1.869]. Saaras was about 3.77× slower on the CPU-based service-latency comparison, measured per clip end-to-end. This is a provider-comparison page from Gnani, not an independently audited leaderboard, but it is substantially more useful than comparing unlike global averages.

Google's newest dedicated ASR release is **Gemini Transcribe 1**, launched on 10 December 2026. Google's announcement reports 2.2% non-streaming WER and 2.6% streaming WER on Artificial Analysis, and the product supports 93 languages. These are global aggregate numbers, not a published India-only 22-language result. Google's support table marks Hindi as Supported but Assamese, Bengali, Gujarati, Kannada, Malayalam, Marathi, Oriya, Punjabi and Telugu as Experimental. This distinction matters: the goal should be the best dependable ASR for Indian speech, not merely an impressive global English-heavy number.

SOVEREIGN has a promising edge-runtime footprint, but its present model lineage is a third-party ~60M-parameter TinyASR Zipformer/Zapformer family with INT4 runtime packs. The project currently wraps and integrates those upstream models. It is not yet a new SOVEREIGN-trained foundation ASR model.

## Current SOVEREIGN evidence

### What we know

- Earlier matched FLEURS sample: SOVEREIGN/TinyASR WER was approximately **18.826%**, versus approximately **15.223%** for Saaras on a 90-clip, three-language read-speech comparison (Assamese, Bengali and Odia). That is about **3.60 absolute WER points** and about **23.7% higher relative WER** for SOVEREIGN on that small sample.
- Natural-speech pilot: approximately **45.5% WER** on the Indic DiarBench pilot. This is not directly comparable with Vistaar or FLEURS, but it is a serious sign that conversational, spontaneous and recording-condition robustness is not solved.
- The completed matched FLEURS TEST diagnostic (160 clips, 40 each in Assamese, Bengali, Hindi and Odia) measured **16.89% macro WER for SOVEREIGN** versus **16.68% for IndicConformer-600M**. The paired utterance-bootstrap difference was only 0.22 points in IndicConformer's favour, with a 95% interval from −1.07 to +1.60 points; it therefore does not establish a WER winner. SOVEREIGN ran about 2.6× faster on CPU. This is a small public read-speech test sample, not speaker-disjoint or blind evidence. See the full result note.
- The upstream TinyASR benchmark page currently reports **9.20% WER on Hindi FLEURS** for TinyASR, compared in that same chart with Google Chirp 3 at 7.02%, Microsoft MAI Transcribe 2.5 at 5.82%, and Voxtral Small Transcribe 3 at 7.04%. This is useful as an upstream reference only; it is not a score for the exact current SOVEREIGN branch build and must not be merged with our 90-clip or 160-clip figures.

### What we do not know

- Exact current SOVEREIGN WER/CER by all 22 languages on one held-out benchmark.
- Its directly measured gap to Gemini Transcribe 1 or Saaras V4 on the same four-language 120-clip FLEURS DEV audio and normalization. The earlier 90-clip Saaras comparison is only a separate small three-language read-speech reference.
- Performance on code-switched speech, dialects, 8 kHz telephony, noisy audio, far-field speech, proper nouns, digits, names and long-form multi-speaker recordings.
- Speaker-disjoint uncertainty intervals and a human-verified private gold test set.
- Whether any fine-tuned TinyASR student can beat its base model without damaging latency, memory or low-resource coverage.

## Competitive landscape

### 1. Gemini Transcribe 1 / Gemini Transcribe Live 1

Google launched the new models on 10 December 2026. Its announcement reports:
- Gemini Transcribe 1: 2.2% WER on Artificial Analysis non-streaming.
- Gemini Transcribe Live 1: 2.6% WER on Artificial Analysis streaming and a #1 Voice Arena streaming rank at announcement.
- Gemini Transcribe 1 supports 93 languages; Live 1 supports 88.
- Features include language detection, code-switching, word-level timestamps for batch, speaker diarization (up to eight speakers, with limits) and custom vocabulary up to 1,000 terms.

These figures are not directly comparable with an Indian-language-specific WER. The product's current language-readiness table marks Hindi and English (India) Supported; many major Indian languages are Experimental. The documented Google Cloud multi-regions are US and EU, not India, so data-location and customer-consent implications must be reviewed before uploading sensitive Indian recordings.

### 2. Sarvam Saaras V4

Sarvam announced Saaras V4 on 25 September 2026. It describes an audio encoder plus an in-house 3B hybrid state-space language-model decoder, and supports transcription, translation, verbatim, transliteration and code-mixed output. Sarvam claims state-of-the-art performance across all 22 Indian languages.

Gnani's Vistaar results provide a useful external cross-provider comparison using the official AI4Bharat scorer:
- Macro WER: Saaras V4 16.62%; Gnani Prisma v3.0 17.05%; Soniox 19.76%; ElevenLabs Scribe v2 19.98%; Microsoft 21.05%.
- Saaras V4 had the lowest WER on six of nine languages and four of seven datasets in that table.
- Saaras V4 per-language WER in that table: Hindi 10.77%; Bengali 13.35%; Marathi 14.11%; Gujarati 15.12%; Punjabi 12.53%; Kannada 14.20%; Telugu 20.38%; Tamil 21.80%; Malayalam 27.30%.
- The seven datasets include Common Voice, FLEURS, GramVaani, IndicTTS, Kathbath, Kathbath-noisy and MUCS. The public Vistaar page states 66,133 clips across nine languages.

This should be the first direct India-centric target for SOVEREIGN. It is more informative than a single small FLEURS test.

### 3. Independent conversational Hindi/Hinglish diagnostic

The public Logatra benchmark compares providers on public Indian speech and 132 held-out conversational chunks (~48 minutes) of Hindi/Hinglish from 2026 CC-licensed videos. Its README reports strict held-out WER of 25.8% for Saaras V4, 22.8% for Saaras V3 and 22.2% for Gemini 3.5 Flash. This is not a clean gold-standard leaderboard: held-out references are silver consensus labels, and Gemini, Saarika and Whisper contribute to reference construction. The benchmark quantifies this self-reference exposure (38% of Gemini rows, for example), so Gemini's held-out score is an upper bound and must not be presented as an unbiased comparison. It has no results yet for Gemini Transcribe 1.

This dataset is still a useful additional diagnostic if we preserve its label-quality caveat and score SOVEREIGN as a non-contributor using its exact normalization and manifests.

### 4. Open/on-device model reference

The upstream TinyASR project describes approximately 60M parameters and 30–38 MiB INT4 packs across roughly 75 languages, with streaming and full-context decoding. Its published benchmark includes Qwen3-ASR, Whisper variants, Cohere Transcribe 2, Parakeet, Google Chirp 3 and MAI Transcribe 2.5. This demonstrates the efficiency advantage of the current SOVEREIGN runtime lineage. It does not provide evidence that the same small model can match the accuracy of larger speech models on conversational Indian audio.

## Strategic product decision: two SOVEREIGN tracks

Do not throw away the edge runtime. Split the roadmap into two products with separate acceptance gates.

### SOVEREIGN Edge

- Keep the TinyASR-derived Rust runtime as the small, offline, low-memory option.
- Improve data normalization, code-switch detection, vocabulary support, VAD, language identification and language-pack quality.
- Fine-tune from upstream float32 checkpoints only as an experimental branch; do not promote unless the held-out tests improve.
- Preserve an explicit small-model target (roughly tens of MiB quantized) and report size, RAM, latency, battery and offline behavior alongside WER.

### SOVEREIGN Foundation

- Build a separate high-accuracy model line. The first baseline should include AI4Bharat IndicConformer-600M and open multilingual speech encoders; compare CTC/RNNT and encoder-decoder approaches on the same split.
- Train/adapt on legally accessible, speaker-balanced Indic speech. Do not assume TinyASR fine-tuning alone will reach frontier accuracy.
- Target an audio encoder plus multilingual text decoder architecture, with CTC/RNNT auxiliary objectives, explicit language-ID and code-switch tasks, and robust normalization. A 3B decoder is a research reference (Saaras V4), not a requirement to blindly copy its size or design.
- Use teacher transcripts from multiple independent systems only on training/unlabelled data; adjudicate uncertain samples with human reviewers. Never pseudo-label the held-out benchmark or use benchmark references in training.
- Distill the best Foundation model into the Edge line once Foundation accuracy is proven.

## Data strategy

Use a rights-first data engine. Current public sources worth prioritizing:

1. **IndicVoices** — the Hugging Face dataset card reports 23.7K hours across 22 languages, 51K speakers and 400+ districts, with 11.2K hours transcribed in its 23 December 2025 update. This is the best starting point for naturally spoken, diverse Indian speech, subject to accepting access and checking each subset's license and terms. The earlier gated workflow still requires the account holder to add HF_TOKEN as a GitHub Actions repository secret; do not paste tokens in chat.
2. **Shrutilipi** — more than 6,400 hours mined from All India Radio in 12 languages and published under CC-BY-4.0. It is valuable for news/read speech, but should not dominate conversational training.
3. **Vistaar** — use as the official benchmark suite and score with its official scorer, not as a casual source of training audio.
4. **Private gold set** — commission consented native-speaker recordings across districts, dialects, age groups, gender, microphones and environments. Include spontaneous, conversational, telephony, far-field, code-switched and domain-specific speech. Keep a speaker-disjoint private test set under a custodian who does not train the model.

Data should be partitioned by speaker and source before training. De-identify metadata. Retain consent, source, license and withdrawal records. Store verbatim transcripts separately from normalized transcripts so the scorer cannot hide content errors.

## Evaluation programme

### Gate A — reproducible baseline

- Treat the 160-clip FLEURS result as a preliminary baseline and reproduce it on a larger held-out and speaker-disjoint natural-speech set.
- Add the full official Vistaar benchmark, nine languages and seven datasets, with the official scorer and per-language/dataset breakdown.
- Add the Logatra held-out Hindi/Hinglish diagnostic as silver-reference only.
- Keep the existing IndicVoices speaker-disjoint evaluation as the primary natural-speech gate.

### Gate B — current frontier comparison

Run SOVEREIGN, IndicConformer-600M, Saaras V4, Gemini Transcribe 1, Gemini Transcribe Live 1, Google Chirp 3, Microsoft MAI Transcribe 2.5, Qwen3-ASR 1.7B and Whisper Large V3 Turbo on exactly the same licensed audio. Report only models with a valid output for each row; show coverage separately. Never compare one model's full set with another model's partial set.

Minimum sample:
- 22 language coverage matrix, including major and low-resource languages.
- At least 500 speaker-disjoint clips per language for a development comparison.
- A larger hidden gold set per language before public "best in India" claims.
- For each language: standard WER, CER, Indic-aware normalized WER, script-agnostic WER for code-mix, entity/digit accuracy and language-ID error.
- For streaming: first-token latency, final latency, real-time factor, p50/p95 latency, interruption/recovery and end-of-turn accuracy.
- For deployment: model download size, resident RAM, CPU/GPU cost, throughput and per-audio-hour cost.

Use paired bootstrap by speaker/source cluster—not by utterance alone—for final confidence intervals. Publish confidence intervals, sample counts, exclusions, model versions, timestamps, prompt settings, decoding settings, scorer version and hashes.

### Gate C — model improvement

- Error-cluster the data by language, dialect, phonetic confusion, code-switch boundary, names/entities, digits, noise and speaking style.
- Improve weak language-specific data before scaling model size.
- Fine-tune a strong multilingual encoder with balanced sampling and language/dialect metadata. Compare CTC, RNNT and encoder-decoder heads.
- Add multi-teacher pseudo-labelling for permitted training audio, followed by targeted human review.
- Train text normalization and code-mix handling as explicit objectives, not opaque post-processing.
- Run ablations and regression tests after each change; no model promotion based on a single aggregate score.

### Gate D — quantization and product

- Distill Foundation into Edge only after Foundation passes accuracy gates.
- Compare INT8/INT4 and quantization-aware training; track per-language regressions, not only average degradation.
- Ship batch, streaming and on-device runtimes with the same tested normalization policy.
- Keep confidence/abstention behavior for low-confidence or unsupported languages rather than hallucinating.

## Acceptance thresholds for a leadership claim

A "best Indian speech model" claim should require all of the following:

1. A private, consented, speaker-disjoint, human-gold benchmark covering all 22 languages and multiple dialects.
2. Lowest or statistically tied-lowest macro WER among all evaluated models on the full common intersection; separately publish per-language wins and losses.
3. No language materially regresses while optimizing the macro score. Define a per-language regression ceiling before training.
4. Strong performance on spontaneous and conversational audio, noisy/telephony audio and code-switching—not only FLEURS read speech.
5. Comparable latency, cost, availability and coverage; accuracy alone is not the whole product.
6. Reproducible external audit and independent replication.

A good engineering target is to beat Saaras V4 on the Vistaar common set and Gemini Transcribe 1 on every Indian language where Gemini claims support, while maintaining superior breadth/latency/cost for low-resource and offline use. This is a goal, not a result.

## Budget and execution controls

The user has expressed willingness to spend on the project. Paid provider calls still need valid API credentials and an enforceable spend cap; no key is currently available to the benchmark workflow. Do not add credentials to source files or chat. Add provider keys only as repository Actions secrets. Use a small representative pilot first, cache every raw response, compute cost from audio duration, stop on a hard budget limit and never re-send the same audio unnecessarily.

Published pricing checked 2 January 2027:
- Google Gemini Transcribe 1: approximate blended price **US$0.0032/audio-minute**.
- Sarvam speech-to-text: **₹0.49/audio-minute** pay-as-you-go.
- Indicative cost for 100 audio-hours: about **US$19.20** for Gemini Transcribe 1 and **₹2,940** for Saaras API, before taxes, storage, retries or plan-specific terms. These prices may change; verify at run time.

No paid API calls or paid GPU jobs have been initiated by this strategy document. The paid Gemini Cloud route uses short-lived GitHub OIDC credentials with Google Workload Identity Federation rather than a long-lived service-account JSON key. Configure the repository variables described in docs/SOVEREIGN_PAID_PROVIDER_BENCHMARK_SETUP_2027-01-02.md before dispatching it.

## Immediate next steps

1. Inspect [the 120-clip DEV comparison with Hima-ASR Q4](SOVEREIGN_FLEURS_DEV_120CLIP_HIMA_COMPARISON_2027-01-02.md) and [the 160-clip TEST comparison with IndicConformer-600M](SOVEREIGN_FLEURS_160CLIP_INDICCONFORMER_RESULT_2027-01-02.md), then run the official Vistaar scorer against SOVEREIGN and available reference systems; the FLEURS result shows near-parity with IndicConformer but is too small and too read-speech-heavy to guide the whole roadmap.
2. Use the completed four-language FLEURS DEV results (SOVEREIGN, Hima and Saaras V4) as a preliminary error baseline; complete SraVaani when gated access is configured and Gemini Transcribe 1 Cloud when Google Workload Identity Federation is configured.
3. Secure IndicVoices access and run the speaker-disjoint natural-speech gate; this remains the main blocker for claims about real-world Indian conversational speech.
4. Build error buckets from the exact per-language failure modes, particularly Hindi, before changing the model. Keep the tiny Edge line separate from Foundation experiments.
5. Use a rights-cleared multilingual training mix and run controlled encoder/decoder adaptation and teacher distillation. Do not train on benchmark test audio.

## Sources (checked 2 January 2027)

- Google, *Accurate, robust transcription for real-world audio* (10 Dec 2026): https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-transcribe-1/
- Google Cloud, *Gemini Transcribe 1* product documentation and language readiness: https://docs.cloud.google.com/gemini/platform/models/gemini/transcribe-1/
- Google Cloud, Gemini Transcribe 1 pricing: https://cloud.google.com/model-garden/pricing
- Sarvam AI, *Introducing Saaras V4* (25 Sep 2026): https://www.sarvam.ai/blogs/introducing-saaras-v4
- Gnani AI, Vistaar cross-provider benchmark (last modified 30 Dec 2026): https://docs.gnani.ai/api/benchmarks/speech-to-text/vistaar
- TinyASR upstream model card: https://huggingface.co/TelegramMessenger/TinyASR
- TinyASR multilingual benchmark: https://dkaraush.github.io/tinyasr/benchmark.html
- Logatra benchmark README and limitations: https://github.com/Nemukai/logatra-benchmark
- IndicVoices dataset card (23 Dec 2025 update): https://huggingface.co/datasets/ai4bharat/IndicVoices
- Shrutilipi dataset card: https://huggingface.co/datasets/ai4bharat/Shrutilipi
- Sarvam API pricing: https://www.sarvam.ai/api-pricing


## Latest matched India-provider result (2 January 2027)

The paid provider workflow [#53307600790](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53307600790) successfully compared SOVEREIGN with Sarvam Saaras V4 on the same 120 FLEURS DEV clips (Assamese, Bengali, Hindi and Odia).

- SOVEREIGN macro WER: **16.080%**; Saaras V4: **12.954%**.
- Saaras WER advantage: **3.131 pp**, paired utterance-bootstrap 95% CI [−4.340, −1.869] pp (Saaras minus SOVEREIGN); excludes zero.
- Saaras macro CER: **3.032%** vs SOVEREIGN **4.391%**.
- SOVEREIGN mean clip latency: **0.550 s**; Saaras: **2.071 s**; SOVEREIGN was ~3.77× faster on this comparison.
- Estimated API usage: **₹11.84 ex GST** (24.165 audio minutes at ₹0.49/min); the workflow cap was ₹500 ex GST. Check provider billing for the actual invoice.
- Gemini was not run because the Google Cloud Workload Identity Federation repository variables are missing. No Gemini audio was sent.

Full metrics and limitations: [SOVEREIGN_FLEURS_DEV_120CLIP_SAARAS_V4_COMPARISON_2027-01-02.md](SOVEREIGN_FLEURS_DEV_120CLIP_SAARAS_V4_COMPARISON_2027-01-02.md).
