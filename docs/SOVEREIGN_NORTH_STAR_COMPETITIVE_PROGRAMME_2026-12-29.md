# SOVEREIGN North Star — Competitive Speech Model Programme
**Date:** 29 December 2026  
**Research scope:** Automatic speech recognition (ASR), with Indian multilingual speech as the first frontier and global multilingual expansion as a later track.  
**Status:** Competitive strategy and test contract. No new SOVEREIGN quality claim is made here.

## 1. The goal

Build a SOVEREIGN speech-recognition model family that can independently outperform the strongest available alternatives on real Indian speech, and then expand the same research programme to broader multilingual ASR.

"Best" must mean more than one low WER on one clean benchmark. The system must lead on a reproducible scorecard covering:
- all 22 constitutionally recognised Indian languages, plus Bhojpuri, Bhili, Haryanvi and Chhattisgarhi where data and evaluation permit;
- read, extempore, conversational, code-switched, noisy, telephony and long-form speech;
- native-script, mixed-script and romanized output modes;
- recognition quality, language identification, streaming responsiveness, latency, memory, model size and deployability.

We will not claim to beat every speech model in existence until we have compared against the strongest models that actually support the same language, task, audio and evaluation protocol. The immediate measurable ambition is to beat the best public and accessible commercial systems on independent Indian-language test sets, language by language, without hiding regressions behind an aggregate average.

## 2. The frontier moved — benchmark the strongest challengers first

The prior Pravega/SraVaani-only matrix is no longer adequate. The current leading challenger is AI4Bharat/Bodhan's Indic-Transcribe family.

### Primary Indian-language ASR challengers

| Candidate | Publicly documented capability | Why it matters | Current project treatment |
|---|---|---|---|
| `bodhan-ai/indic-transcribe-core` | 1.2B parameters; 25 languages; native-script output; code-mixing and automatic language ID; publisher reports 8.7 average OIWER on its Voice of India table | Strongest direct Indian-language comparator found in this scan | Must benchmark. Its Indic Open Model License is conditional/share-alike; gated download and full legal review required. Do not adopt as SOVEREIGN's base or redistribute derivatives until reviewed. |
| `bodhan-ai/indic-transcribe-flex` | Same 1.2B backbone family; 27 languages; native, mixed-script and romanized output; publisher reports 11.3 OIWER on the same table | Tests whether flexible transcription modes can be supported without giving away too much native-script accuracy | Benchmark separately from Core; same licensing gate and restrictions. |
| `ai4bharat/indic-conformer-600m-multilingual` | 600M multilingual hybrid CTC+RNNT model; 22 scheduled languages; MIT-tagged | Major reproducible open-model baseline; potential initialisation or architecture reference | Benchmark all supported languages; account holder must review current Hugging Face access gate before download. |
| `ARTPARK-IISc/SraVaani-1.5` | Official multilingual TDT model, broad Indic coverage; source model tagged MIT in prior audit | Strong speed and accuracy challenger | Test official checkpoint if access is approved; separately report the eight-language Sherpa-ONNX INT8 conversion already in the CLI. Never claim the conversion covers all 22. |
| `dheeyantra/pravega-streaming-asr-v1` | Multilingual Zipformer2/RNNT system; greedy, streaming and beam+LM paths | Existing reproducible CPU and streaming baseline | Retain as a core baseline and latency reference. |
| `ai4bharat/IndicASR` and related checkpoints | IndicVoices-trained multilingual systems; full language and checkpoint coverage must be audited by exact revision | Important in-domain family and data-aligned baseline | Inspect exact checkpoints, benchmark and record licence before use. |
| Saaras V3 | Strong commercial Indian-language comparator in publisher-reported Voice of India results | Prevents an open-only result from being called best available | Evaluate via an authorized API/demo if terms and budget permit; timestamp results and record API version. |
| Gemini 3 Pro / Flash and Phi-4-Multimodal-Instruct | General audio-language model comparators reported in recent Indian ASR studies | Checks whether a general audio-language model can beat specialised ASR | Include where API or checkpoint access is lawful and reproducible; report price, latency and exact model version. |

### Broader multilingual challengers

- `Qwen/Qwen3-ASR-1.7B` and `Qwen/Qwen3-ASR-0.6B`: streaming/offline recognition; the documented language list includes Hindi but not all major Indian languages. The model family is Apache-2.0. Treat it as a Hindi-capable/global comparator, not an all-Indic solution.
- Meta Omnilingual ASR: a family spanning compact 300M models through a 7B LLM-ASR model and more than 1,600 languages. Include its CTC and LLM variants as coverage/generalisation comparators; verify the exact checkpoint licence and its performance on each Indic language.
- BuzzASR: 102 language-specialised Whisper fine-tunes. Include the Hindi and Tamil checkpoints and any other Indian-language checkpoints actually available at the pinned revision.
- Whisper large-v3 / large-v3-turbo, NVIDIA Canary-1B-v2, Parakeet-TDT-0.6B-v3 and other high-performing general ASR systems: evaluate only on the supported language/task intersection.
- The current Open ASR Leaderboard is a useful broad sanity check, but its top-line mean-WER ranking is not a substitute for Indian-language testing. It must not be used to infer a model is best on Tamil, Odia or other Indic languages.

### Evidence quality — what the scan actually establishes

1. The Indic-Transcribe model card reports a 15-language Voice of India OIWER table with average values: Core 8.7, Saaras V3 10.7, Flex 11.3 and IndicConformer 17.8. Core's displayed per-language results are lowest on that table. This is publisher-reported evidence, not an independent reproduction by SOVEREIGN.
2. A recent AACL 2026 study evaluated eight model families on speaker-disjoint IndicVoices Assamese, Bengali, Hindi and Odia. It reports IndicConformer-600M without fine-tuning as the strongest overall system on those four languages. Among fine-tuned audio-language models, Phi-4-Multimodal-Instruct led three of the four languages and beat the strongest fine-tuned traditional baseline on WER in all four. That study does not evaluate Indic-Transcribe; its findings are evidence of benchmark sensitivity, not a contradiction we can resolve by comparing unrelated test protocols.
3. The 2026 Spashta Audio-Bench work evaluates models over seven corpora spanning 22 Indian languages and Indian-accented English. It explicitly finds that single-corpus and single-metric rankings hide domain sensitivity.

**Decision:** every number is a lead to reproduce, not a result we inherit. The benchmark registry in `experiments/competitive_model_registry_2026-12-29.json` tracks the candidates, source claims, exact access/terms blockers and next action.

## 3. Data strategy reset

### Main training target: IndicVoices, not Common Voice Tamil alone

The current Hugging Face IndicVoices card reports 23.7K hours of speech, 11.2K hours transcribed, 51K speakers, 400+ districts and 22 Indian languages. Its mix is reported as 8% read, 76% extempore and 15% conversational. The dataset card declares CC BY 4.0, but the files are access-gated and require the account holder to review and accept its current conditions. Full audio is reported at approximately 745 GB.

IndicVoices is the better central dataset hypothesis because it matches the real-world speech distribution we need to win on. Before using it, we must inspect the exact current revision, split structure, speaker-ID semantics, row-level fields, licence/consent provenance, audio access mapping and transcript versions. The 2025 dataset card's statistics must be pinned to the exact release we actually obtain.

### Additional datasets and their roles

- Common Voice 28 Tamil: retain as a small, clean, controlled read-speech and preprocessing smoke test. It is not the central source for a multilingual conversational model.
- Common Voice 28 Assamese, Bengali, Hindi and Odia: add a four-language controlled read-speech benchmark. The implementation stages publisher `train.tsv` only, creates a global speaker-HMAC 80/10/10 internal TRAIN/DEV/held-out TEST split, and never opens publisher DEV/TEST or `other.tsv`. This is a controlled read-speech baseline, not conversational evidence or a fully independent final test. Current MCD cards report validated audio hours of about 2.87 (Assamese), 49.31 (Bengali), 15.33 (Hindi) and 2.82 (Odia); the language volumes are heavily imbalanced and the Bengali archive is very large. Report counts per language and do not treat pooled scores as a representative Indic benchmark.
- Nirantar: 3,240 hours of transcribed extempore/conversational speech across 22 languages and 208 districts. Its manifests document speaker IDs and episode train/valid/replay splits. The public repository inspected in this scan did not declare a dataset licence; do not train on or redistribute its data until the rights holder provides clear written permission and provenance.
- FLEURS: controlled multilingual benchmark and comparability set; not sufficient for conversational claims.
- Other read-speech, noise, telephony, regional, domain and code-switch corpora: ingest only after a per-source legal and speaker audit.

### Data rules

1. Preserve official train splits. Use only verified speaker IDs for speaker-disjoint DEV and TEST.
2. Keep TEST sealed. Never use a test transcript to train, select, calibrate teachers, tune prompts, thresholds or normalization.
3. Deduplicate exact audio hashes and near-duplicates across every source before splitting.
4. Store audio hash, dataset ID, immutable revision, source file/row, source licence, transcript kind, language, script, speaker HMAC, domain, region (where permitted) and preprocessing version for each recording.
5. Balance language, dialect, district, speaker, domain and recording channel. Do not let abundant Hindi or clean read speech dominate low-resource languages or spontaneous speech.
6. Use transcript verification, model disagreement and acoustic confidence to create a human review queue. Never turn noisy audio into "ground truth" by simply taking a teacher majority vote.
7. Treat mined, synthetic and TTS data as separately tagged. Keep natural speech as the anchor and evaluate gains on naturally collected speaker-disjoint data.
8. Review dataset and model licenses before using a model's output as pseudo-labels or distributing derived weights.

## 4. Build a benchmark that can actually prove a win

### Benchmark tracks

| Track | Required conditions | Primary metrics |
|---|---|---|
| Controlled read speech | FLEURS, Common Voice and permitted read datasets | micro/macro WER, CER and language-wise scores |
| Natural conversational speech | IndicVoices / verified Nirantar evaluation portions | multi-reference OIWER plus strict WER/CER |
| Code-switching | Hindi-English, Tamil-English and other naturally mixed utterances | language-span accuracy, native/mixed/romanized mode quality, named entities and code-switch boundary errors |
| Dialects and regional diversity | rural/urban, district, accent and dialect strata | speaker-cluster macro score and worst-slice error |
| Noisy and telephony | real channel degradation, phone-band audio, background noise, clipping and reverberation | WER/CER by SNR/channel; hallucinated insertion rate |
| Long-form and multi-speaker | long recordings, overlaps and turn changes | transcript quality, diarization/turn-attribution error and omission rate |
| Streaming | incremental input and constrained CPU | first-partial latency, final latency, RTF, partial revision stability |
| General multilingual | supported FLEURS/MLS/Common Voice intersections | language coverage, per-language WER/CER and RTF |

### Metric and scoring rules

- Report OIWER only where the benchmark provides verified multi-reference spelling/transliteration variants. Always report strict single-reference WER/CER alongside it.
- Report both micro and macro averages. Macro-language average stops high-volume languages from hiding poor low-resource performance.
- Score native-script, mixed-script and romanized output separately. Never compare different scripts as though they were identical normalization choices.
- Report insertion/deletion/substitution counts, hallucinations on silence/non-speech, language-ID confusion, code-switch boundary errors and named-entity accuracy.
- Use speaker-cluster bootstrap confidence intervals. Clip bootstrap is permitted only when speaker IDs are genuinely unavailable, and must be labelled weaker.
- Use exact identical recordings, audio hashes, language metadata, preprocessing, decoding budgets and transcript references for every pairwise comparison.
- Pin every model checkpoint and processor to immutable revisions. For APIs, record provider, endpoint/model version, date, parameters and price.
- Publish the full per-language table, not only one average.

## 5. Explicit win conditions

These are proposed SOVEREIGN release gates, not existing results:

1. **Independent quality lead:** on a locked, speaker-disjoint multi-domain test, achieve at least 10% relative improvement in macro OIWER versus the strongest reproducible permitted baseline over the declared 22-language coverage, with paired confidence intervals supporting the gain.
2. **Breadth:** beat the strongest matched baseline on at least 18 of 22 languages; publish the remaining languages as explicit gaps instead of hiding them in a macro score.
3. **Worst-language protection:** no language may regress by more than 1.0 absolute OIWER point versus its strongest baseline without a documented mitigation and a deliberate product trade-off.
4. **Natural speech:** show improvement separately on extempore/conversational speech, not only on read speech.
5. **Code-switch quality:** show measurable improvement on a curated, multi-reference code-switch test and retain native-script fidelity.
6. **Efficiency frontier:** publish the quality/latency/size Pareto frontier. At least one variant must be suitable for local CPU/edge use; the high-accuracy model must disclose hardware requirements.
7. **Reproducibility:** repeat with at least three independent training seeds, freeze the model and decoder before final TEST access, and release scripts, revision hashes, score outputs and licence inventory.

A model need not dominate every other model on every possible recording. The SOVEREIGN family must instead be the strongest end-to-end choice across the declared Indian-language workload and offer clearly measured high-accuracy, streaming and edge profiles.

## 6. Architecture hypotheses — test, do not assume

The old compact CTC-only Tamil student is no longer the main architecture target. Keep it as a small-model/ablation candidate.

Candidate architecture families:
- Hybrid CTC + RNNT/TDT multilingual Conformer/FastConformer, with a CTC path for efficient decoding/distillation and a transducer path for streaming.
- Encoder-decoder FastConformer + Transformer with one shared multilingual script-capable tokenizer and task/language control tokens; Indic-Transcribe demonstrates why decoder/output design is central for code-switching and script control.
- Shared acoustic encoder plus small language/script/domain adapters or conditional experts, where controlled ablations show real gains.
- Optional external LM/rescoring with a strict hallucination and domain-factuality audit.

First benchmark frozen pretrained candidates. Then choose the best legally usable warm-start. Only then decide whether to continue it, distil it or train a new SOVEREIGN backbone. Do not train a 1B+ model from scratch just to have an original architecture name.

## 7. Updated execution order

### Stage A — competitive baseline sweep
1. Run the implemented Common Voice 28 four-language read-speech baseline on an internal speaker-HMAC DEV split derived only from publisher TRAIN; keep the internal held-out TEST untouched. Use identical clips for every compatible model.
2. Compare pinned Pravega beam/greedy, SraVaani INT8 only where supported, and OmniASR CTC-300M v2. The runner reports partial coverage; SraVaani is not a four-language system.
3. Add Indic-Transcribe Core/Flex, IndicConformer-600M and official SraVaani only after the account holder reviews current access gates and exact licence terms.
4. Add other public challengers, including Qwen3-ASR for Hindi only on the supported-language intersection, plus Whisper/BuzzASR and authorised commercial systems.
5. Expand the controlled read-speech comparison across all 22 scheduled languages as lawful data and compatible systems become available; create separate natural/conversational and code-switch tracks rather than extrapolating from Common Voice.
6. Record immutable model/data revisions, licence status, audio hashes, text normalisation, hardware, output mode, latency and per-language results.

### Stage B — data access and mixture
5. Account holder reviews and accepts IndicVoices current dataset terms. Do not accept the gate on the user's behalf.
6. Inspect exact dataset schema, speaker-ID semantics and full audio mapping; create a speaker-safe canonical manifest.
7. Obtain clear rights for Nirantar before using any of its audio; retain its documented speaker IDs and episode manifests for planning.
8. Build a language/domain balanced training subset and a separately locked final test set.

### Stage C — teacher and student development
9. Calibrate teacher reliability on DEV only, per language, domain and channel.
10. Generate candidate transcripts on TRAIN, cross-check with multiple recognizers, human-review uncertain cases, and retain only accepted training targets.
11. Compare three model-development paths: fine-tune the best legally usable multilingual checkpoint; train a compact student by sequence distillation; and build a hybrid CTC+RNNT/TDT architecture. Use matched budgets/seeds.
12. Run supervised-only, sequence-distilled, confidence-weighted and domain-balanced ablations.

### Stage D — release engineering
13. Freeze decoding, text normalization and adapters before TEST. Run independent test exactly once per release candidate.
14. Export high-accuracy, streaming and edge variants only where a real Pareto advantage is measured.
15. Release model cards, attribution, licences, evaluation data lineage, reproducible commands and failure analysis.

## 8. What changes in the existing project immediately

- Keep the Common Voice 28 Tamil intake as a controlled smoke track, and add the four-language Common Voice 28 pipeline in `docs/SOVEREIGN_FOUR_LANGUAGE_BASELINE_PROTOCOL_2026-12-29.md`. Its stager reads publisher TRAIN only and keeps the internal held-out TEST sealed.
- The integrated first sweep includes Pravega beam/greedy, SraVaani INT8 on its actual two-language overlap, and pinned OmniASR CTC-300M v2. CI validates software safeguards only; no actual Common Voice corpus benchmark has yet been run.
- Do not launch a long Tamil-only student training run yet. Controlled read-speech is not the main foundation for the conversational frontier goal.
- Prioritise IndicVoices as the first large-scale data track after rights and schema review.
- Add Indic-Transcribe Core/Flex as the most important new challenger; its model card says it is ready for commercial use, but its separate Indic Open Model License imposes attribution, share-alike, hosted-service permission and scale conditions. It is a benchmark target until the full licence is reviewed, not an assumed permissive base.
- The existing generic `AutoModelForCTC` trainer remains a compatibility baseline only. It is not a complete route to the best model because the strongest candidates are hybrid CTC/RNNT or encoder-decoder systems.
- Keep PR #4 unmerged, `main` unchanged, and all experiments on isolated branches until the competitive baseline, licensing and independent evaluation gates are satisfied.

## 9. References checked on 29 December 2026

- Indic-Transcribe family and architecture: https://ai4bharat.iitm.ac.in/static-blogs/bodhan-asr/bodhan-asr.html
- Indic-Transcribe Core model card and Voice of India results: https://huggingface.co/bodhan-ai/indic-transcribe-core
- Indic Open Model License: https://github.com/Bodhan-AI/bodhan-model-info/blob/main/licenses/indic-open-model-license/v1/Indic_Open_Model_License.md
- IndicVoices current dataset card: https://huggingface.co/datasets/ai4bharat/IndicVoices
- Nirantar corpus, speaker metadata and episodes: https://github.com/AI4Bharat/Nirantar
- Independent speaker-disjoint IndicVoices model study (AACL 2026): https://aclanthology.org/2026.aacl-srw.38/
- Spashta Audio-Bench (Interspeech 2026): https://www.isca-archive.org/interspeech_2026/dutta26_interspeech.pdf
- Qwen3-ASR model and supported languages: https://github.com/QwenLM/Qwen3-ASR
- Meta Omnilingual ASR: https://ai.meta.com/research/publications/omnilingual-asr-open-source-speech-recognition-for-1600-languages/
- BuzzASR, 102 language-specific models: https://arxiv.org/abs/2609.09554
- Open ASR Leaderboard: https://huggingface.co/datasets/hf-audio/open-asr-leaderboard

**North-star decision:** SOVEREIGN is now an Indian multilingual, real-world speech frontier programme first — not a Tamil-only CTC project. We will earn the word "best" with direct, fair, speaker-disjoint, multi-domain results, then extend the strongest verified system to broader multilingual speech.


## 10. First empirical four-language development screen — 29 December 2026

The first completed same-audio FLEURS validation screen is GitHub Actions run [52466906772](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52466906772). It used the pinned FLEURS validation revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, 30 recordings per language (120 total), and pinned Pravega, SraVaani INT8 and OmniASR CTC-300M v2 checkpoints.

| Model | Assamese WER | Bengali WER | Hindi WER | Odia WER | Macro WER |
|---|---:|---:|---:|---:|---:|
| Pravega beam+LM | 21.79% | 21.50% | 15.93% | 23.79% | **20.75%** |
| OmniASR CTC-300M v2 | 44.51% | 40.50% | 28.39% | 58.92% | 43.08% |
| SraVaani INT8 | unsupported | 23.83% | 16.88% | unsupported | not reported |

Pravega's micro-WER was 20.59%, micro-CER 6.73%, macro-CER 6.81%, and mean CPU RTF about 0.112. SraVaani was 1.64 absolute WER points worse than Pravega on the same Bengali/Hindi subset; its paired sentence-group interval crossed zero (−3.99 to +0.64 points for Pravega minus SraVaani). OmniASR was 22.33 WER points worse in four-language macro score; its paired sentence-group interval was −25.48 to −19.52 points.

**Decision for this screen:** Pravega beam+LM is the best measured model on this small FLEURS validation sample. SraVaani remains a partial-coverage teacher/efficiency comparator. OmniASR remains a broad-coverage baseline, but this particular checkpoint/inference configuration is not currently competitive for accuracy on these four languages. This does not establish universal ranking or generalisation to natural conversational speech.

### Next general multilingual challenger

The next implementation adds `openai/whisper-large-v3-turbo` at pinned revision `41f01f3fe87f28c78e2fbf8b568835947dd65ed9` (MIT). Upstream Whisper tokenizer support includes Assamese, Bengali and Hindi but not Odia/Oriya. It will therefore be evaluated on the same 90 clips in those three languages, with explicit language prompts and partial-coverage reporting. No Odia score or four-language macro will be fabricated. The model is approximately 809M parameters and is a useful speed/quality challenger, not yet an assumed improvement.

FLEURS does not provide reliable speaker IDs in this project representation. Its uncertainty uses sentence-group bootstrap, not speaker-cluster bootstrap. This is read-speech development evidence only; the speaker-safe Common Voice internal split and future natural-speech benchmark remain necessary before a SOVEREIGN release-quality claim.


### Next Indic-specific challenger: Vakya / Hima-ASR

A new pinned ASR-only adapter has been implemented for `ashishkblink/vakya-asr` (`3841cd6e8b38a7f1866a4be6bb5e5baa6ccbf2e0)). Its card lists Assamese, Bengali, Hindi and Odia, and a compact 0.46B architecture built from a Qwen3-ASR audio encoder, projector and Gemma 3 270M text decoder. It reports a publisher self-evaluation of 12.7% average WER on 12-language FLEURS TEST; this is not SOVEREIGN evidence and must not be directly compared with our validation scores.

This is a more directly aligned Indic challenger than the general global ASR systems. However, the text decoder is a Gemma derivative. The repository is labelled `apache-2.0-and-gemma`, and use is subject to Google Gemma Terms, including prohibited-use restrictions. The SOVEREIGN adapter is implemented with a hard explicit opt-in and is excluded from automatic workflows/default model runs until the account holder reviews the model NOTICE and Gemma Terms. No Vakya weights have been downloaded or evaluated by this project yet.

After legal review, compare it with Pravega on exactly the same Assamese/Bengali/Hindi/Odia FLEURS validation clips, then on the speaker-safe Common Voice internal DEV split and a licensed natural-speech benchmark. Report per-language metrics and paired sentence-group/speaker-cluster intervals at the correct level; do not reuse the publisher's 12.7% TEST claim as a development score.

## Current frontier update — Gemini 3.5 Transcribe and Whisper Turbo screen (29 December 2026)

The current commercial batch-ASR comparator is Google's `gemini-3.5-transcribe`, GA since October 2026. Its synchronous prerecorded-audio endpoint uses GenerateContent; its separate Live model is for streaming. Google documents 85+ languages, VERBATIM and SMART modes, optional word-level timestamps, custom vocabulary and diarization. File processing is limited to 15 minutes, which is sufficient for the FLEURS pilot. It is a hosted proprietary API, not downloadable open weights or an offline CPU deployment candidate.

The language table lists all four SOVEREIGN pilot languages: Assamese `as-IN`, Bengali (India) `bn-IN` and Oriya/Odia `or-IN` are experimental; Hindi `hi-IN` is supported. Language-list coverage must not be confused with verified accuracy. The comparison uses VERBATIM mode with explicit language hints so smart rewriting does not contaminate WER/CER. See `docs/SOVEREIGN_GEMINI_35_TRANSCRIBE_COMPARISON_PROTOCOL_2026-12-29.md`. Gemini Transcribe 1 is retained only as a previous-generation secondary comparator.

An external API call requires explicit `--allow-gemini-api` and either `GOOGLE_API_KEY`/`GEMINI_API_KEY` for testing or `GOOGLE_CLOUD_PROJECT` plus Application Default Credentials. The runner supports both. The exact 120-clip sample contains 23.925 audio minutes; at Google's current blended rate the pilot is estimated at about US$0.122, not a provider quote. It is excluded from default CI; a separate GitHub Actions job is manual, default-off, and requires the `GOOGLE_API_KEY` repository secret before any audio is sent. Do not use its outputs for SOVEREIGN training or distillation without a separate terms and data-rights review.






## Expanded SraVaani third-party INT8 replication (29 December 2026)

The 100-clip/language matched comparison [run 52519216815](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52519216815) confirms that the public *third-party Sherpa INT8 conversion* is not our accuracy model. On the 200 shared Bengali/Hindi clips, it scored 21.59% shared macro WER against Pravega beam+LM's 17.71%; Pravega's paired improvement is 3.88 pp (95% sentence-group bootstrap CI [-6.03, -1.93]). SraVaani is faster (mean RTF 0.117 vs 0.249) but its shared micro-CER is 13.23% vs 6.47%. This is a matched, 100-clip/language development replication—not speaker-disjoint—and it evaluates only the third-party conversion, not the official checkpoint.

**Decision:** remove this conversion from accuracy-oriented routing. Keep it as a speed-only comparator. Do not transfer the conclusion to the official gated SraVaani 1.5 FP16/TorchScript or official INT8 ONNX distribution; those remain untested. Full details: [100-clip replication report](SOVEREIGN_SRAVAANI_INT8_100_CLIP_REPLICATION_2026-12-29.md).



## Strict multi-speaker conversational result changes the head preference (29 December 2026)

The authoritative Humyn two-speaker recording-balanced run [52527909740](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527909740) has completed. It contains 20 segments/language from two source recordings each in Assamese, Bengali and Hindi. The release has no Odia rows and only one publisher `train` split, so this is a three-language diagnostic evaluation—not a speaker-disjoint or publisher-held-out test.

| System | 3-language macro WER | Macro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|
| Pravega beam+LM | 37.34% | 30.07% | 0.180 | 0.997 s |
| IndicConformer INT8 CTC | 37.04% | **29.69%** | **0.110** | **0.677 s** |
| IndicConformer INT8 RNNT | **35.96%** | 30.10% | 0.129 | 0.746 s |

Recording-cluster paired bootstrap (5,000 replicates) versus Pravega:
- CTC macro-WER improvement +0.30 pp, 95% CI [-0.70, +1.79] pp.
- RNNT macro-WER improvement +1.38 pp, 95% CI [+0.07, +3.35] pp.

The RNNT interval is just above zero, but only two recording clusters per language make it extremely coarse. This is a promising diagnostic signal, not a production-level significance claim. CTC is fastest and best CER; RNNT is the quality-first WER point estimate. **Keep both heads** as distinct CPU choices; do not implement automatic language routing from this small sample. Full per-language metrics and recording-cluster diagnostics are in [the Humyn results report](SOVEREIGN_HUMYN_MULTISPEAKER_NATURAL_RESULTS_2026-12-29.md).

## Smaller 120M IndicConformer per-language CPU challenger discovered

The public `sulabhkatiyar/indicconformer-120m-onnx` repository contains CTC-only ONNX exports of AI4Bharat's per-language IndicConformer models: approximately 120M parameters and 470MB per language, with Assamese, Bengali, Hindi and Odia among 12 supported languages. Its model card specifies NeMo-compatible mel preprocessing, native-script BPE CTC output and CC BY 4.0 attribution. This may offer a smaller per-language offline footprint than the shared 600M model, but it is **not yet integrated or benchmarked**. The exact model repository revision is pinned in the registry. Next: implement lazy one-language-at-a-time CPU loading and compare it on the same audio hashes, measuring peak RAM, model size, cold-start, RTF and WER before any release choice.

## Natural conversational speech screen — evidence now favours IndicConformer CTC (29 December 2026)

The first natural-speech pilot is complete: [eQOURSE CPU run 52521591730](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52521591730). It covered 41 segments across Assamese (9), Bengali (11), Hindi (12) and Odia (9), drawn from **only one recording per language**. There is no declared train/DEV/TEST split. Therefore this is descriptive evidence only—not 41 independent speakers, not a speaker-disjoint result, and not a confidence-interval benchmark.

| System | Macro WER | Macro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|
| Pravega beam+LM | 63.44% | 51.98% | 0.253 | 1.151 s |
| IndicConformer INT8 CTC | **55.80%** | **40.52%** | 0.154 | 0.762 s |
| IndicConformer INT8 RNNT | 56.67% | 42.98% | 0.218 | 0.999 s |
| SraVaani 1.5 community Q8 GGUF | 69.75% | 64.90% | 0.113 | 0.524 s |

This confirms the direction of the read-speech CPU result: IndicConformer CTC is the strongest aggregate point estimate among the tested CPU paths on this tiny conversational sample, while the Q8 GGUF SraVaani export is fastest but substantially worse in WER/CER. CTC is also materially faster than Pravega beam+LM here. Bengali and Hindi remain very difficult for all systems, and Odia remains a weakness for the CTC/RNNT heads. Do not promote a default on this sample; the one-recording-per-language design is too clustered.

**Decision:** keep IndicConformer CTC as the first natural-speech candidate to scale; keep RNNT separate for Bengali/Hindi exploration; remove SraVaani Q8 from any accuracy-oriented routing. Next gate: the multi-speaker IndicContextEval pilot and at least one additional conversational source. Full methods and exact language numbers: [natural-speech pilot report](SOVEREIGN_NATURAL_CONVERSATIONAL_SPEECH_PILOT_2026-12-29.md).

### The open Indic frontier is already ahead of Gemini in publisher-reported evaluations

A December 2026 Project Vaani/IISc evaluation reports that **SraVaani 1.5 (open, ~458M parameters, MIT)** averaged **20.1% WER across 18 Indian languages**, compared with **35.7% for Gemini 3.5 Transcribe** on the same nine public/research test sets. The same publisher table reports lower SraVaani WER than Gemini in all four SOVEREIGN pilot languages:

| Language | SraVaani 1.5 | Gemini 3.5 Transcribe | Publisher-reported difference |
|---|---:|---:|---:|
| Assamese | 13.70% | 20.90% | 7.20 pp |
| Bengali | 14.49% | 17.09% | 2.60 pp |
| Hindi | 11.73% | 12.14% | 0.41 pp |
| Odia | 22.33% | 28.74% | 6.41 pp |

These are **publisher-reported cross-dataset averages**, not SOVEREIGN results. The official SraVaani model card also reports 67 languages/dialects, 22 scheduled Indian languages, CPU/mobile deployment, an FP16 TorchScript export (~940 MB) and an official INT8 ONNX export (~590 MB). Its HF repository is gated for an information-sharing agreement; no official SraVaani 1.5 weights have been accessed by this project.

**Important discrepancy to resolve:** our 30-clip SOVEREIGN FLEURS validation pilot used the *third-party* eight-language Sherpa-ONNX INT8 conversion, not the official checkpoint. That conversion scored 23.83% Bengali and 16.88% Hindi WER, worse than Pravega on the same small validation clips. The official model card reports 14.49% Bengali and 11.73% Hindi averaged over its evaluation sets, including FLEURS test. The sample split, test-set mixture, normalisation and third-party conversion are not identical, so neither result invalidates the other. We must evaluate the official checkpoint and official INT8 ONNX export on the exact same audio hashes before deciding which version to use.

**Decision:** elevate official SraVaani 1.5 to the top external Indic teacher/challenger. It is a more meaningful open-model frontier reference than treating Gemini as an assumed leader. Keep the third-party INT8 result separate. The account holder must review the current HF access gate before official weights are downloaded.

A second open challenger worth tracking is the community **Qwen3-ASR Indic 22-language LoRA** (Apache-2.0 metadata): a 19 MB rank-16 adapter over Qwen3-ASR 1.7B, with publisher-reported 40-clip/language scores on 22 Indic languages. It is an interim checkpoint (step 60,000/142,137), not yet reproducible in this project, and requires a 1.7B base model—so it is not presently a normal 8 GB CPU deployment. The model page also reports a PEFT configuration warning. Treat it as a research challenger, not a release candidate.

The completed Whisper large-v3-turbo FLEURS DEV screen (30 clips each for Assamese, Bengali and Hindi) produced 126.74%, 90.50% and 34.54% WER respectively; it does not support Odia. This unexpectedly poor result is not a general judgement on Whisper. The old metrics artifact did not retain transcript text, so prompt/tokenizer/output diagnostics remain open. The runner now retains reference and hypothesis text (without source audio) in its metrics JSONL to enable diagnosis on a repeat run. Do not promote this Whisper checkpoint as a teacher until the failure is understood.

### Gemini execution attempt (29 December 2026)

The one-time opt-in GitHub Actions attempt [52518138479](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52518138479) stopped at credential preflight: the repository had neither `GOOGLE_API_KEY` nor `GEMINI_API_KEY` configured and no project/ADC environment was available. The check ran before dataset loading; no audio was sent to Google and no charge was incurred. The manual job and local API-key/ADC adapter remain ready for a configured credential.

### Larger matched SraVaani INT8 replication launched (29 December 2026)

A separate CPU-only workflow [run 52519216815](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52519216815) has been launched with 100 deterministic FLEURS validation clips per language, comparing Pravega beam+LM with the existing third-party SraVaani 1.5 Sherpa-ONNX INT8 conversion. It uses 5,000 paired sentence-group bootstrap replicates and retains transcript audit text but no source audio. This is intended to test whether the earlier 30-clip Bengali/Hindi result is stable and to quantify the same conversion's performance more precisely. It does not evaluate the official gated SraVaani checkpoint, and does not change the fact that the official model's publisher claims remain unverified by SOVEREIGN.

## CPU frontier result — IndicConformer 600M INT8 heads (29 December 2026)

A public MIT-tagged INT8 ONNX export of AI4Bharat IndicConformer-600M was evaluated on the exact same pinned FLEURS validation sample as Pravega: 30 clips each in Assamese, Bengali, Hindi and Odia (120 clips). The export used CPUExecutionProvider; only its encoder is dynamically INT8, while decoder heads remain FP32.

| Model/head | Macro WER | Macro CER | Mean CPU RTF | p50 latency |
|---|---:|---:|---:|---:|
| Pravega beam+LM | 20.75% | 6.81% | 0.232 | 2.66 s |
| IndicConformer INT8 CTC | 19.53% | 6.78% | 0.081 | 0.93 s |
| IndicConformer INT8 RNNT | 18.54% | 6.87% | 0.121 | 1.37 s |

Paired sentence-group bootstrap macro-WER improvement (Pravega minus candidate):
- CTC: +1.22 points, 95% CI [-0.99, +3.16].
- RNNT: +2.21 points, 95% CI [-0.25, +4.33].

Both intervals include zero; these are promising point estimates, not statistically decisive wins. CTC is fastest and slightly improves CER, but Odia WER is 25.84% (worse than Pravega's 23.79%). RNNT reaches 21.56% Odia WER and has lower overall point WER, but macro CER is slightly worse. Preserve these as separate CPU alternatives and continue per-language routing research; do not declare either a universal winner.

Evidence artifact/run: [52516353699](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52516353699); a second rebased validation run [52515351774](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52515351774) showed the same broad pattern. This is FLEURS read-speech DEV evidence, not speaker-disjoint conversational evidence.

## Compact CPU deployment candidate — SraVaani 1.5 GGUF Q8_0 (29 December 2026)

A public community GGUF Q8_0 conversion of SraVaani 1.5 was evaluated on the same 120 FLEURS validation clips as Pravega (30 each Assamese/Bengali/Hindi/Odia). The file is approximately 540 MB, with a pinned SHA-256 recorded in the registry. The C++ runtime was pinned to `transcribe.cpp` commit `fcdf11ce393741db1bf7a84c9d3b6d74c6684866`, version 0.6.0, CPU only, four threads.

| Model | Macro WER | Macro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|
| Pravega beam+LM | 20.75% | 6.81% | 0.2420 | 2.78 s |
| SraVaani 1.5 GGUF Q8_0 | 20.72% | 10.76% | 0.1131 | 1.28 s |

The GGUF macro-WER point estimate is essentially tied with Pravega; paired sentence-group bootstrap improvement is +0.03 pp, 95% CI [-1.64,+1.83] pp. It is about 2.14× faster by mean RTF and 2.18× faster by median latency, but macro CER is 3.96 points worse, with higher CER on every target language. Per-language WER: Assamese 23.81%, Bengali 19.31%, Hindi 16.72%, Odia 23.05%. This is a useful 540 MB latency-first CPU candidate, not an accuracy winner. The community conversion also omits punctuation/capitalization and documents caveats for long audio, Urdu and Kashmiri.

Evidence: [run 52518861536](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52518861536); [full report](docs/SOVEREIGN_SRAVAANI15_GGUF_Q8_CPU_RESULTS_2026-12-29.md). This artifact is a community conversion, distinct from the gated official TorchScript/ONNX SraVaani checkpoint and from the third-party Sherpa INT8 conversion.

## Larger SraVaani INT8 replication and natural conversational pilot (29 December 2026)

### 100-clip-per-language SraVaani Sherpa INT8 replication

The separate 100-clip-per-language validation run [52519216815](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52519216815) compared Pravega beam+LM on all four languages and the third-party `blackorbs/sravaani-1.5-sherpa-onnx` INT8 conversion on its Bengali/Hindi overlap (200 exact matched clips). It used 5,000 paired sentence-group bootstrap replicates.

| Language | Pravega WER | SraVaani Sherpa INT8 WER | Pravega CER | SraVaani CER |
|---|---:|---:|---:|---:|
| Bengali | 18.77% | 23.62% | 5.75% | 10.39% |
| Hindi | 16.64% | 19.56% | 7.70% | 16.41% |

Shared Bengali/Hindi macro-WER was 17.71% for Pravega versus 21.59% for SraVaani Sherpa INT8. Paired improvement (Pravega minus SraVaani) was **-3.88 pp**, 95% CI **[-6.03,-1.93]**: the third-party conversion is significantly worse on this sample, though ~2.13× faster (mean RTF 0.117 vs 0.249). This resolves the earlier 30-clip uncertainty for this specific conversion. Do not generalize to official gated SraVaani 1.5 TorchScript/ONNX weights or the Q8_0 GGUF conversion. Full report: [100-clip replication](docs/SOVEREIGN_SRAVAANI15_SHERPA_INT8_100_CLIP_REPLICATION_2026-12-29.md).

### Natural conversational-speech CPU smoke test

A separate public CC BY 4.0 dataset, `eQOURSE/multilingual-speech`, supplied 41 short conversational segments (9 Assamese, 11 Bengali, 12 Hindi, 9 Odia; 270 seconds total). It contained only **one source recording per language**, no declared train/dev/test split, and no independent speaker/recording test. These are descriptive smoke-test results only—not a representative or speaker-disjoint benchmark.

| System | Macro WER | Macro CER | Mean RTF |
|---|---:|---:|---:|
| Pravega beam+LM | 63.44% | 51.98% | 0.253 |
| IndicConformer INT8 CTC | **55.80%** | **40.52%** | 0.154 |
| IndicConformer INT8 RNNT | 56.67% | 42.98% | 0.218 |
| SraVaani 1.5 GGUF Q8_0 | 69.75% | 64.90% | 0.113 |

IndicConformer CTC is the strongest descriptive overall result on this tiny conversational sample, with RNNT leading WER point estimates in Bengali/Hindi per language and Pravega marginally best in Odia. The Q8_0 conversion is fastest but has the worst WER/CER.

A coarse reference-text heuristic found Latin characters in 13 of 41 segments. On that slice, WER was 92.47% Pravega, 82.01% CTC, 74.90% RNNT, 92.47% Q8_0. This is **not a verified code-switch score**; Latin-script presence does not identify language spans. All results remain very poor in this slice.

**Strategic decision:** promote IndicConformer CTC as the first CPU candidate for expanded natural-speech error analysis, not as the product-wide default. The next high-value dataset investment is consented conversational audio across many independent recordings/speakers, with verified token-level language-switch labels, regional/dialect coverage, noise and disfluencies. Full report: [Natural Indic conversational pilot](docs/SOVEREIGN_NATURAL_INDIC_CONVERSATIONAL_PILOT_2026-12-29.md).

### Natural conversational evaluation — Humyn multi-speaker corpus (three-language scope)

The new recording-clustered pilot uses the pinned CC BY 4.0 dataset `humyn-labs/Indic-High-Fidelity-MultiSpeaker-ASR`. The dataset release actually declares Assamese, Bengali and Hindi; it does not contain usable Odia recordings. The initial four-language attempt [52526282888](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52526282888) correctly stopped before ASR inference rather than inventing an Odia score.

The revised scope is Assamese/Bengali/Hindi only, sampled across multiple source recordings and both local speaker turns per selected recording. The strict sampler requires at least two eligible two-speaker recordings per language, retains at least two clips per selected recording, and uses recording-group bootstrap rather than utterance bootstrap. It is evaluation-only, uses the single publisher train split as diagnostic data, and exports no audio, references, hypotheses or raw speaker labels.

- Preliminary three-language attempt: [52527241826](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527241826), old sampler; do not treat as final if it completes.
- Strict-sampler retry: [52527909740](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527909740), 20 clips per language, 5,000 recording-cluster bootstrap replicates; running at the time of this update.
- Latest full CPU CI [52527763686](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527763686) passed **112 tests**, including the new dataset coverage and two-speaker recording sampler.

This natural-speech track is explicitly separate from the four-language FLEURS/IndicConformer comparisons; it does not add Odia conversational evidence.

## Multi-speaker code-mixed evaluation — RNNT is now the strongest tested CPU candidate for Bengali/Hindi (29 December 2026)

The first IndicContextEval speaker-grouped CPU pilot [run 52524831906](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52524831906) selected 30 Bengali speakers, 30 Hindi speakers and 19 Odia speakers, contributing 228 utterances. It is evaluation-only, with no training or tuning. Selection is balanced by available code-mixing and speech-style strata; uncertainty resamples whole speaker clusters.

| System | Macro WER | Macro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|
| Pravega beam+LM | 18.30% | 5.47% | 0.251 | 2.93 s |
| IndicConformer INT8 CTC | 17.78% | **5.02%** | **0.120** | **1.40 s** |
| **IndicConformer INT8 RNNT** | **17.06%** | 5.11% | 0.172 | 1.99 s |
| SraVaani 1.5 community Q8 GGUF | 24.02% | 17.06% | 0.113 | 1.39 s |

RNNT improves macro WER over Pravega by **1.26 percentage points**, with a paired speaker-cluster 95% interval of **+0.42 to +2.08 points**. It improves WER significantly on both Bengali (30 speakers; +2.38 pp, CI +1.03 to +3.82) and Hindi (30 speakers; +2.00 pp, CI +0.84 to +3.18). Neither CTC's aggregate macro interval [-0.39, +1.37] nor RNNT's Odia interval [-2.43, +1.17] excludes zero; Pravega remains the safer current Odia choice.

**Current product decision:** RNNT is the leading limited CPU candidate for Bengali/Hindi code-mixed conversational/context ASR; retain Pravega beam for Odia and Assamese until we have evidence for those languages. Keep CTC as a lower-latency/lower-CER alternative for explicit selection. Do not switch global defaults yet; validate the preview route on another independent conversational dataset. The community SraVaani Q8 conversion is not an accuracy candidate: the paired speaker-cluster interval for its macro WER difference vs Pravega is [-7.44, -4.00] points, favouring Pravega.

This dataset has no Assamese split, uses language-named evaluation splits, and measures native no-tags references with the documented SOVEREIGN normalizer (not exact Indic NLP parity). SraVaani Q8 uses auto language detection while Pravega/IndicConformer are language-conditioned. This is not a universal or four-language result. See [full speaker-clustered report](SOVEREIGN_INDICCONTEXTEVAL_SPEAKER_CLUSTERED_RESULTS_2026-12-29.md). The runner's stdout formatter had a schema mismatch after writing the full artifact; the formatter is fixed and a same-protocol rerun is in progress.
