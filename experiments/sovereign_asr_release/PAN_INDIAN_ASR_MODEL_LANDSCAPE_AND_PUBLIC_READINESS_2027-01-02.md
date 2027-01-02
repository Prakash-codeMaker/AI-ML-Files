# SOVEREIGN ASR — Pan-Indian model landscape and public-readiness assessment

**Assessment date:** 2 January 2027  
**Working branch:** `sovereign-asr-saaras-challenge-2027-01-02`  
**Decision:** Publish the research/benchmark work with explicit scope and caveats; do **not** yet describe SOVEREIGN as state-of-the-art or as a model that performs across all Indian languages.

## Latest model update — SraVaani 1.5 (December 2026)

The earlier draft discussed SraVaani 1.0. The current Project Vaani flagship is now **SraVaani 1.5**, released in December 2026; use 1.5 as the primary comparator and retain 1.0 only as a historical reference.

The official Project Vaani results page reports:
- 67 supported Indian languages and dialects, including **all 22 scheduled languages** and 45 additional regional languages/dialects, including Bhojpuri, Magadhi, Chhattisgarhi, Awadhi, Tulu and others.
- 458M-parameter FastConformer, approximately 940 MB FP16 model.
- 20.1% average WER across 18 widely spoken languages on nine test sets, compared in the same reported protocol with Saaras V4 (20.9%), SraVaani 1.0 (22.3%), Bodhan AI Core (22.4%), Bodhan AI Flex-CS (27.0%) and Gemini 3.5 Transcribe (35.7%). The authors explicitly caution that differences under one percentage point are within noise.
- The model's detailed table reports Bhojpuri WER **32.20%** on its Vaani test set (2.09 test hours), compared with 33.99% for SraVaani 1.0. This is a published model-card result, not our own evaluation and not the same data as the SOVEREIGN Rural Women ASR v2 test set.
- SraVaani 1.5's Bhojpuri-restricted inference can be invoked with `languages=["bhojpuri"]`; its default code-switch style keeps English words in Latin script.

The official model page is MIT-licensed but access-gated on Hugging Face: the operator must accept the condition to share account information before the weights can be fetched. The inference repository ships custom Python code (`trust_remote_code=True`), so that code must be reviewed before execution. An official ONNX INT8 export (~590 MB) is also listed by Project Vaani. The official SraVaani page currently advertises API access at no charge through **31 January 2027**; this is a time-limited option, not a long-term cost assumption.

Official sources:
- Project Vaani SraVaani 1.5 results and benchmark methodology: https://vaani.iisc.ac.in/models/sravaani-1.5
- SraVaani 1.5 model repository and usage: https://huggingface.co/ARTPARK-IISc/SraVaani-1.5
- Project Vaani model catalogue: https://vaani.iisc.ac.in/models

**Benchmark priority updated:** SraVaani 1.5 is the first open-weight pan-Indian comparator. Indic-Transcribe-core remains a second model candidate. Saaras V4 remains an external commercial reference, subject to explicit cost approval. No ranking from these published aggregates replaces a same-audio test on SOVEREIGN's own held-out data.

## 1. Executive finding

The current SOVEREIGN work is a Bhojpuri evaluation and data-quality pipeline. It is not yet a multilingual model.

The strongest public comparison candidates found in this assessment are:

1. **Indic-Transcribe-core** — strongest published score in the retrieved Voice of India model-card table: 8.7 average OIWER and 13.3 OIWER for Bhojpuri, over the languages shown in that table. This is an orthographically-informed, multi-reference metric, not ordinary single-reference WER.
2. **SraVaani 1.5** — current open-weight flagship, supporting 67 Indian languages and dialects including all 22 scheduled languages. Its official same-protocol comparison reports 20.1% average WER across 18 widely spoken languages; its detailed Bhojpuri table reports 32.20% WER on the Vaani test set.
3. **Saaras V4** — a current commercial/API comparison point with 22 Indian-language support plus English, streaming and multiple transcript formats. Its public materials claim state-of-the-art performance, but the retrieved V4 page does not expose a directly comparable Bhojpuri result.

These scores are from different datasets and scoring protocols. They are useful for selecting baselines, **not** for calculating a numerical gap against SOVEREIGN.

## 2. What SOVEREIGN has actually measured

The 5,000-clip speaker-independent Bhojpuri cohort currently has 507 test clips; 503 were scorable after four annotation-only references were excluded.

| Metric | Existing result |
|---|---:|
| Micro WER | 56.3407% |
| Macro WER | 61.8846% |
| Micro CER | 32.4064% |
| Macro CER | 36.8629% |
| Test duration | 1.1703 hours |
| Test speakers | 30 |

**Critical provenance:** this is an evaluation of the existing `OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx` int8 ONNX checkpoint, not a newly trained SOVEREIGN checkpoint. No SOVEREIGN LoRA weights have been trained and no multilingual SOVEREIGN checkpoint exists in the current evidence. The result is on the Rural Women ASR v2 Bhojpuri test subset.

The 56.34% WER is a clear signal that this current baseline is not ready to be presented as a leading Bhojpuri ASR model. However, it must not be directly subtracted from the published Indic-Transcribe OIWER or SraVaani WER scores: the audio, references, domain and scoring rules differ.

## 2A. Existing SOVEREIGN four-language FLEURS baseline

In addition to Bhojpuri, the project has an existing frozen 200-utterance, parallel-prompt FLEURS test cohort: 50 each in Assamese, Bengali, Gujarati and Hindi. It was evaluated on CPU by IndicConformer-600M, Whisper-small and Whisper-base; the dataset revision and exact sample IDs are recorded in the artifact.

| Model | Assamese micro-WER | Bengali micro-WER | Gujarati micro-WER | Hindi micro-WER | Equal-language average |
|---|---:|---:|---:|---:|---:|
| IndicConformer-600M | 20.07% | 13.32% | 14.93% | 12.84% | **15.13%** |
| Whisper-small | 156.94% | 145.22% | 125.05% | 53.97% | 116.50% |
| Whisper-base | 172.13% | 167.88% | 158.62% | 117.33% | 151.93% |

This is a 200-utterance read-speech subset, not broad population coverage. FLEURS has no stable speaker ID in the used schema, so its intervals use utterance bootstrap. The equal-language average is the mean of the four language-specific micro-WERs; pooled WER across writing systems is only descriptive.

Artifact/run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53246132368

A manual SraVaani 1.5 workflow now compares against the same frozen 200 samples and all three existing baselines: `.github/workflows/sra-vaani-15-fleurs-benchmark.yml`. Its output will be a new independent measurement; it has **not** run yet because SraVaani 1.5 is access-gated.

## 3. Model landscape

| System | Coverage relevant to India | Publicly reported performance found | Access / license notes | Role in our benchmark |
|---|---|---|---|---|
| **Indic-Transcribe-core** (Bodhan AI / AI4Bharat) | 25 languages: 22 constitutionally recognised languages, Bhojpuri, Bhili and English | Voice of India model-card table: 8.7 average OIWER; Bhojpuri 13.3. Saaras V3 is 10.7 / 17.9 and Indic Conformer 17.8 / 30.3 on the same table. | Gated download. Indic Open Model License v1.0 plus the base Canary model's license. The model card says written sign-off is required for hosted API service to others unless an exception applies. | **First model to test** for Bhojpuri and official-language coverage. Always pass `lang="bho"` for Bhojpuri; the card warns language identification can absorb Bhojpuri into Hindi. |
| **SraVaani 1.0** (ARTPARK-IISc / Project Vaani) | 65 Indian languages and dialects, including Bhojpuri, Magadhi, Awadhi, Chhattisgarhi and others. It does not support Urdu or Kashmiri in this release. | Bhojpuri average WER 27.8; RESPIN 20.8; Vaani 34.8. Hindi FLEURS WER 10.9. Standard WER across multiple datasets is shown in the model card. | MIT license; gated Hugging Face access. 430M FastConformer, approx. 900 MB FP16. | **First broad-coverage open model** to test; particularly relevant for dialect coverage. |
| **Saaras V4** (Sarvam AI) | 22 Indian languages plus Indian and Global English; five modes: transcribe, translate, verbatim, transliteration and code-mixed output. | Vendor reports state-of-the-art performance across 22 Indian languages and strong noisy/code-mixed handling. A directly comparable V4 Bhojpuri score was not found; the Voice of India table contains Saaras V3, not V4. | Commercial API; not an open-weight checkpoint in the retrieved documentation. Usage has potential API cost. | **Commercial ceiling / product benchmark**, subject to explicit API-cost approval and comparable test setup. |
| **IndicConformer-600M** (AI4Bharat) | 22 official languages | Voice of India table: 17.8 average OIWER; Bhojpuri 30.3. A 2026 AACL study also found it strongest among eight tested systems on its speaker-disjoint Assamese, Bengali, Hindi and Odia IndicVoices evaluation. | MIT; Hugging Face access gated. | Useful open baseline and historical comparator; AI4Bharat's model card now recommends Indic-Transcribe as the stronger successor. |
| **IndicWhisper** | 12 Indian languages | Vistaar reports the fine-tuned IndicWhisper model had the lowest WER on 39 of 59 language/domain benchmarks, with an average 4.1-point reduction in the reported setting. | Open research model/code; published in 2023. | Historical specialised Whisper comparator; not the sole SOTA reference. |
| **Whisper-small Bhojpuri ONNX** | Bhojpuri in our current pipeline | 56.34% micro-WER on the 503 scorable Rural Women ASR v2 test clips. | Existing checkpoint; exact version recorded in the experiment report. | Existing SOVEREIGN baseline only; not a multilingual result. |

### Important metric distinction

- **WER** counts substitutions, deletions and insertions against a transcript reference.
- **OIWER** is described by the Indic-Transcribe model card as orthographically informed and multi-reference: documented spelling/transliteration variants can be accepted.
- Vaani Benchmark V1.0 has three independent human transcriptions per segment and describes a multi-reference scoring method.
- These metrics should be published in separate columns. Never put the OIWER, standard WER, LLM-WER or CER values into one ranked leaderboard without explaining the scoring protocol.

## 4. Best common evaluation data found

### Vaani Benchmark V1.0

The most promising common evaluation set for a broad Indian-language comparison is the **ARTPARK-IISc/Vaani-Benchmark-V1.0** test split. Its Hub page is gated, so the account must accept the access condition before downloading it.

- Covers 50 Indian languages and regional varieties.
- Includes Bhojpuri: 345 segments, 154 speakers, approximately 0.71 hours.
- Has three independent human transcriptions per segment.
- Dataset card provides the multi-reference scoring procedure and native-script/transcription notation.
- Dataset license shown on the Hub: CC-BY-4.0.

This is a useful common test bed, but it does **not** by itself cover every one of the 22 constitutionally recognised languages. The missing language coverage must be filled with additional licensed tests, not silently treated as zero-shot success.

### Additional complementary data

- **Rural Women ASR v2:** retain the existing 5k Bhojpuri speaker-independent split as a dialect/domain challenge and keep its original strict scoring protocol.
- **RESPIN-S1.0:** useful for nine languages, 38 dialects, and agriculture/finance read-speech; it is complementary, not a substitute for spontaneous/conversational testing.
- **Vistaar:** 59 language/domain benchmark combinations across 12 languages; valuable for diverse domain coverage.
- **IndicVoices:** broad 22-language natural and spontaneous speech corpus; use only documented, held-out and speaker-separated test partitions.

## 5. Recommended benchmark protocol

### Phase A — same-audio Bhojpuri comparison

Freeze the candidate systems and run them on the same reference sets:

1. Existing Whisper-small Bhojpuri ONNX checkpoint.
2. Indic-Transcribe-core, with explicit Bhojpuri language code `bho`.
3. SraVaani 1.0.
4. Saaras V4 API only after cost and data-processing terms are approved.
5. Optionally Whisper large-v3 and IndicConformer-600M as secondary references.

Use both the 345-clip Vaani Bhojpuri test and the existing 503-scorable-clip Rural Women test as separate benchmark tracks. Do not merge the scores across datasets.

### Phase B — pan-Indian coverage

- Evaluate each model only on the languages it actually supports.
- Use Vaani Benchmark's 50-language test set for the overlap.
- Add licensed held-out tests for missing scheduled languages and any claimed regional varieties.
- Label unsupported languages explicitly. Never treat "language ID guessed Hindi" as proof of Bhojpuri support.

### Metrics and controls

For every language and dataset, report:

- Primary: standard WER, with a frozen and published normalisation script.
- Secondary: CER and, where suitable, multi-reference WER/OIWER as separate metrics.
- Per-language macro average and corpus micro average.
- 95% confidence intervals using speaker-cluster bootstrap where speaker IDs exist.
- Real-time factor / throughput, peak RAM or VRAM, model size, hardware, decoding settings and failure rate.
- Accent, district, domain, read/extempore, noise and code-switch slices where the data supports them.

Freeze each model version, prompts, language codes, decoding settings, normalisation and scoring code before opening the final test. Do not use test errors to train, tune or choose checkpoints.

## 6. Public-release decision

### Safe to publish now

- The Bhojpuri baseline and its exact scope.
- The transcript-QA pipeline, reviewer guide, data preparation and reproducible evaluation scripts.
- A model-landscape report that clearly distinguishes published claims from our own measurements.
- The P1 review sample and audio package under the source dataset's stated attribution/license conditions.

### Not safe to claim yet

- "SOVEREIGN is state of the art in Indian speech recognition."
- "SOVEREIGN supports all Indian languages."
- "SOVEREIGN beats Indic-Transcribe, SraVaani or Saaras."
- Any cross-model ranking based only on different published datasets or metrics.

### Gate for a stronger model claim

A language-specific claim (for example, "competitive Bhojpuri ASR") needs same-audio comparison against the strongest supported baselines on at least two suitable held-out Bhojpuri test sources, with confidence intervals and transparent normalisation.

A pan-Indian claim needs measured results for every language named in the claim, strong per-language performance rather than only one pooled score, and documented support for code-mixing, accents and noisy/real-world conditions. Coverage alone is not accuracy.

**Recommended positioning:** publish this phase as an open Bhojpuri ASR baseline, transcript-quality and reproducible benchmark project. Treat a pan-Indian SOVEREIGN model as the next research milestone, not an already achieved result.

## 7. Sources reviewed

1. Indic-Transcribe-core model card and Voice of India OIWER table: https://huggingface.co/bodhan-ai/indic-transcribe-core
2. SraVaani 1.0 official model page and per-language WER tables: https://vaani.iisc.ac.in/models/sravaani
3. SraVaani 1.0 model card: https://huggingface.co/ARTPARK-IISc/SraVaani-1.0
4. Vaani Benchmark V1.0 dataset card: https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Benchmark-V1.0
5. Saaras V4 announcement: https://azure-staging.sarvam.ai/blogs/introducing-saaras-v4
6. Saaras API documentation: https://docs.sarvam.ai/api/api-guides-tutorials/models/saaras
7. Vistaar paper: https://arxiv.org/abs/2305.15386
8. 2026 AACL comparative ASR study: https://aclanthology.org/2026.aacl-srw.38/
9. RESPIN corpus: https://spiredatasets.ee.iisc.ac.in/respincorpus
10. IndicVoices dataset description: https://github.com/AI4Bharat/IndicVoices
