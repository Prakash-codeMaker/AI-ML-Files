# SOVEREIGN — alternate-method competitive evidence audit

**Research date:** 2 January 2027  
**Repository:** Prakash-codeMaker/AI-ML-Files  
**Branch:** sovereign-tinyasr-student-distill-2026-12-30  
**Purpose:** Add current external evidence and a no-new-compute decision path to the first-principles strategy memo. This is not a model promotion or a claim of benchmark leadership.

## 1. Why this is a different method

The current GitHub Actions run, [SOVEREIGN vs Pravega on FLEURS held-out TEST](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53276335405), has completed setup, contract tests, native build and model downloads, but its full inference step is still in progress. There is no report artifact or score yet. It must not be treated as a pass or a loss.

Hugging Face Jobs offers a separate compute route, but Jobs are billed by the minute and the basic CPU tier is listed at $0.01/hour; the Jobs API also requires a positive credit balance. No paid compute was started. This audit instead uses (a) the published AACL-IJCNLP 2026 paper and its public reproducibility repository, (b) current model-card and publisher evidence, and (c) SOVEREIGN's already completed, separately reported experiments.

## 2. External evidence that changes the teacher ranking

### 2.1 SraVaani 1.5 — strongest broad-coverage candidate

Project Vaani's December 2026 model page describes SraVaani 1.5 as a roughly 458M-parameter FastConformer with hybrid CTC and RNN-T/TDT decoding. It reports coverage of 67 Indian languages and dialects, including all 22 scheduled languages, automatic language identification without a language tag, mixed Indian-language/English transcription, and CPU/mobile deployment paths including ONNX.

The publisher's December 2026 comparison reports 20.1% average WER across 18 widely spoken languages and nine test sets, versus 20.9% for Saaras v4, 22.3% for SraVaani 1.0, 22.4% for Bodhan AI Core, and 35.7% for Gemini 3.5 Transcribe. The page explicitly says differences under one WER point are within noise. SraVaani 1.5 had the lowest WER among the six evaluated systems on Assamese, Bengali, Kannada, Konkani, Maithili, Manipuri and Tamil.

**Interpretation:** this is an excellent first teacher to benchmark for language coverage, code-switching and deployability. The 20.1% result is a publisher-reported average on its own nine-set suite; it is not directly comparable to SOVEREIGN's 90-clip FLEURS result or the AACL IndicVoices paper below.

**Training-data reporting caution:** the page's headline describes about 39,000 hours of transcribed training speech, while its staged training description separately lists about 31,000 hours of untranscribed Vaani speech for self-supervised pretraining and about 2,000 hours of transcribed Vaani audio plus other open Indian-speech datasets for supervised fine-tuning. Do not paraphrase this as "39,000 hours of human-transcribed speech" without clarification from the authors.

The Hugging Face repository is currently marked gated in live Hub metadata, despite the publisher describing the model as free and open. The account holder must review and accept the Hub access conditions before a private benchmark workflow can download it.

Sources:
- https://vaani.iisc.ac.in/models/sravaani-1.5
- https://huggingface.co/ARTPARK-IISc/SraVaani-1.5

### 2.2 IndicConformer-600M — strongest published four-language in-domain reference

The November 2026 AACL-IJCNLP Student Research Workshop paper by Mahapatra and Jana evaluates eight ASR systems using a speaker-disjoint subset of IndicVoices across Assamese, Bengali, Hindi and Odia. The held-out test contains 4,041 utterances, around two hours per language. IndicConformer-600M is a 600M-parameter Indian-language Conformer with CTC and RNN-T decoding.

The paper reports these released-checkpoint CTC results:

| Language | WER | CER |
|---|---:|---:|
| Assamese | 13.9% | 4.5% |
| Bengali | 11.6% | 4.7% |
| Hindi | 19.7% | 8.9% |
| Odia | 21.6% | 6.3% |
| **Unweighted four-language macro** | **16.7%** | **6.1%** |

The paper calls IndicConformer an **in-domain reference**, not a ranked baseline. Its training corpora are not stated in the model card or code repository, so the authors say possible overlap between its pretraining data and their IndicVoices test set cannot be ruled out. The result is therefore a high-value accuracy reference, not clean proof that it generalizes to unseen speakers or data sources.

The paper's seven ranked systems do not include SraVaani. It compares Whisper-Large-v3, SeamlessM4T-v2-Large, MMS-1B-All, Qwen2-Audio-7B-Instruct, Qwen3-ASR-1.7B, Phi-4-Multimodal-Instruct and Voxtral-Mini-3B-2507. Qwen3-ASR-1.7B is reported as comparatively weaker in this four-language setting. Do not describe this paper as a direct SraVaani-versus-IndicConformer comparison.

The authors provide code, logs, predictions, reference transcripts and speaker-disjoint split-ID manifests. They do **not** redistribute the raw IndicVoices audio. Their README states that audio access requires accepting the IndicVoices dataset conditions on Hugging Face; the dataset is CC BY 4.0. This is a reproducible route once the account holder accepts access, but the public repository alone is not enough to run SOVEREIGN on the same audio.

Sources:
- Paper: https://aclanthology.org/2026.aacl-srw.38/
- PDF: https://aclanthology.org/2026.aacl-srw.38.pdf
- Reproduction repository: https://github.com/suman-15/indic-asr-lalm-benchmark
- Dataset: https://huggingface.co/datasets/ai4bharat/IndicVoices
- Model: https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual

### 2.3 Bodhan Indic-Transcribe Core — strong quality reference, license-sensitive

The current model card describes a 1.2B-parameter Canary/FastConformer encoder plus Transformer decoder, 25 Indian languages, native-script output, code-mixing and automatic language identification. Its checkpoint is about 4.6 GB and the Hub repository is gated with a non-standard license.

Bodhan's Voice of India score is reported as 8.7 OIWER using multi-reference, orthographically-informed scoring. This is not strict single-reference WER and must not be placed in the same column as SOVEREIGN's WER/CER. On the separate nine-test-set comparison published by Project Vaani, Bodhan AI Core's average WER is reported as 22.4%, behind SraVaani 1.5's 20.1%.

**Interpretation:** keep Core as a high-accuracy reference candidate, but complete license review before distillation, derivative redistribution, or hosted access. Do not assume that "commercial use" means unrestricted rehosting or unrestricted derivative distribution.

Sources:
- https://huggingface.co/bodhan-ai/indic-transcribe-core
- https://github.com/Bodhan-AI/bodhan-model-info/blob/main/licenses/indic-open-model-license/v1/Indic_Open_Model_License.md

## 3. How the new evidence compares with SOVEREIGN's own results

Keep every row tied to its own split and protocol:

| Evidence set | SOVEREIGN result | Comparator result | What can be concluded |
|---|---|---|---|
| 90-clip FLEURS validation, Assamese/Bengali/Odia | 18.826% macro WER / 4.640% macro CER | Saaras v4: 15.223% / 3.492% | Saaras won on this matched sample; paired intervals favoured Saaras. |
| Same 90-clip FLEURS CPU comparison | 18.826% / 4.640% | Hima Q4: 18.154% / 4.638%; IndicConformer-120M: 18.714% / 4.815% | Small point-estimate differences; paired intervals crossed zero. SOVEREIGN was faster on that runner. |
| 80-clip natural-speech Indic DiarBench pilot, Bengali/Odia | 45.467% / 34.088% | Hima Q4: 41.107% / 25.440% | Serious natural-speech weakness; Hima's CER improvement was statistically supported, while its WER interval narrowly crossed zero. Exploratory pilot only. |
| AACL IndicVoices speaker-disjoint paper | **Not evaluated on the paper's test audio** | IndicConformer-600M: 16.7% macro WER / 6.1% macro CER | An external reference/target, not a head-to-head loss for SOVEREIGN. |

SOVEREIGN's measured speed advantage is real on its own local CPU runner, but it is a different axis from quality. Do not infer consumer-laptop latency from hosted-runner timing, and do not compare a hosted API's response time with a local model as if both ran on the same CPU.

## 4. Revised competitive decisions

| Role | Candidate | Decision |
|---|---|---|
| Fast offline baseline | Existing TinyASR INT4 integration | Keep. Preserve latency and small-footprint advantage; do not relabel it as a newly trained SOVEREIGN model. |
| Broad Indic teacher | SraVaani 1.5 | First priority for direct matched evaluation: language coverage, code-mixing, CPU/mobile/ONNX and strong published cross-set results. |
| Four-language quality reference | IndicConformer-600M | First priority alongside SraVaani for Assamese/Bengali/Hindi/Odia accuracy. Explicitly track unknown pretraining overlap. |
| High-accuracy commercial reference | Bodhan Indic-Transcribe Core | Evaluate only after a human license review and Hub access acceptance. Do not distil or redistribute before terms are resolved. |
| Paid hosted reference | Saaras v4 | Keep the already completed 90-clip result; any new API run needs separate explicit spend approval. |

The teacher bake-off is not a vote between model cards. It is a same-audio experiment with exact revisions, identical reference text and normalisation, per-language WER/CER, speaker/recording-clustered confidence intervals, cold-start and warm latency, peak RSS, and CPU thread limits. Test CTC/RNNT/ONNX paths only where the published checkpoint supports them. Report code-switching, language-ID and native-script behaviour as separate tasks.

## 5. Next benchmark route with no new paid cloud compute

1. Resolve access through the user's own Hugging Face account: accept the IndicVoices dataset conditions and the gated SraVaani / IndicConformer model conditions, then add the resulting HF token to the repository secret store. The existing IndicVoices workflow explicitly fails before data access when HF_TOKEN is absent; the prior failed preflight did not download audio.
2. Run a four-language speaker-disjoint comparison on the same source audio. Prefer the complete 4,041-utterance AACL test split if resource/time limits permit. If starting with a smaller slice, pre-register a speaker-stratified sample and bootstrap by speaker, not utterance.
3. Run SOVEREIGN TinyASR INT4, SraVaani 1.5 (including ONNX/INT8 only if a tested quantized artifact exists), and IndicConformer-600M on that identical manifest. Add Bodhan Core only after license/access checks. Do not use the AACL paper's reported transcripts as a substitute for raw audio.
4. Compare accuracy and edge constraints separately. The winner for a future compact student may be a teacher ensemble or language-specific teacher, not necessarily the single best macro-WER model.
5. Only after a teacher wins on lawful, held-out, natural audio should training begin. Promote a student only when a pinned native runtime beats the TinyASR baseline on the predeclared quality metric without violating the agreed memory, latency, licence and language-coverage budgets.

This method uses public benchmark evidence now, reuses the existing research branch and avoids creating a paid cloud job. It still cannot replace an actual same-audio inference run. That requires the missing dataset/model permissions and an execution environment.

## 6. Defensible public positioning

For now, lead with what the project has demonstrated:

> SOVEREIGN is an offline-first Indic speech toolkit focused on practical CPU deployment, reproducible evaluation and a path toward stronger multilingual models.

Publish the exact FLEURS and natural-speech tables with protocol, sample counts and confidence intervals. State clearly that the current deployable engine is upstream TinyASR INT4. Position the upcoming research as a teacher-evaluated route toward a new SOVEREIGN student.

Do not claim that SOVEREIGN beats SraVaani, IndicConformer-600M, Bodhan Core, Saaras or Gemini. There is no same-audio result supporting those claims. A credible launch should explain that the project is optimising the accuracy/latency/coverage Pareto frontier for Indic speech, not pretending one small test proves universal superiority.

## 7. Current operational status

- Existing FLEURS TEST GitHub run #53276335405: setup and downloads passed; inference step was still in progress at the time of this audit; no artifact or scores were available.
- The previous speaker-disjoint IndicVoices preflight stopped because HF_TOKEN was not configured; no IndicVoices audio was accessed in that failed run.
- Hugging Face account identity check showed a free account, with no visible organisation membership. No HF Jobs compute was started.
- No main-branch change, merge, model promotion or paid API call was made by this audit.



## 8. Execution gate — exact status and safe run configuration

### What the prior attempted run actually did

GitHub Actions run 53274178268 completed its preflight step with failure because the job's HF_TOKEN environment value was empty. Its logs explicitly show:

- HF_TOKEN was empty.
- RUN_SRAVAANI was true.
- RUN_SARVAM was false.
- ALLOW_PAID_APIS was false.
- All model download, dataset preparation and inference steps were skipped.

Therefore, no IndicVoices metadata/audio was accessed by that failed job, no SraVaani weights were downloaded, and no Saaras API transcription was sent. The connected Hugging Face identity check separately returned @PrakashCider with read-repos scope, but that OAuth context is not automatically available as the GitHub Actions repository secret consumed by this workflow.

### Access steps required from the account holder

1. Open the [IndicVoices dataset page](https://huggingface.co/datasets/ai4bharat/IndicVoices) while signed into @PrakashCider and complete the dataset access/conditions step. The dataset is marked gated and CC-BY-4.0.
2. Open [SraVaani 1.5](https://huggingface.co/ARTPARK-IISc/SraVaani-1.5) and complete its access step if the page asks for it. The live Hub metadata marks it gated, although its model metadata carries an MIT license tag.
3. Create a Hugging Face read token from [Hugging Face token settings](https://huggingface.co/settings/tokens). Restrict it to read access for the permitted gated repositories; do not paste the token into chat.
4. In the GitHub repository, open **Settings → Secrets and variables → Actions → New repository secret**. Name it exactly HF_TOKEN and store the token there. This is the secret name the current workflow reads.

### Safe first run

Open the [speaker-disjoint IndicVoices workflow](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/workflows/sovereign-indicvoices-speaker-disjoint-benchmark.yml) and choose **Run workflow** on branch sovereign-tinyasr-student-distill-2026-12-30, with:

- run_benchmark = true
- run_sravaani = true
- run_indicconformer_600m = true
- run_sarvam = false
- allow_paid_apis = false
- speakers_per_language = 64
- clips_per_speaker = 2

The currently committed workflow produces a 512-clip, four-language comparison: 64 speakers × 2 clips × Assamese, Bengali, Hindi and Odia. It compares SOVEREIGN against SraVaani 1.5 and IndicConformer-600M locally on CPU and uses speaker-clustered paired bootstrap intervals. Saaras v4 remains disabled; no paid API calls are made.

### Scope warning: this run is four-language VALID, not the paper's four-language TEST

The original implementation was a 384-clip Assamese/Bengali/Odia pilot. That description is superseded by the four-language implementation committed in Section 9 and the expanded protocol document. The current workflow now includes Hindi through its separate hi-mr-ur TinyASR pack and runs SraVaani 1.5 plus IndicConformer-600M on the same four-language sample.

The expanded 512-clip benchmark still uses publisher VALID, not the AACL paper's 4,041-utterance publisher TEST set. It is a separate speaker-disjoint development evaluation and must not be described as a full reproduction of the paper's test benchmark.

### IndicConformer-600M reference metric interpretation

The public reproduction repository's IndicConformer-600M summary reports **20.02% micro WER** on 4,041 clips (95% CI 19.33–20.80%) and per-language corpus WER of 13.92% Assamese, 11.64% Bengali, 19.70% Hindi and 21.59% Odia. The unweighted mean of those four language-specific corpus WERs is **16.71% macro WER**. Its per-language corpus CER values average **6.14% macro CER**. These are different aggregation schemes; the 16.7% macro result must not be labelled as the micro/overall WER.

Source files:
- https://github.com/suman-15/indic-asr-lalm-benchmark/blob/main/results/finetuned/indicconformer_600m/metrics_summary.json
- https://github.com/suman-15/indic-asr-lalm-benchmark/blob/main/results/finetuned/indicconformer_600m/per_language_summary.csv


## 9. Superseding implementation update — four-language bake-off

The previous Section 8 describes the earlier three-language, 384-clip design. That limitation has now been addressed in code on the same isolated research branch. The superseding protocol is docs/SOVEREIGN_INDICVOICES_SPEAKER_DISJOINT_BENCHMARK_2027-01-02.md.

### What is now implemented

- IndicVoices preparation now includes Assamese, Bengali, Hindi and Odia, and still scans all TRAIN speaker metadata before selecting speaker-disjoint publisher VALID clips.
- Default sample size is 64 speakers per language × 2 clips, yielding 512 clips and 256 speakers.
- SOVEREIGN TinyASR uses separate pinned model packs: gu-bn-pa-si-or-as for Assamese/Bengali/Odia and hi-mr-ur for Hindi. The Hindi pack has a separate verified archive SHA-256; it is not falsely routed through the former pack.
- SraVaani 1.5 is supported through the official local CPU adapter; model revision is resolved to an immutable Hub commit and recorded.
- Official IndicConformer-600M is added through its Hugging Face AutoModel CTC path on CPU. Its model revision is resolved to an immutable Hub commit and recorded.
- Scoring and paired bootstrap remain speaker-HMAC clustered and paired by identical audio SHA-256.
- Contract tests cover four-language configuration, Hindi pack selection, gated-model token preflight, speaker isolation, paired cluster bootstrap and paid Saaras isolation.

The synthetic contract-test workflow completed successfully after the Python changes. This verifies code contracts and syntax, not model inference or accuracy.

### What is still blocked

The actual dataset/model benchmark has **not** run. GitHub Actions run 53274178268 confirmed that HF_TOKEN was empty at preflight, so its data access and inference stages were skipped. The current workflow now checks read access to the requested gated repositories before materializing audio. The account holder must still accept the relevant gated access conditions and add a Hugging Face read token as the GitHub Actions repository secret named HF_TOKEN.

### Exact next run

Use the workflow .github/workflows/sovereign-indicvoices-speaker-disjoint-benchmark.yml on branch sovereign-tinyasr-student-distill-2026-12-30:

- run_benchmark = true
- run_sravaani = true
- run_indicconformer_600m = true
- run_sarvam = false
- allow_paid_apis = false
- speakers_per_language = 64
- clips_per_speaker = 2

The workflow timeout is six hours to accommodate the two local teacher evaluations. Saaras remains disabled. No paid API calls are part of this run.

This is still a publisher VALID development-split study, not the AACL paper's 4,041-utterance TEST reproduction or an independent field benchmark. Its result must be reported separately, per language and with speaker-cluster confidence intervals. Do not claim a model win before the artifact exists.


### Latest integrity fixes and CI result

A second code review found two issues before the real model run: the shared manifest-hash helper still iterated the older three-language FLEURS constant, and the HMAC exclusion had only been applied within each language's TRAIN set despite using a corpus-global HMAC namespace. Both are fixed:

- Manifest hashing now iterates the supplied language keys, so Hindi is included and key ordering is stable.
- Dataset preparation now completes all four TRAIN speaker scans first, forms one global HMAC set, and excludes every TRAIN speaker from every language's VALID selection.
- The inference-side manifest validator independently checks every selected speaker against the global TRAIN HMAC union.
- New synthetic regression tests cover Hindi manifest hashing and a source speaker reused across language configurations.

[GitHub Actions run 53297295530](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53297295530) completed successfully. This is a code-contract result only, not an ASR accuracy result.

The prior failed preflight still shows that the GitHub Actions HF_TOKEN secret was empty at that time. The connector cannot create or inspect repository secret values. The Hugging Face identity endpoint was rate-limited during the latest permission re-check, so no new gated-access confirmation is available from this turn.


## 10. Public no-token fallback: FLEURS + official IndicConformer checkpoint

The IndicVoices route was dispatched as run 53297690722 and stopped at preflight because the GitHub Actions HF_TOKEN secret was empty. Its logs explicitly confirm that no IndicVoices metadata/audio was accessed. To keep progress moving without gated Hugging Face account access, a separate public read-speech benchmark has been added:

- Script: experiments/benchmark_sovereign_vs_indicconformer_fleurs.py
- Tests: experiments/test_sovereign_indicconformer_fleurs.py
- Workflow: .github/workflows/sovereign-indicconformer-fleurs-public-checkpoint.yml
- Contract CI: run 53298011883, passed.
- Public checkpoint: AI4Bharat official IndicConformer 600M NeMo checkpoint, pinned SHA-256 5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426. This checkpoint already passed the repository's restore + synthetic RNNT/CTC forward smoke.
- Dataset: public FLEURS TEST, pinned revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd, using Assamese, Bengali, Hindi and Odia.
- Sample: 20 stable speaker clusters × 2 clips per language = 160 clips across 80 speaker clusters.
- Systems: SOVEREIGN upstream INT4 through its two pinned model packs, and official IndicConformer-600M NeMo CTC on CPU; both get the known language label.
- Confidence intervals: 2,000 paired bootstrap replicates over whole speaker clusters within language.
- Privacy: only aggregate metrics, model details and hashes are uploaded; no audio, references, hypotheses, raw IDs or HMACs.
- Cost: no hosted speech API; standard public GitHub-hosted Ubuntu runner; no HF_TOKEN is needed.

The first fallback workflow execution (#53298098951) was created before a GitHub expression escaping issue was corrected. It failed at native linking because the temporary output path was literal rather than runner-resolved; it is not a valid benchmark result. The workflow expressions were fixed and checked, and the corrected workflow was triggered explicitly as run #53298523389:
https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53298523389

The corrected run has passed system tools, CPU PyTorch setup, pinned NeMo source checkout and dependency installation, the benchmark contract tests, TinyASR native compilation, and all three TinyASR archive SHA/gzip checks. It is currently downloading the public IndicConformer-600M checkpoint and will verify its pinned SHA-256 before inference. No inference score or artifact is available yet. Treat only this corrected run and its eventual artifact as valid benchmark evidence.

### How to interpret the fallback

This is a matched four-language **read-speech** benchmark. FLEURS TEST is public, may have appeared in published benchmark results and does not replace the gated IndicVoices speaker-disjoint natural-speech evaluation. It can establish whether SOVEREIGN's current compact INT4 system is competitive with a strong official 600M checkpoint on the same speech, but not whether SOVEREIGN is the best model for noisy conversational audio, telephone calls, code-switching or regional field speech.

The natural-speech teacher bake-off remains the next step once the account holder adds a valid HF_TOKEN repository secret after accepting IndicVoices and model access conditions.


## 10. Superseding status — public FLEURS fallback schema correction (2 January 2027)

The previous status above is superseded for the no-token public FLEURS fallback.

GitHub Actions run [#53298523389](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53298523389) completed setup, contract tests, native SOVEREIGN build, TinyASR pack verification and the public IndicConformer checkpoint download. It then failed before inference because the pinned FLEURS dataset schema did not contain \`speaker_id\`. Therefore, no predictions, scores or report artifact were produced by this run. This was a sampler/schema failure, not a model-quality result.

The failed run's pinned FLEURS revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd` actually exposed no `speaker_id` column in its loaded feature list, so that exact snapshot cannot support speaker-cluster sampling. Note the documentation nuance: a later Hugging Face dataset-card revision now lists `speaker_id`, despite the historical maintainer discussion. Do not generalise the pinned-snapshot limitation to every FLEURS revision; a metadata-only schema probe is required before repinning. Consequently, the current public fallback has been corrected to:
- sample 40 utterances per language across Assamese, Bengali, Hindi and Odia (160 utterances total);
- select deterministically by the pinned stream row ordinal, source utterance ID and publisher gender label, stratifying proportionally across available gender labels; repeated IDs are therefore allowed but cross-pass IDs and gender must match;
- compare SOVEREIGN TinyASR INT4 and IndicConformer-600M on exactly the same local waveforms;
- compute paired utterance-level bootstrap intervals stratified by language and gender, not speaker-cluster intervals;
- export only aggregate metrics and model metadata.

The corrected implementation does **not** establish speaker independence and does not replace the gated speaker-disjoint IndicVoices natural-speech evaluation. Public FLEURS remains read-speech, and this sample is from the public publisher TEST split. Model promotion is not eligible from this benchmark alone.

The detailed correction and code/test/workflow references are in [SOVEREIGN_FLEURS_BENCHMARK_SCHEMA_CORRECTION_2027-01-02.md](SOVEREIGN_FLEURS_BENCHMARK_SCHEMA_CORRECTION_2027-01-02.md). The corrected run later completed successfully; its measured results and limitations are recorded in [SOVEREIGN_FLEURS_160CLIP_INDICCONFORMER_RESULT_2027-01-02.md](SOVEREIGN_FLEURS_160CLIP_INDICCONFORMER_RESULT_2027-01-02.md).


## 11. Completed four-language public FLEURS TEST comparison (2 January 2027)

GitHub Actions run [#53305146744](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53305146744) completed successfully and uploaded the aggregate-only artifact. It compared SOVEREIGN upstream TinyASR INT4 with the official AI4Bharat IndicConformer-600M NeMo checkpoint on the same 160 waveforms (40 per language) from the pinned FLEURS TEST revision.

- SOVEREIGN macro WER: **16.890%**; IndicConformer-600M macro WER: **16.676%**.
- The paired utterance bootstrap estimates a **0.220 percentage-point** difference in IndicConformer's favour; 95% interval **[−1.075, +1.605]**. The interval includes zero, so this sample does not establish a statistically reliable WER winner.
- Macro CER: SOVEREIGN **5.900%**; IndicConformer **5.135%**. Paired difference is 0.772 points in IndicConformer's favour; 95% interval **[−0.417, +2.157]**, also including zero.
- Mean clip latency: SOVEREIGN **0.578 s** vs IndicConformer **1.524 s**; measured SOVEREIGN real-time factor **0.0465** vs **0.1227**. On this CPU run, SOVEREIGN was approximately **2.64× faster**.
- Per-language SOVEREIGN / IndicConformer WER: Assamese **20.29 / 22.27%**; Bengali **16.14 / 15.64%**; Hindi **14.46 / 12.78%**; Odia **16.67 / 16.03%**. Assamese favours SOVEREIGN; the other three favour IndicConformer. Hindi is the clearest SOVEREIGN quality gap in this sample.
- IndicConformer checkpoint SHA-256: `5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426`.

This is a useful result: the small SOVEREIGN runtime is close to the 600M baseline on this particular read-speech sample while substantially faster on CPU. It is not proof of model parity or leadership. The sample comes from public FLEURS TEST; the pinned schema does not provide speaker IDs; both models receive known language labels; and FLEURS does not measure spontaneous conversation, field noise, telephony, code-switching or speaker-disjoint generalization. No Gemini Transcribe 1 call or Saaras V4 call was made in this run. See the dedicated result document for full metrics, confidence intervals and interpretation.


## 12. Four-language FLEURS DEV comparison with Hima-ASR Q4

GitHub Actions run [#53306595428](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53306595428) successfully materialized 30 public FLEURS validation clips per language (Assamese, Bengali, Hindi and Odia) and evaluated both the SOVEREIGN TinyASR INT4 runtime and Hima-ASR Q4 ONNX on the same 120 clips. The TEST split remained excluded.

- SOVEREIGN macro WER: **16.080%**; Hima-ASR Q4 macro WER: **15.529%**.
- Paired utterance-level delta (Hima minus SOVEREIGN): **−0.571 pp**, 95% CI **[−1.940, +0.787]**; includes zero.
- Macro CER: SOVEREIGN **4.391%**; Hima **4.014%**; paired 95% interval also includes zero.
- CPU mean clip latency: SOVEREIGN **0.358 s**, Hima **1.293 s**; SOVEREIGN was about **3.6× faster**.
- Hima's strongest per-language difference was Odia (18.739% vs SOVEREIGN 22.067%); SOVEREIGN was numerically better on Assamese and Hindi in this sample.
- Hima model revision: `18fa854f8ecaf2f48fe7416035643f86da3834d8`. Its model metadata includes Gemma Terms of Use for the derived text decoder; review before any teacher/distillation/commercial use.

This is a DEV diagnostic with 30 clips per language, not speaker-disjoint and not a final leader board. See [SOVEREIGN_FLEURS_DEV_120CLIP_HIMA_COMPARISON_2027-01-02.md](SOVEREIGN_FLEURS_DEV_120CLIP_HIMA_COMPARISON_2027-01-02.md). Saaras and Gemini were not run in this workflow.


## 13. Completed paid Saaras V4 comparison on the common four-language DEV manifest

GitHub Actions run [#53307600790](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53307600790) successfully ran Saaras V4 on the same public 120-clip FLEURS DEV manifest used by the SOVEREIGN/Hima diagnostic. The manifest hash was `e6661165d901d2e1fd112aa2da6608a21132295125849aef73901cbf2b8f90c0`.

- SOVEREIGN macro WER: **16.080%**; Saaras V4: **12.954%**.
- Saaras-minus-SOVEREIGN paired macro WER difference: **−3.131 pp**, 95% CI **[−4.340, −1.869]**; excludes zero.
- Macro CER: SOVEREIGN **4.391%**, Saaras **3.032%**.
- Mean clip latency: SOVEREIGN **0.550 s**, Saaras **2.071 s**; SOVEREIGN was ~3.77× faster on this CPU/local vs hosted API comparison.
- Estimated Saaras use: **₹11.84 ex GST**; no invoice-level billing data was captured.
- The run used public FLEURS DEV only; Gemini and SraVaani were skipped.

This is a significant measured accuracy gap on a small read-speech DEV set, not a generalization result for spontaneous Indian speech. See [the result report](SOVEREIGN_FLEURS_DEV_120CLIP_SAARAS_V4_COMPARISON_2027-01-02.md).
