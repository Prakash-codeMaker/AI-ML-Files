# SOVEREIGN 120-clip FLEURS DEV: Sarvam Saaras V4 comparison

**GitHub Actions run:** [#53307600790](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53307600790)  
**Artifact:** sovereign-indic-competitive-benchmark-results  
**Artifact SHA-256:** `20cf8105e641048558e93309a1b965d86eecee2078317ab66332a20c7bc10460`  
**Date:** 2 January 2027  
**Research branch commit checked out by the run:** `c2e1baa535bf86bed2af5b5c19eeee9b7d2b1d2a`

## Protocol

- Dataset: Google FLEURS, pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, public VALIDATION split.
- Languages: Assamese, Bengali, Hindi and Odia; 30 clips per language; 120 total.
- Shared manifest SHA-256: `e6661165d901d2e1fd112aa2da6608a21132295125849aef73901cbf2b8f90c0`.
- Total audio: 24.165 minutes.
- The manifest materializer checked prior validation and publisher TEST audio hashes and confirmed that the publisher TEST split was not accessed. The report exported aggregate metrics and audio hashes only, not audio, references or hypotheses.
- Models: SOVEREIGN upstream TinyASR INT4 local CPU runtime and Sarvam `saaras:v4` REST transcription. Both saw the same 120 audio files, with an explicit language hint, transcribe mode and no custom keyterms.
- Uncertainty: 2,000 paired utterance-bootstrap replicates, stratified by language and paired by source audio SHA-256. This is an utterance-level DEV interval, not speaker-cluster inference.

## Aggregate metrics

| Metric | SOVEREIGN TinyASR INT4 | Saaras V4 |
|---|---:|---:|
| Macro WER | 16.080% | **12.954%** |
| Micro WER | 15.460% | **12.449%** |
| Macro CER | 4.391% | **3.032%** |
| Micro CER | 4.394% | **3.027%** |
| Mean clip latency | **0.550 s** | 2.071 s |
| Real-time factor | **0.0455** | 0.1714 |
| Total inference time | **65.96 s** | 248.49 s |

Saaras is **3.131 percentage points lower in macro WER** on this matched sample. Its paired WER difference (Saaras minus SOVEREIGN) is **−3.131 pp**, with a 95% interval of **[−4.340, −1.869] pp**. The interval excludes zero. The paired macro CER difference is **−1.358 pp**, 95% interval **[−2.003, −0.743] pp**. On this DEV sample, Saaras has a statistically clear accuracy advantage over SOVEREIGN under the specified utterance-bootstrap method.

SOVEREIGN is approximately **3.77× faster** by total inference time on this CPU runner. That is a meaningful edge-runtime advantage, but it does not offset the observed WER difference for use cases prioritizing transcript accuracy.

## Per-language WER / CER

| Language | SOVEREIGN WER | Saaras WER | SOVEREIGN CER | Saaras CER |
|---|---:|---:|---:|---:|
| Assamese | 18.750% | 16.216% | 4.471% | 3.690% |
| Bengali | 15.660% | 12.642% | 4.193% | 2.982% |
| Hindi | 7.843% | 6.144% | 3.643% | 1.651% |
| Odia | 22.067% | 16.813% | 5.258% | 3.804% |

Saaras has lower WER and CER on all four languages in this sample. The largest WER difference is Odia (5.254 pp), followed by Bengali (3.018 pp), Assamese (2.534 pp) and Hindi (1.699 pp).

## Cost and API use

- Audio: 24.165 minutes.
- Published Saaras rate used by the benchmark estimate: ₹0.49 per audio minute, excluding GST.
- Estimated API usage: **₹11.84 ex GST**.
- Workflow configured cap: ₹500 ex GST, with 15% estimate headroom.
- The GitHub Actions workflow used the configured `SARVAM_API_KEY` secret. No key value was exposed in logs or saved in the repository.
- The report contains an estimate, not a provider invoice. Actual billed amount should be checked in Sarvam account usage/billing.

Gemini Transcribe 1 was **not run**. The paid Google Cloud route was skipped because the required GitHub Actions variables `GCP_PROJECT_ID`, `GCP_WORKLOAD_IDENTITY_PROVIDER` and `GCP_SERVICE_ACCOUNT_EMAIL` were not configured. No Gemini audio was sent and no Gemini charge was incurred. The Developer API Free-tier route was also off.

## Comparison with the other local baselines

A separate successful run [#53306595428](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53306595428) used the exact same FLEURS DEV manifest SHA-256 and measured:
- SOVEREIGN macro WER **16.080%**.
- Hima-ASR Q4 macro WER **15.529%**, paired difference −0.571 pp, 95% interval [−1.940, +0.787], including zero.
- Hima was about 3.6× slower than SOVEREIGN in that separate CPU run.

Hima's result is therefore numerically ahead of SOVEREIGN but not a statistically reliable WER win on this small sample. The Saaras advantage in this run has an interval excluding zero and is much larger.

A different 160-clip FLEURS **TEST** run [#53305146744](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53305146744) measured SOVEREIGN 16.890% macro WER vs IndicConformer-600M 16.676%, with paired 95% interval [−1.075, +1.605] pp. Do not combine its TEST score with this DEV result.

## What this says about Gemini and India's best speech models

This is the strongest direct paid-provider result currently measured for SOVEREIGN: on a matched four-language FLEURS DEV sample, SOVEREIGN is **3.13 WER points behind Saaras V4**, while substantially faster. It still does **not** measure Gemini Transcribe 1.

Google's published Gemini Transcribe 1 score of 2.2% WER is an Artificial Analysis global score. It is not an India-only score on this FLEURS split and must not be numerically compared to 12.95% or 16.08% as if the test set, language mix and normalization were identical. A direct Gemini-vs-SOVEREIGN result remains blocked by missing Google Cloud Workload Identity Federation variables.

## Limitations

1. Only 30 clips per language: 120 public FLEURS DEV read-speech clips. This is a controlled development comparison, not a final benchmark.
2. The confidence interval is utterance-level, stratified by language, and not speaker-clustered; the pinned FLEURS schema does not provide speaker IDs.
3. FLEURS does not measure spontaneous conversation, real call audio, accents across districts, telephony, noise, far-field microphones, overlapping speech or code-switching.
4. Both models receive an explicit language hint; this is not an automatic language-identification benchmark.
5. The public DEV set is not a private blind test. No claim of "best in India" follows from this result.
6. Sarvam output is a hosted-provider result; the benchmark measures its end-to-end service, not an inspectable open model checkpoint.
7. No private or user-supplied audio was sent. Only public FLEURS DEV audio was sent to Sarvam.
8. No model training, student promotion, production routing change or public leadership claim is authorized by this run.

## Decision and next experiments

- Keep SOVEREIGN Edge for local/offline/low-latency use, but do not treat it as the highest-accuracy system today.
- Use Saaras as an accuracy teacher candidate only after reviewing the applicable provider terms and data-use permission. Never send private/user recordings to the teacher without consent and terms review.
- Prioritize Odia, Bengali and Assamese error analysis; the largest DEV gap is Odia, then Bengali. Hindi is the strongest relative SOVEREIGN language in this four-language sample but Saaras still scores lower WER/CER.
- Add Vistaar natural/noisy speech evaluation and speaker-disjoint IndicVoices evaluation before deciding whether the four-language ranking generalizes.
- Keep Gemini comparison separate until the Google Cloud Workload Identity Federation configuration is complete.
- Do not claim SOVEREIGN is best-in-India yet.
