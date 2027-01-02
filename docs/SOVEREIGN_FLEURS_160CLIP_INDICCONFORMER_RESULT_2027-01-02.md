# SOVEREIGN FLEURS TEST: 160-clip IndicConformer-600M comparison

**Run:** [GitHub Actions #53305146744](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53305146744)  
**Artifact:** sovereign-indicconformer-fleurs-four-language-report (SHA-256 `c826e86a66ae00a259c82d235239d3f13c5c5ab8d1c566d4119c4c45ea1902bb`)  
**Date:** 2 January 2027  
**Research branch commit used by run:** `c2eb8a5d82d4842be2e914e1a8a741b941c4851c`

## Protocol

- Dataset: google/fleurs, pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, publisher TEST.
- Languages: Assamese, Bengali, Hindi and Odia; 40 selected utterances per language, 160 total.
- Total audio: 33.134 minutes.
- Sample: deterministic hash of pinned stream row ordinal, source ID and publisher gender label, proportionally stratified by available gender. Repeated FLEURS IDs are disambiguated by row ordinal. Metadata and audio passes verify ID/gender consistency.
- Models: SOVEREIGN upstream TinyASR INT4 (native Rust/C CPU bridge, beam 4, two threads) and official AI4Bharat IndicConformer-600M NeMo hybrid checkpoint using CTC on CPU, two Torch threads.
- Both models receive identical waveforms and known language codes.
- Bootstrap: 2,000 paired utterance-level replicates, stratified by language and publisher gender label, paired by waveform SHA-256.

## Aggregate metrics

| Metric | SOVEREIGN TinyASR INT4 | IndicConformer-600M NeMo CTC |
|---|---:|---:|
| Macro WER | 16.890% | **16.676%** |
| Micro WER | 16.623% | **16.247%** |
| Macro CER | 5.900% | **5.135%** |
| Micro CER | 5.935% | **5.122%** |
| Mean clip latency | **0.578 s** | 1.524 s |
| Real-time factor | **0.0465** | 0.1227 |
| Total inference time | **92.48 s** | 243.88 s |
| Model load time | **~0.19 s per TinyASR pack** | ~24.85 s |

SOVEREIGN was approximately **2.64× faster** by total inference time and real-time factor on this CPU runner. The NeMo process peak RSS was approximately 5.65 GiB. The SOVEREIGN peak RSS was not recorded by this report, so no direct memory comparison is claimed.

## Per-language WER / CER / mean latency

| Language | SOVEREIGN WER | IndicConformer WER | SOVEREIGN CER | IndicConformer CER | SOVEREIGN latency | IndicConformer latency |
|---|---:|---:|---:|---:|---:|---:|
| Assamese | 20.290% | 22.266% | 6.140% | 5.993% | 0.578 s | 1.412 s |
| Bengali | 16.141% | 15.637% | 4.348% | 4.445% | 0.702 s | 1.650 s |
| Hindi | 14.463% | 12.777% | 9.024% | 5.322% | 0.433 s | 1.549 s |
| Odia | 16.667% | 16.026% | 4.089% | 4.780% | 0.599 s | 1.487 s |

SOVEREIGN has lower WER on Assamese in this sample. IndicConformer has lower WER on Bengali, Hindi and Odia. Hindi is the largest WER and CER improvement opportunity for SOVEREIGN.

## Uncertainty and statistical interpretation

The report defines the WER delta as baseline minus candidate, so a positive number favours IndicConformer.

| Difference | Mean | Paired 95% interval |
|---|---:|---:|
| Macro WER (SOVEREIGN minus IndicConformer) | +0.220 pp | −1.075 to +1.605 pp |
| Macro CER (SOVEREIGN minus IndicConformer) | +0.772 pp | −0.417 to +2.157 pp |

Both intervals include zero. On this sample, we cannot conclude that IndicConformer has a statistically reliable aggregate accuracy advantage. Equally, this result does not prove equivalence: the sample is small, utterance-level rather than speaker-clustered, and publicly exposed.

## What this says about Gemini and the Indian ASR frontier

This run did **not** call Gemini Transcribe 1, Gemini Transcribe Live 1 or Saaras V4. It therefore provides no direct SOVEREIGN-vs-Gemini measurement.

Google's published 2.2% Gemini Transcribe 1 WER is a global Artificial Analysis result, not an India-only score on this FLEURS split. It must not be compared numerically to this 16.89% result. A separate, matched, same-audio comparison is needed. Google's current language readiness lists Hindi as Supported, but Assamese, Bengali and Odia as Experimental. The current provider workflow has now been expanded to 120 FLEURS validation clips over these four languages, and includes an opt-in paid Cloud route.

The earlier 90-clip FLEURS comparison against Saaras v4 reported 18.826% SOVEREIGN WER vs 15.223% Saaras WER over three languages. That is useful historical evidence only; it used a different sample/protocol and must not be merged with this 160-clip public TEST result.

## Limitations

1. The pinned FLEURS schema does not expose speaker IDs, so speaker independence cannot be established.
2. The data are public publisher TEST read speech; benchmark exposure is possible and the result is not blind generalization evidence.
3. The confidence intervals are utterance-level bootstrap intervals, stratified by language and publisher gender, not speaker-cluster intervals.
4. Both systems were given the known language label; automatic language identification and code-switching are not measured.
5. FLEURS does not represent natural conversation, dialect variation, noisy field audio, telephony, far-field microphones or multi-speaker overlap.
6. No Saaras V4 or Gemini API was invoked; no API charges were incurred.
7. No model training, student promotion, production routing change or public leadership claim is authorized by this result.

## Decision

Keep the current TinyASR Edge baseline. Do not promote a new student or claim SOVEREIGN is best-in-India. Use this result to prioritize:

- Improve Hindi quality, especially character-level errors, without sacrificing the tiny Edge runtime.
- Expand Assamese, Bengali and Odia evidence before declaring language-specific wins.
- Complete the matched four-language DEV provider comparison (including paid Gemini Cloud and Saaras V4 only when credentials are configured and the per-run budget guard passes).
- Run official Vistaar scoring and speaker-disjoint IndicVoices / private human-gold evaluation before any leadership claim.

The current result establishes a promising **accuracy/latency trade-off against IndicConformer-600M on a small FLEURS read-speech sample**. It does not yet establish parity with Gemini or Saaras.
