# SOVEREIGN hosted CPU portability benchmark — 2 January 2027

## Status

**Passed.** GitHub Actions run [#53273053714](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53273053714) completed successfully. The aggregate JSON is retained as workflow artifact [sovereign-hosted-cpu-report](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53273053714/artifacts/18456016219).

This is a browser-accessible, hosted CPU alternative to asking every tester to install the package locally. It is **not** a measurement of any individual developer's laptop.

## Protocol

- Model: upstream pretrained TinyASR INT4 packs used by the current SOVEREIGN CPU preview. No SOVEREIGN student checkpoint was trained or promoted.
- Dataset: pinned google/fleurs revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd.
- Split: validation only. Publisher test was not accessed.
- Languages: Assamese, Bengali, Gujarati, Hindi, Marathi, Odia and Punjabi.
- Sample: first 5 streamed validation clips per language (35 total).
- Runtime: native Linux x86_64 CPU C API, 2 inference threads, beam 4.
- Timing: first clip per language used as warm-up and excluded from latency percentiles; it remains included in exploratory WER/CER.
- Privacy and cost: no paid APIs, no training, no audio/transcript files retained in the artifact. Only aggregate metrics and host metadata were uploaded.

## Host environment

| Field | Value |
|---|---|
| Runner | GitHub-hosted Ubuntu x86_64 |
| CPU | AMD EPYC 9V45 96-Core Processor |
| Logical CPUs exposed | 4 |
| RAM visible to process | 15.61 GiB |
| Python | 3.11.18 |
| NumPy | 2.1.3 |

The process peak RSS was 2.30 GiB during the measured run. This includes the Python process, loaded libraries, the sampled audio held in memory and the active model; it is not a model-only memory figure.

## Aggregate result

| Metric | Result |
|---|---:|
| Languages executed | 7 / 7 |
| Clips scored | 35 |
| Macro WER | 15.68% |
| Macro CER | 4.65% |
| Median per-clip latency after warm-up | 0.221 s |
| P90 per-clip latency after warm-up | 0.413 s |
| Mean real-time factor after warm-up | 0.0193 |
| Approximate speed relative to audio duration | 51.9× real time |
| Peak process RSS | 2.30 GiB |

## Exploratory per-language measurements

| Language | Clips | WER | CER | Mean latency / clip after warm-up |
|---|---:|---:|---:|---:|
| Assamese | 5 | 18.58% | 5.91% | 0.300 s |
| Bengali | 5 | 13.04% | 2.35% | 0.311 s |
| Gujarati | 5 | 15.45% | 4.84% | 0.202 s |
| Hindi | 5 | 11.28% | 7.21% | 0.178 s |
| Marathi | 5 | 23.33% | 6.41% | 0.162 s |
| Odia | 5 | 17.76% | 3.68% | 0.298 s |
| Punjabi | 5 | 10.32% | 2.13% | 0.353 s |

WER/CER are computed after Unicode NFC + casefold normalization, retaining letters, numbers and combining marks and replacing punctuation/symbols with spaces. The table is descriptive only.

## Interpretation and limits

1. The build, model checksums and seven-language inference all completed on the hosted x86_64 CPU runner.
2. The sample is only five clips per language, taken in stream order. It is not randomized, speaker-disjoint or large enough for model ranking, statistical claims or promotion decisions.
3. FLEURS is read speech. This does not establish call-centre, noisy-room, spontaneous conversation or streaming quality.
4. These results cannot be compared directly with earlier 90-clip or 120-clip results because the sample size and protocol differ.
5. The hosted AMD EPYC runner is not the user's HP i5. Personal-device performance remains unmeasured until the diagnostic is executed on that device.
6. This does not change the existing production baseline, language routing or student promotion gates.

## Reproduction

The benchmark implementation is experiments/benchmark_sovereign_hosted_cpu.py; the workflow is .github/workflows/sovereign-hosted-cpu-benchmark.yml. Both are on the SOVEREIGN research feature branch. The run above used the pinned TinyASR runtime source revision and pinned model asset checksums. No paid service or private credential is required.

## Decision

Treat this as a successful portability and smoke-performance result for a hosted Linux CPU. Keep accuracy statements exploratory, retain the existing production baseline, and use larger speaker-disjoint real-speech evaluations before any quality or model-promotion claim.
