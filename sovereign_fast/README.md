# SOVEREIGN Fast CPU CLI

A local CPU transcription CLI for Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu and Urdu. It loads the selected recognizer once and reuses it across files in the same process.

## Operating modes

| Mode | Bengali, Hindi, Kannada, Malayalam, Marathi, Punjabi, Tamil, Telugu | Assamese, Gujarati, Urdu | Odia |
|---|---|---|---|
| **fast** (default) | SraVaani 1.5 INT8 | IndicConformer CTC INT8 | Odia specialist INT8 CTC |
| **streaming** | Pravega incremental | Pravega incremental | Pravega incremental |
| **balanced** | Pravega full-context greedy | Pravega full-context greedy | Pravega full-context greedy |
| **accuracy** | Pravega beam + LM | Pravega beam + LM | Pravega beam + LM |

Fast mode is deliberately latency-oriented. It only routes a language to an alternate quantized model when we have measured the same speech against Pravega. As new candidates pass validation, the policy can be extended. Streaming uses Pravega's incremental decoder and emits partial text as 320 ms chunks are accepted.

## Measured IndicConformer INT8 results

Pinned candidate: `parismitaglobalsolutions/indicconformer-sherpa-onnx` at revision `9721eb71eea141fae0982cfcdb9dd2e3d4953c4a`. Repository license: Apache-2.0; upstream AI4Bharat IndicConformer source license: MIT. The export provides per-language INT8 ONNX files and a shared tokenizer, with Sherpa-ONNX `OfflineRecognizer.from_nemo_ctc` inference.

A seeded reservoir sample of 30 FLEURS validation clips per language (90 clips total; Assamese, Gujarati and Urdu) produced:

| Model | Micro WER | Micro CER | Median inference | Median RTF |
|---|---:|---:|---:|---:|
| IndicConformer INT8 CTC | **19.66%** | **6.45%** | **0.210 s** | **0.0217** |
| Pravega full-context greedy | 23.02% | 8.60% | 0.606 s | 0.0629 |
| Pravega beam+LM | 20.87% | 7.77% | 1.035 s | 0.1083 |

IndicConformer was about **2.9× faster than Pravega greedy** and **4.9× faster than beam+LM** by median inference time on that runner. Versus greedy, paired 5,000-replicate clip-bootstrap deltas (IndicConformer minus Pravega) were -3.36 WER points (95% CI [-5.33, -1.50]) and -2.15 CER points ([-2.98, -1.40]). Versus beam+LM, CER improved by 1.32 points ([-2.03, -0.60]); the WER interval [-2.98, +0.61] includes zero. Per-language candidate scores: Assamese 20.96% WER / 7.29% CER; Gujarati 19.32% / 6.09%; Urdu 19.12% / 6.21%.

This is small-sample FLEURS validation development evidence, not a final independent test. The pinned FLEURS revision has no speaker IDs, so confidence intervals use clip bootstrap. FLEURS test remains sealed. CLI fast routing also uses the Odia-specific INT8 specialist. The route remains a development choice pending an independent speaker-disjoint evaluation.

## SraVaani fast profile trade-off

On 240 exact FLEURS validation matches across eight SraVaani-supported languages, its INT8 CPU median latency was 0.949 s versus 2.628 s for Pravega beam+LM, about 2.77× faster. However SraVaani micro-WER/CER were 27.16%/18.10%, compared with 22.77%/9.37% for Pravega beam+LM. SraVaani is therefore retained as an explicit fast option, not presented as equally accurate.

The earlier WER/CER learned routers did not pass the quality gate: they slightly improved WER but worsened CER, so they are not used.

## Streaming latency

A real 15-second Hindi FLEURS clip passed through the Pravega streaming CLI integration test: first non-empty partial at 568 ms, total inference 5.944 s (RTF 0.396), and model initialization 13.227 s. This is one CPU smoke-test clip, not a universal guarantee or live microphone test. The CLI reports time-to-first-partial separately.

The Pravega model card reports 320 ms streaming chunks, with pooled test CER 13.9% for streaming greedy versus 11.4% for full-context greedy. Streaming prioritizes responsive partial output over the best final transcript score.

## Odia candidate status

The Odia-specific INT8 candidate `sachinmallick/openflow-odia-asr-int8` was evaluated in two matched 30-clip FLEURS validation experiments. In the direct broad-vs-specialist run it achieved 18.20% WER / 5.70% CER at 0.191 s median inference, versus Pravega greedy at 22.06% / 8.20% and 0.707 s. The broad shared IndicConformer export achieved 23.90% / 11.30% at 0.161 s. Specialist-minus-Pravega-greedy paired 95% CIs were -3.86 pp WER ([-6.69,-1.20]) and -2.50 pp CER ([-3.60,-1.44]); specialist-minus-broad intervals included zero, so the specialist's apparent accuracy advantage over the shared export is not decisive on 30 clips. It is used as the Odia fast option because it is much more accurate than the Pravega greedy fallback in this sample while remaining several times faster. Keep this route provisional pending speaker-disjoint evaluation.

## Install

Python 3.11 is recommended. For fast-mode SraVaani and IndicConformer on Sherpa-ONNX:

    python -m pip install -r sovereign_fast/requirements-sravaani.txt

For Odia fast-mode specialist inference:

    python -m pip install -r sovereign_fast/requirements-odia.txt

For Pravega streaming, balanced and accuracy modes, install CPU-only PyTorch first, then the Pravega requirements:

    python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<3"
    python -m pip install -r sovereign_fast/requirements-pravega.txt

## Run

    python sovereign_fast/transcribe.py recording.wav --language Hindi
    python sovereign_fast/transcribe.py recording.wav --language Assamese --mode fast
    python sovereign_fast/transcribe.py recording.wav --language Gujarati --mode fast
    python sovereign_fast/transcribe.py recording.wav --language Urdu --mode fast
    python sovereign_fast/transcribe.py recording.wav --language Odia --mode fast
    python sovereign_fast/transcribe.py recording.wav --language Hindi --mode streaming
    python sovereign_fast/transcribe.py recording.wav --language Odia --mode accuracy

Process several WAV/FLAC files while loading one model once:

    python sovereign_fast/transcribe.py a.wav b.wav c.wav --language Gujarati --mode fast --json

The CLI converts stereo to mono, resamples to 16 kHz, reports preprocessing/model-load/inference time and RTF, and reports first-partial latency in streaming mode. Model revisions and the tested IndicConformer/SraVaani files are SHA-256 pinned.

Use `--offline` after models are cached; use `--threads 2` or `--threads 4` to tune CPU use. No model weights, source audio, paid API or paid GPU service are committed or uploaded.
