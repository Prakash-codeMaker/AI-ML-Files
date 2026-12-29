# SOVEREIGN — IndicConformer 120M per-language ONNX CPU candidate

**Status:** Runtime integrated and unit-tested; matched FLEURS evaluation launched, metrics pending.  
**Comparison workflow:** [run 52553847185](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52553847185).  
**Model:** `sulabhkatiyar/indicconformer-120m-onnx`  
**Pinned revision:** `16f1697d0631c9bb88e371fca24577efe0aa8617`  
**License:** CC BY 4.0; retain attribution to the publisher and AI4Bharat.

## What it is

The public repository contains CTC-only ONNX exports of AI4Bharat IndicConformer models, approximately 120M parameters **per language**. Twelve separate language folders exist: Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu and Urdu.

The publisher model card specifies:
- one `model.onnx` file of roughly 470 MB per language, plus `vocab.json`;
- audio input is 16 kHz mono; preprocessing uses NeMo-style 0.97 pre-emphasis and an 80-bin log-mel representation;
- CTC logits have `V+1` classes, with blank ID equal to `len(vocab)`;
- output time dimension is approximately one quarter of the mel-frame count;
- inference is via ONNX Runtime and supports CPU as well as GPU providers.

Source model card and pinned revision:
- https://huggingface.co/sulabhkatiyar/indicconformer-120m-onnx
- https://huggingface.co/sulabhkatiyar/indicconformer-120m-onnx/commit/16f1697d0631c9bb88e371fca24577efe0aa8617

The SOVEREIGN runtime explicitly selects `CPUExecutionProvider` only. It loads one language model/vocabulary lazily and releases the previous language session when switching languages. It does not download or execute remote Python code.

## Local CPU CLI

Install the base CLI requirements and the optional model dependencies:

```powershell
python -m pip install -r sovereign_fast/requirements-base.txt
python -m pip install -r sovereign_fast/requirements-indicconformer-120m.txt
```

Run transcription for any declared language:

```powershell
python sovereign_fast/transcribe.py recording.wav --language Assamese --mode indicconformer-120m
python sovereign_fast/transcribe.py recording.wav --language Bengali --mode indicconformer-120m
python sovereign_fast/transcribe.py recording.wav --language Hindi --mode indicconformer-120m
python sovereign_fast/transcribe.py recording.wav --language Odia --mode indicconformer-120m
```

Run multiple input files in one process to reuse the current per-language model. Use `--offline` only after the selected language's ONNX and vocabulary files have been cached. A different language causes the previous ONNX session to be released before the next is loaded.

## Validation status

The 120M runtime has unit coverage for:
- pinned repository and revision;
- all twelve language mappings;
- CPUExecutionProvider-only enforcement;
- lazy per-language asset loading and release on language switch;
- NeMo-compatible feature parameters;
- CTC repeat/blank collapse and BPE word-boundary reconstruction;
- output-frame truncation to the actual feature length.

The matched FLEURS comparison is running in [workflow 52553847185](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52553847185) with the existing Pravega beam+LM baseline, on the same deterministic validation clips (30 per language, 120 total) and 5,000 paired sentence-group bootstrap replicates. It compares Assamese, Bengali, Hindi and Odia. At this time **no WER/CER result is claimed** for the 120M model.

The comparison is a read-speech validation screen, not conversational or speaker-disjoint evidence. The full-language release decision still requires:
- matched 120M vs 600M CTC/RNNT and Pravega accuracy;
- per-language accuracy and confidence intervals;
- model file size, peak RSS and CPU latency on an ordinary Windows laptop;
- natural and code-mixed speech evaluation on multi-speaker data.

## Product decision

The 120M model is a promising low-parameter alternative, but it is **not yet the default SOVEREIGN model**. It is one model per language rather than a single multilingual weight set, so the current download footprint is about 470 MB for each language used. The active runtime keeps only one language model resident. Actual end-user memory, latency and accuracy must be measured before describing it as suitable for every ordinary CPU.

SOVEREIGN's evidence-based preview mode `indiccontext-preview` remains separate: RNNT for Bengali/Hindi and Pravega fallback for Assamese/Odia based on the speaker-clustered three-language code-mix pilot. The 120M model has not yet been included in that route.
