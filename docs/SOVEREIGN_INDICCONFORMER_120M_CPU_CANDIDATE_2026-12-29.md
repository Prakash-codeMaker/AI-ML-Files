# SOVEREIGN — IndicConformer 120M per-language ONNX CPU candidate

**Status (updated 2027-01-01):** CPU runtime integrated; six synthetic decoder, pinned-language, lazy-load and CPU-provider checks pass in [CI run #53093316525](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53093316525). No valid 120M WER/CER result yet.  
**Earlier comparison attempt:** [run 52553847185](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52553847185) — the IndicConformer job failed before model inference when the Pravega baseline could not import `sentencepiece`. The model assets were fetched, but this is not a model failure and no accuracy metric can be reported.  
**Current benchmark integration:** `experiments/benchmark_indic_competitors.py --run-indicconformer-120m` now compares the pinned ONNX runtime against the SOVEREIGN baseline on the same fixed 90-clip Assamese/Bengali/Odia FLEURS validation manifest. It is an explicit manual workflow option and is off by default.  
**Model:** `sulabhkatiyar/indicconformer-120m-onnx`  
**Pinned revision:** `16f1697d0631c9bb88e371fca24577efe0aa8617`  
**License status:** Hugging Face repository metadata currently declares MIT, while an earlier project note said CC BY 4.0. The exact checkpoint's redistribution/derivative terms are not independently reconciled yet. Use it as an inference-only benchmark comparator; do not include its outputs in distributable student training until this discrepancy is resolved.

## What it is

The public repository contains CTC-only ONNX exports of AI4Bharat IndicConformer models, approximately 120M parameters **per language**. Twelve separate language folders exist: Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu and Urdu. Current Hugging Face metadata labels the repository `mit`; however, the project previously recorded CC BY 4.0 for this repack. Treat the weights' precise license/provenance as unresolved until the pinned revision's notice and upstream derivation are checked. The benchmark uses it only for local inference, not for creating or distributing derivative weights.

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

The previous matched FLEURS attempt in [workflow 52553847185](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52553847185) did not reach IndicConformer inference because a baseline dependency was missing. The current shared benchmark path is prepared to compare 30 clips each in Assamese, Bengali and Odia against the SOVEREIGN upstream INT4 baseline. This is a 90-clip diagnostic, not a statistical promotion benchmark. **No WER/CER result is claimed** for the 120M model until a successful inference run completes. Even after inference succeeds, do not use its hypotheses as training pseudo-labels for a distributable student until checkpoint licensing is reconciled.

The comparison is a read-speech validation screen, not conversational or speaker-disjoint evidence. The full-language release decision still requires:
- matched 120M vs 600M CTC/RNNT and Pravega accuracy;
- per-language accuracy and confidence intervals;
- model file size, peak RSS and CPU latency on an ordinary Windows laptop;
- natural and code-mixed speech evaluation on multi-speaker data.

## Product decision

The 120M model is a promising low-parameter alternative, but it is **not yet the default SOVEREIGN model**. It is one model per language rather than a single multilingual weight set, so the current download footprint is about 470 MB for each language used. The active runtime keeps only one language model resident. Actual end-user memory, latency and accuracy must be measured before describing it as suitable for every ordinary CPU.

SOVEREIGN's evidence-based preview mode `indiccontext-preview` remains separate: RNNT for Bengali/Hindi and Pravega fallback for Assamese/Odia based on the speaker-clustered three-language code-mix pilot. The 120M model has not yet been included in that route.
