# SOVEREIGN Bhojpuri — dev-selected Whisper decoder sweep

**Date:** 2 January 2027  
**Status:** completed successfully — inference-time decoding experiment only  
**Workflow:** [GitHub Actions run 53279226265](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53279226265)  
**Artifact:** [SOVEREIGN-Bhojpuri-Whisper-Decoder-Sweep](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53279226265/artifacts/18459302596)

## Purpose

Test whether beam search reduces transcription errors on the 500-clip pilot using a separate Transformers/PyTorch Whisper-small Bhojpuri checkpoint. The beam count was selected entirely on the 51 development utterances (22 speakers). The selected configuration was then evaluated once on the 49-utterance held-out test set (27 speakers); dev/test speaker overlap was zero.

## Dev-only leaderboard

| Beams | Micro WER | Macro WER | Micro CER | Macro CER | Inference seconds |
|---:|---:|---:|---:|---:|---:|
| 1 | 60.13% | 64.42% | 34.07% | 38.95% | 231.82 |
| 2 | 58.66% | 63.25% | 33.48% | 38.68% | 394.92 |
| 4 | **58.42%** | **62.66%** | **33.30%** | **38.26%** | 595.37 |

All dev settings scored the same 50 scorable utterances; one annotation-only reference was excluded.

The declared rule selected four beams because it produced the lowest dev micro-WER, using macro-WER and CER as tie-breakers. The difference between two and four beams was only **0.25 percentage points of dev micro-WER**, while four beams took about **1.51×** as long as two beams on this CPU run. This small pilot does not establish that the extra latency is worthwhile in production.

## One-shot held-out test result

The selected four-beam setting was run once on the untouched test speakers.

| Metric | Estimate | 95% speaker-cluster bootstrap CI |
|---|---:|---:|
| Micro WER | **59.87%** | 54.40–65.72% |
| Macro WER | 63.62% | 57.53–70.40% |
| Micro CER | **36.25%** | 31.28–41.15% |
| Macro CER | 38.65% | 33.44–44.21% |

Test cohort: 49 utterances, 48 scorable references, 27 speakers. The single annotation-only reference was retained but excluded from WER/CER. Bootstrap intervals use 10,000 whole-speaker resamples with seed `20270102`.

## Exact model identity

- Model: [Aditya109/whisper-small-bhojpuri-merged](https://huggingface.co/Aditya109/whisper-small-bhojpuri-merged)
- Pinned revision: `d39a21ba0f590aaba280da8bf92ca84af894da80`
- Runtime: Transformers 4.57.1 / PyTorch CPU
- Language argument: `hi`
- Candidates: 1, 2 and 4 beams; deterministic generation; max 200 new tokens.

The checkpoint's legacy tokenizer metadata was handled in a local cache copy. Token IDs, model weights and vocabulary files were not rewritten.

## Critical comparability note

This decoder sweep used **Aditya109/whisper-small-bhojpuri-merged**, whereas the 5,000-clip independent evaluation used **OpenVoiceOS-Model-Exports/whisper-small-bhojpuri-onnx** in int8 ONNX form. These are different checkpoint exports and runtimes. Their results must not be interpreted as an isolated beam-search comparison or as evidence that one checkpoint is better than the other.

The sweep is also inference-time decoding optimization, not fine-tuning. No new SOVEREIGN model weights were created.

## Reproducibility

The artifact contains the full dev predictions for all three beam settings, the one-shot test predictions and `summary.json`. No WAV audio is included.
