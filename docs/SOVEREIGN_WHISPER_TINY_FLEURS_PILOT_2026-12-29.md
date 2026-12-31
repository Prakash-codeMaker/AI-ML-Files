# SOVEREIGN Whisper-Tiny four-language training pilot

**Status:** isolated experimental candidate; CPU training is initiated by the branch workflow.  
**Languages:** Assamese, Bengali, Hindi, Odia.  
**Purpose:** prove the end-to-end ability to fine-tune a permissively licensed multilingual speech model using public, publisher speaker-separated training/development splits without gated datasets or paid compute.

## Why this path

- `openai/whisper-tiny` is public, ungated, Apache-2.0 and approximately 37.8M parameters.
- The pinned FLEURS dataset revision is public and declared CC-BY-4.0.
- FLEURS documents that publisher TRAIN speakers differ from DEV/TEST speakers.
- SOVEREIGN previously exposed 30 FLEURS validation examples per target language. This pilot reconstructs the exact deterministic selection from the existing benchmark and excludes those sample IDs from its DEV selection.
- Publisher TEST is never loaded.
- Whisper-Tiny's native language inventory includes Assamese, Bengali and Hindi but not Oriya/Odia. This pilot adds an experimental `<|or|>` language token and trains it from Odia TRAIN examples. The added embedding is initialized by the Transformers resize path, not pretrained; this extension is not presumed to work and must be assessed separately.

## Frozen sources

| Source | Revision | Declared license | Use |
|---|---|---|---|
| `openai/whisper-tiny` | `169d4a4341b33bc18d8881c4b69c2e104e1cc0af` | Apache-2.0 | Initialisation |
| `google/fleurs` | `70bb2e84b976b7e960aa89f1c648e09c59f894dd` | CC-BY-4.0 | TRAIN and unexposed publisher VALIDATION only |

Retain dataset attribution and citation in any redistribution. This candidate is not a production release.

## Protocol

1. Stream only the four FLEURS `train` configurations.
2. Deterministically sample 64 clips per language for this CPU smoke run.
3. Reproduce and exclude the prior 30-per-language validation sample by the same reservoir algorithm and seed used by the existing SOVEREIGN benchmark.
4. Select 16 additional clips per language from the remaining publisher validation records.
5. Train one multilingual Whisper-Tiny model with a batch containing one example per language per update (80 updates).
6. Evaluate the same unexposed DEV clips before and after fine-tuning.
7. Record macro/micro WER/CER and per-language results. Do not read publisher TEST.
8. Save the candidate model and attribution with numerical metrics only; no audio, source transcripts, hypotheses, or speaker metadata are uploaded. Macro metrics are withheld unless all four languages are present; covered-language macro is labelled separately.

## Important limitations

- This is a small read-speech fine-tuning smoke test, not a natural-conversation benchmark.
- The FLEURS converted schema does not expose usable speaker identifiers. The protocol relies on the publisher's documented speaker-separated splits; it does not claim a SOVEREIGN-level speaker-cluster bootstrap.
- The Odia token is newly added and initialized through the Transformers embedding-resize path before this run; it is not pretrained. Odia must be reported separately and cannot be assumed to match the pretrained languages.
- Whisper-Tiny is a 37.8M-parameter starter/student candidate, not the selected high-accuracy all-22-language foundation.
- No comparison with Sarvam, Gemini, SraVaani or Indic-Transcribe is implied by this pilot. Same-audio comparisons are a separate gate.
- No claim of accuracy improvement is valid unless the measured DEV report shows it. Even then, the result is internal development evidence, not final TEST evidence.

## Next decision

Promote this candidate only if fine-tuning improves macro and per-language error on the untouched DEV portion without a material regression in any language. Otherwise diagnose script-token learning, data quantity, decoding and the Odia extension separately. The final model search remains open to hybrid CTC/RNNT/TDT architectures and larger legally usable multilingual backbones.
