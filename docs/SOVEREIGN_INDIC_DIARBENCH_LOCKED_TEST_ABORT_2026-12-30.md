# SOVEREIGN Indic DiarBench one-time locked evaluation — abort report

**Run:** [GitHub Actions 52805201385](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52805201385)  
**Source commit:** `9e3e4e4a89e78775c33c3cb886459f4033383293`  
**Dataset:** `sarvamai/indic-diarbench`  
**Pinned revision:** `2edac741ebf5aa3b669dfef9a584ddb344d210e4`  
**Split:** `test`  
**License declared by dataset card:** CC BY 4.0  
**Outcome:** aborted in schema/value validation before any ASR inference; no WER/CER result exists.

## Execution facts

All four language jobs successfully installed their pinned CPU dependencies, asserted CPU-only PyTorch, compiled the frozen evaluator and merger, and passed the synthetic-silence model-cache preflight. Every ONNX session in those preflights used `CPUExecutionProvider`.

Each language job then opened its pinned publisher TEST configuration. The frozen row validator rejected an annotation because a segment had invalid time bounds:

| Language | Local segment index reported | Result |
|---|---:|---|
| Assamese | 86 | validation failed |
| Bengali | 31 | validation failed |
| Hindi | 42 | validation failed |
| Odia | 195 | validation failed |

These are segment indices local to the failing transcript row, not globally identifying dataset references. No transcript text, sample ID, recording ID, speaker ID, audio, or model hypothesis is reproduced in this report.

## What did and did not happen

- The four TEST configurations were accessed; treat this one-time public test attempt as **consumed** for SOVEREIGN.
- The failure arose inside `contract_validate_row` / `validate_segments`, called before audio decoding for the row that failed.
- No language shard completed loading its entire dataset stream. Consequently, `iter_locked_samples` never returned and the ASR scoring function was never called.
- **No ASR inference was run and no WER, CER, latency, RTF, or recording-cluster confidence interval was produced.**
- Earlier rows in each streaming shard may have been read and some audio decoded into temporary runner storage before the failing row; no audio or transcript artifacts were uploaded. No hosted transcription API or paid inference endpoint was used.
- No training, fine-tuning, pseudo-labelling, model selection, calibration, routing, or decoding changes were performed using these test annotations.

## Decision

Do **not** patch the contract to silently drop these segments, relax time bounds after observing the TEST rows, or rerun this same split/revision. Doing so would turn a frozen external test into a post-hoc development set and invalidate the intended locked-evaluation claim.

The result is a **dataset-contract failure**, not a model failure and not evidence about ASR quality. The third-party Pravega and IndicConformer checkpoints received no real-speech evaluation from this run.

A future attempt needs a genuinely separate, lawful natural-speech DEV/evaluation source or a new upstream-corrected dataset release with a newly frozen protocol. A corrected revision must be treated as a distinct dataset snapshot and reviewed before any further test access. Until then, the four-language natural-speech frontier remains unmeasured by this attempt.

## Attribution

Mehendale et al., *Indic DiarBench: A Multilingual Joint Diarization and ASR Benchmark for Indian Languages*, Interspeech 2026, DOI `10.21437/Interspeech.2026-2484`. Dataset card declares CC BY 4.0; preserve the original dataset attribution in any future approved use.
