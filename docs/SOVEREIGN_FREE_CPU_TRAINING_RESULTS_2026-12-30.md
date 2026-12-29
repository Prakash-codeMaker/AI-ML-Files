# SOVEREIGN — Free CPU training experiments

Date: 30 December 2026 (Asia/Kolkata)

## Run A — IndicConformer 600M CTC-head adaptation

- Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52585620887
- Pull request: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/14
- Base: official AI4Bharat IndicConformer 600M Hybrid RNNT/CTC checkpoint
- Base SHA-256: `5d33cd4c21b5ec60c51e292b9d8af065b67ad1e80135266a0546ec5c60148426`
- Hardware: free GitHub-hosted Linux CPU runner
- Updates: 100, completed
- Trainable parameters: 5,773,825 (CTC decoder/head only)
- Frozen parameters: 622,608,534
- FLEURS14 data: 448 TRAIN / 224 DEV (32 / 16 per language)
- Mean DEV CTC loss: 2.0691452723 before → 2.0657648622 after
- Improvement: approximately 0.16%; small and not a transcription-accuracy result
- All 224 DEV examples had valid CTC alignments.
- 775 historical validation exposure hashes and 200 historical publisher TEST hashes were excluded.
- Publisher TEST was not accessed.
- Adapter SHA-256: `59cf6dd95fd31a939c38e757c0df4c0162d80e3e4d9889cc7d6f0c691b56c85c`

This is a real optimizer update on the 600M checkpoint, but not full fine-tuning: the encoder and RNNT path remain unchanged. CTC loss is not WER/CER. The saved adapter is not a standalone model or a promoted release.

## Run B — Whisper-Tiny four-language fine-tuning

- Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52583928144
- Pull request: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/13
- Base: `openai/whisper-tiny`, pinned revision `169d4a4341b33bc18d8881c4b69c2e104e1cc0af` (37.8M parameters)
- Languages: Assamese, Bengali, Hindi, Odia
- Updates: 320, completed
- TRAIN/DEV: 256 / 64 clips per language (1,024 TRAIN; 256 DEV total)
- Macro WER: 119.335909% → 93.164029% (-26.171881 percentage points)
- Macro CER: 147.536340% → 76.719153% (-70.817188 percentage points)
- Micro WER: 118.909306% → 92.234736%
- Micro CER: 147.556217% → 76.773797%
- Publisher TEST was not accessed.

This is a clear learning signal but absolute WER remains very high; it is not deployment-ready. Odia uses a newly added `<|or|>` token initialized during tokenizer/model resize and is not a pretrained Whisper language token. The run is not a competitor-superiority claim.

## Expanded follow-up runs

- 600M CTC-head v2: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52590332676 — 64 TRAIN and 32 DEV examples per language, 500 updates, with greedy-decoded WER/CER added to DEV evaluation. Status was pending at report creation.
- Whisper-Tiny v2: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52590394841 — 512 TRAIN and 128 DEV clips per language, 640 updates. The training stage was active at report creation.

## Scientific boundary

Both completed runs use public FLEURS publisher TRAIN/VALIDATION splits and the frozen historical exposure ledger. These small read-speech experiments do not establish speaker-cluster confidence intervals, conversational/code-switch robustness, or all-22-language performance. Do not replace the protected 600M base or promote either candidate without independent locked evaluation and broader data.
