# Bhojpuri domain adaptation plan for SOVEREIGN ASR

**Status: data and training plan only. No SOVEREIGN fine-tuned weights have been created.**

## Why Bhojpuri is the first target

The Saaras v4 public language list has 22 Indian languages plus English and does not list Bhojpuri. Indic-Transcribe Core lists Bhojpuri (\`bho\`) and Bhili (\`bhb\`). This is a potential coverage lead, not a like-for-like WER comparison: an unlisted Sarvam language must be marked "not listed / unsupported", not assigned an invented error rate.

For a genuine quality win on a supported language, benchmark Saaras v4 separately on the common language slice. For Bhojpuri, focus on a robust open model and collect an independent, speaker-disjoint test set.

## Verified candidate data source

AI4Bharat \`Rural_Women_ASR_v2\` is a large speech corpus for rural Hindi and Bhojpuri:
- 64,443 total examples: 30,827 Hindi and 33,616 Bhojpuri.
- Field recordings via mobile phones; 48 kHz WAV; human-verified transcripts.
- Metadata includes \`speaker_id\`, \`verbatim\`, \`normalized\`, \`text\`, scenario, district and verification report.
- Dataset license shown as CC-BY-4.0; attribution and paper citation are required.

Dataset card: https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2
Paper: https://arxiv.org/abs/2506.09653

The page lists language subsets rather than an existing train/dev/test split. We must create splits ourselves using \`speaker_id\` groups, deduplicate near-duplicate clips, and never split segments from the same speaker across partitions. The dataset contains multiple segments per recording/speaker and includes read and extempore scenarios; keep these strata visible in reports.

## Proposed split and evaluation protocol

1. Build a metadata-only inventory first: row count, duration, sample rate, speaker counts, missing audio/text, per-speaker clip counts, source and language.
2. Resolve transcript policy with a manual review sample. The model produces native-script output and the fine-tuning toolkit refuses guessed ITN/romanized targets. Keep original raw text and a separately approved target with an edit trace; do not blindly train on bracketed English expansions or annotation tags.
3. Split by speaker, not by row: 80% train, 10% dev, 10% held-out test as a starting point, stratified as far as possible by district and scenario. Persist the speaker-to-split map and hashes before any training. Do not use the test set for adaptation, prompts or model selection.
4. Use the official AI4Bharat \`indic-transcribe-core-finetune\` toolkit's \`itdb\` data validation and back-half gates. Keep its fresh PASS attestation, tokenizer hash and split manifests. Do not write an ad hoc trainer.
5. Evaluate the frozen Core checkpoint before fine-tuning. Then compare Core base vs adapter against the exact held-out test. Add other languages to retained-language evaluation to detect catastrophic forgetting.
6. Evaluate on the same held-out recordings using native-script WER/CER, paired bootstrap intervals, and qualitative error categories. Report read vs extempore, district/region and duration strata separately.

## Training is not currently executable on the free CPU runtime

The official toolkit says its CPU-only mode supports data preparation, tests, data gates, config validation and \`itf train --dry-run\`; the actual \`itf train\` command requires an NVIDIA GPU and refuses CPU execution. Its published smoke evidence includes an H100 and a 16 GB RTX 3080 laptop run for short adapter tests, but that is not a promise that every free GPU runtime has sufficient memory.

Official training toolkit: https://github.com/AI4Bharat/indic-transcribe-core-finetune

Use the toolkit's documented pinned environment and supported training recipe. Start with \`adapter_linear\` and a small smoke run only after a free NVIDIA GPU is actually available. Save checkpoints durably; do not request a paid GPU or assume a free quota exists.

## License / hosting gate

The Core model uses the Indic Open Model License and is based on NVIDIA Canary 1B v2, which has its own terms. The Core model card says derivatives inherit the same license and hosting it as a service for others requires written sign-off except for specified exceptions. Check the exact full license and NVIDIA base-model terms before training, redistribution or deployment. The data is separately CC-BY-4.0 and must retain attribution. These licenses are independent.

## Success criteria

- At least 300 held-out Bhojpuri clips from speakers never seen in training (larger is preferable).
- Model, data, tokenizer and training revisions/hashes fixed and recorded.
- Core base vs adapted checkpoint scored with the same native-script normalizer and bootstrap method.
- No speaker leakage, duplicate leakage or training/test transcript contamination.
- Retained-language scores show no material regression on the languages promised by the adapted release.
- Publish exact data statement, compute, licenses, per-stratum WER/CER, latency and limitations.

Only after the above gates pass can we claim a Bhojpuri-specific improvement. Do not claim that this makes SOVEREIGN ASR broadly better than Saaras v4 across supported languages.
