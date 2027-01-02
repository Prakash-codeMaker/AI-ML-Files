# Bhojpuri transcript QA and LoRA training handoff

**Status:** QA code and GPU-only training recipe are committed. No fine-tuning job has been started and no new model weights exist yet.

## 1. Dataset and split that this pipeline rebuilds

The source is AI4Bharat Rural Women ASR v2, Bhojpuri, CC-BY-4.0. The exporter uses the chunk-aligned `text` field and preserves speaker IDs. It rebuilds the 5,000-clip cohort with seed `20270103`, excluding all 214 speakers from the original 500-clip pilot.

| Partition | Clips | Speakers | Audio |
|---|---:|---:|---:|
| Train | 4,002 | 264 | 10.01 h |
| Dev | 491 | 31 | 1.12 h |
| Test | 507 | 30 | 1.17 h |

The existing 5k evaluation verified zero speaker overlap with the original pilot and speaker-disjoint train/dev/test partitions. The held-out test set must not be used for transcript cleanup, training or model selection.

## 2. Conservative transcript screening

Run `.github/workflows/bhojpuri-transcript-qa.yml` on the challenge branch. It reconstructs the cohort and inspects train/dev only. The test manifest and test transcripts are not supplied to the QA program.

The screen flags:
- annotation tags such as `<inhaling>` and `<unintelligible>`;
- Latin-script fragments / likely code-switching;
- numeric tokens;
- non-Devanagari script letters;
- empty, annotation-only, very short or unusually long targets;
- long repeated-character runs and unusual Unicode.

It produces:
- `train_ready.jsonl` — unflagged or explicitly approved targets, raw transcript preserved in `source_text_raw`;
- `dev_reviewed_candidates.jsonl` — same conservative policy for the development set;
- `review_queue.csv` — flagged examples and a proposal column for human review;
- `review_decisions_template.csv` — blank approval template;
- `audit_all_train_dev.csv` and `qa_summary.json` — audit trail and counts.

**Automatic screening is not a Bhojpuri linguistic review.** A row with no flags is a low-risk candidate, not a manually adjudicated transcript. The program never applies the proposed tag stripping, transliteration or orthographic changes automatically.

## 3. Human-review decision process

Download the `SOVEREIGN-Bhojpuri-Transcript-QA` artifact from the completed transcript-QA workflow. Review the rows in `review_queue.csv` with a fluent Bhojpuri reviewer. For each row in `review_decisions_template.csv`, set:
- `APPROVE` and provide the exact human-approved `approved_text`; or
- `REJECT` and leave `approved_text` blank.

Do not auto-convert English words, digits, names, dialect forms or Devanagari spellings. Preserve legitimate code-switching when the reviewer confirms that it is actually spoken. Keep the original `raw_text` unchanged; the decision file records the approved training target separately.

Commit the completed file as:

```text
data/bhojpuri_qa/review_decisions.csv
```

The next QA or GPU training workflow will apply only these explicit decisions. Pending and rejected rows remain out of the training manifest.

## 4. Fine-tuning recipe

Trainer: `experiments/sovereign_asr_release/finetune_bhojpuri_lora.py`

- Base checkpoint: `Aditya109/whisper-small-bhojpuri-merged`
- Pinned revision: `d39a21ba0f590aaba280da8bf92ca84af894da80`
- Fine-tuning: PEFT LoRA, rank 16, alpha 32, dropout 0.05, query/value projections
- Initial setup: 3 epochs, batch size 2, gradient accumulation 8, learning rate (2\times10^{-5})
- Selection: development WER only; best adapter checkpoint retained
- Minimum GPU memory: 16 GiB
- Trainer arguments accept train and dev manifests only. There is no test-manifest argument.

Run the workflow `.github/workflows/bhojpuri-lora-finetune-self-hosted.yml` only after a self-hosted GitHub Actions runner with labels `self-hosted, linux, x64, gpu` is configured. Its `confirm_start` input defaults to false. The job checks `nvidia-smi` and refuses to train with less than 16 GiB VRAM.

This design intentionally does not launch a paid hosted GPU or use the free GitHub CPU runner for fine-tuning. A local/self-hosted NVIDIA GPU must be available before training can actually run.

## 5. Evaluation and claim boundaries

After training, evaluate the saved adapter on the sealed 507-clip test partition in a separate job. Compare the adapted model with the frozen base checkpoint on the same files, same scorer and same speaker groups. Do not use the test result to change training hyperparameters or select an adapter. Report WER/CER and whole-speaker bootstrap intervals, plus read/extempore and district breakdowns.

The previous OpenVoiceOS ONNX score (56.34% micro WER / 32.41% micro CER on the 503 scorable test clips) is an external inference-only baseline, not a trained SOVEREIGN result. The fine-tuning checkpoint is a different export from the ONNX baseline; comparisons must record exact model identity and runtime.

## 6. Reproduction and licensing

- Dataset: https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2
- Dataset paper: https://arxiv.org/abs/2506.09653
- Base model: https://huggingface.co/Aditya109/whisper-small-bhojpuri-merged
- Project: https://github.com/Prakash-codeMaker/AI-ML-Files/tree/sovereign-asr-saaras-challenge-2027-01-02

The dataset and base model are marked CC-BY-4.0 in their public metadata. Preserve dataset and model attribution and inspect the full terms before redistributing adapters or checkpoints.

## Latest transcript QA status (2 January 2027)

The refined QA workflow [run 53298030485](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53298030485) completed successfully. It produced 1,602 low-risk train candidates from 4,002 rows and 232 low-risk dev candidates from 491 rows. The remaining 2,659 train/dev rows are held for audio-based human review. The candidate manifests contain 3.61 hours of audio in total. No human decisions have been applied, and the 507-clip test partition remains unopened.

The refined auditor distinguishes bracketed Latin glosses from genuine Latin outside square brackets and angle-tag annotations. See [the complete QA results](BHOJPURI_TRANSCRIPT_QA_RESULTS_2027-01-02.md) and [reviewer guide](BHOJPURI_TRANSCRIPT_REVIEWER_GUIDE.md). The minimum row thresholds in the trainer are satisfied, but training still requires an authorized self-hosted NVIDIA GPU runner with at least 16 GiB VRAM and explicit confirmation.
