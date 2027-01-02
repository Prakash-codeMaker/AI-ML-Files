# SOVEREIGN Bhojpuri transcript QA — refined results

**Date:** 2 January 2027  
**Workflow:** [run 53298030485](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53298030485)  
**Artifact:** `SOVEREIGN-Bhojpuri-Transcript-QA` (retained until 16 January 2027)  
**Status:** automated train/dev audit completed; human decisions pending; no training run.

## Cohort remains speaker-disjoint

| Partition | Clips | Speakers | Audio |
|---|---:|---:|---:|
| Train | 4,002 | 264 | 10.0113 h |
| Dev | 491 | 31 | 1.1177 h |
| Sealed test | 507 | 30 | 1.1703 h |
| Total | 5,000 | 325 | 12.2993 h |

The train and dev partitions are used for transcript QA. The test manifest, test transcripts and test WAVs were not opened by the QA script. The splitter remains explicitly provisional; the official tokenizer-aware `itdb` attestation has not run.

## Automated transcript-screen result

| Partition | Inputs | Low-risk candidates | Review queue | Candidate share |
|---|---:|---:|---:|---:|
| Train | 4,002 | 1,602 | 2,400 | 40.03% |
| Dev | 491 | 232 | 259 | 47.25% |

Low-risk candidate audio: 3.1815 h of 10.0113 train hours (31.78%); 0.4269 h of 1.1177 dev hours (38.20%). These candidates have no detected rule-based flags, but have not all been manually re-listened or certified.

No human review decisions were applied. All 2,659 flagged rows remain excluded from the generated train/dev candidate manifests until an explicit decision is recorded.

## Corrected script classification

The initial audit counted Latin letters inside angle-tag names such as `<Persistent-noise-start>` as possible spoken Latin. The refined script first removes angle-tag text from the script check, then distinguishes square-bracketed Latin terms from Latin letters outside both regions.

Overlapping flag counts:

| Reason | Train | Dev | Total |
|---|---:|---:|---:|
| Angle-bracket annotation markup | 1,413 | 168 | 1,581 |
| Latin terms inside square brackets | 1,530 | 138 | 1,668 |
| Latin outside angle tags and square brackets | 7 | 0 | 7 |
| Very short target | 58 | 10 | 68 |
| Annotation-only / no lexical target after tags | 16 | 1 | 17 |
| Numeric token | 1 | 0 | 1 |

The reason counts overlap and must not be summed. Exact review-order buckets are disjoint:

| Priority | Review grouping | Train | Dev | Total |
|---|---|---:|---:|---:|
| P1 | Bracketed Latin only | 943 | 82 | 1,025 |
| P2 | Angle-tag annotation only | 807 | 111 | 918 |
| P3 | Both bracketed Latin and angle tags | 584 | 56 | 640 |
| P4 | Latin outside both regions | 7 | 0 | 7 |
| P5 | Short, annotation-only, numeric or other edge case | 59 | 10 | 69 |
| | **Total flagged** | **2,400** | **259** | **2,659** |

## What the script does — and does not do

- Raw source text is preserved.
- The proposed angle-tag-stripped text is shown only as a review aid; it is not automatically applied to training targets.
- Bracketed English forms are not silently removed, treated as spoken, or treated as non-spoken.
- Latin outside square brackets and angle-tag annotations is kept as a separate review reason.
- `APPROVE` requires a complete human-entered `approved_text`; `REJECT` requires an empty approved target.
- Unknown IDs, duplicate decisions and approval rows without an approved target are rejected by the decision loader.

The public dataset card describes `text` as chunk-level transcription and calls the transcripts human-verified. The paper describes a two-tier annotation process developed with Bhojpuri experts. Neither public source documents the square-bracket convention, and the public Sruti README's link to the transcription-guidelines document remains a placeholder. Do not invent the missing rule.

## Training readiness and remaining gate

The conservative candidate manifests satisfy the trainer's minimum thresholds (1,602 train rows; 232 dev rows). They contain 3.61 hours of candidate audio combined; the remainder stays quarantined pending review.

The GPU-only LoRA trainer is prepared but has not run. It requires a self-hosted NVIDIA runner with at least 16 GiB VRAM and explicit manual confirmation. No paid GPU was started. No SOVEREIGN fine-tuned weights exist yet.

## Reproduction

- QA auditor: `audit_bhojpuri_transcripts.py`
- Reviewer guide: `BHOJPURI_TRANSCRIPT_REVIEWER_GUIDE.md`
- Human review pack: [SOVEREIGN Bhojpuri review pack](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53298030485)
- Fine-tuning handoff: `BHOJPURI_LORA_TRAINING_HANDOFF.md`

Dataset: https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2  
Paper: https://arxiv.org/abs/2506.09653  
License: CC-BY-4.0; preserve attribution and paper citation.
