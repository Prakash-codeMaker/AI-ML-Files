# SOVEREIGN Micro — free CPU CTC distillation pilot

**Status:** isolated feasibility branch; separate from the Zapformer-v10/TDT Micro-v0 target.

## Why this branch exists

The intended Micro-v0 student uses the upstream TinyASR Zapformer/TDT training stack. That stack expects CUDA, k2/icefall and upstream custom training components. A free GitHub CPU runner cannot honestly be described as executing that recipe.

This branch therefore adds a small, executable CTC baseline to test the data path and produce a genuine trained student artifact without paid compute. It is not a substitute for Micro-v0 and will not replace it.

## Experiment

- Source: pinned google/fleurs revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd, CC-BY-4.0.
- Training: TRAIN split only, Assamese, Bengali, Hindi and Odia.
- Gold pool: 48 human-transcribed clips per language.
- Pseudo pool: a separate 48 TRAIN clips per language. Their references are withheld from the teacher routine and optimizer.
- Teachers: pinned TinyASR INT4 pack and SOVEREIGN Pravega beam+LM.
- Pseudo acceptance: normalized character edit similarity of at least 0.88.
- Gold/pseudo sampling weight: 70:30.
- Development: 24 clips per language from VALIDATION only.
- Publisher TEST is never loaded.
- Architecture: 80-bin log-mel front end, two-layer bidirectional GRU and character CTC head.
- Compute: free public GitHub CPU runner only.

The FLEURS dataset description states that TRAIN speakers differ from DEV/TEST speakers. The converted schema used here does not expose stable speaker IDs, so no speaker-cluster bootstrap claim is made. This is a small scripted-speech feasibility test, not conversational evaluation.

## Outputs and privacy

The workflow uploads only:
- The actual trained CPU CTC checkpoint.
- Aggregate metrics, training loss, parameter count and actual checkpoint bytes.
- Per-language counts and pseudo-label quality measured against hidden TRAIN references after teacher inference.

Audio, transcripts, per-record predictions and source manifests remain on the ephemeral runner and are not uploaded. The protected IndicConformer checkpoint and default SOVEREIGN route are not touched.

## Promotion boundary

This pilot does not produce a TinyASR-compatible TZF export or an INT4 model. Its purpose is to answer:
1. Can the public CPU path execute the complete teacher-consensus-to-student-training loop?
2. How noisy are teacher-consensus labels on hidden TRAIN references?
3. What are the actual CTC student WER/CER results on the separate FLEURS VALIDATION split?
4. What are the measured parameter count and checkpoint bytes?

A poor result is still a useful feasibility result. No claim that it beats TinyASR is made in advance. The Zapformer/TDT Micro-v0 still requires its upstream CUDA training environment and a larger speaker-diverse gold/unlabelled speech source.


## First completed CPU training result — 30 December 2026

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52715511879  
Aggregate metrics + checkpoint artifact: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52715511879/artifacts/18228365818

- Actual training completed on free GitHub-hosted CPU: 160 optimizer updates, 4 threads, approximately 1,798 seconds.
- Gold TRAIN: 192 clips (48/language).
- Separate pseudo TRAIN pool: 192 clips; teacher consensus accepted 159 (Assamese 41, Bengali 43, Hindi 37, Odia 38). Hidden TRAIN references were inspected only after label acceptance to audit teacher quality; aggregate teacher WER on accepted pseudo items was about 9.9–18.0% by language.
- VALIDATION: 96 clips (24/language). Publisher TEST was not accessed.
- Checkpoint: 559,957 parameters, 2,250,384 bytes (2.1461 MiB). No INT4/TZF export.
- Training loss first-10 mean: 22.54; last-10 mean: 4.32; minimum: 4.22.

### First validation result — student not usable yet

| Candidate | Macro WER | Macro grapheme CER |
|---|---:|---:|
| Pravega beam | 18.15% | 7.23% |
| TinyASR INT4 | 15.21% | 5.78% |
| Micro CTC student | **100.00%** | **100.00%** |

The student scored 100% WER and grapheme CER in all four languages on the 96-clip DEV sample despite the decreasing training loss. This is a failed quality result, not a promotion candidate. The artifact contains aggregate metrics and the checkpoint only; it does not contain hypotheses or audio. The available aggregate result does not, by itself, prove whether this is blank collapse, an output/vocabulary issue, or severe generalization failure.

### Follow-up diagnostic run

A separate rerun has been configured for 640 updates with a staged learning-rate reduction. It adds aggregate-only CTC decoding diagnostics (blank-frame fraction, nonblank frames, unique nonblank labels and predicted/reference grapheme-length ratio) to help distinguish decoder collapse from generalization failure. The original completed checkpoint remains preserved as an experiment artifact; no main model or default route is changed.

The follow-up must pass tests and produce validation metrics before the student can be considered useful. This feasibility baseline remains distinct from the intended Zapformer-v10/TDT Micro-v0 training path.


## Second training run — blank-collapse diagnosis — 30 December 2026

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52721041457  
Checkpoint + aggregate artifact: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52721041457/artifacts/18239192156

The 640-update follow-up completed successfully on the free four-thread CPU runner in 7,264.71 seconds (~2.02 hours). Loss first-10 mean was 22.54, last-10 mean 3.80, minimum 3.61. Despite the lower loss, the student again scored 100.00% macro WER and grapheme CER on the same 96-clip FLEURS VALIDATION set.

The aggregate decoder diagnostics now establish the immediate failure mode: in Assamese, Bengali, Hindi and Odia, mean blank-frame fraction was 1.0; mean nonblank frame count was 0; unique nonblank label count was 0; and predicted/reference grapheme ratio was 0. The student emitted only CTC blank frames on the entire validation sample. The classifier's learned blank bias is not itself unusually large, so a bias-only adjustment is not justified by this checkpoint.

This is a confirmed CTC blank-collapse failure. Extending the same training recipe from 160 to 640 updates did not fix it. Do not simply increase updates again or promote this model.

### Gold TRAIN versus VALIDATION audit

A separate diagnostic workflow (#52749320766) loads this exact checkpoint and re-evaluates only the same 48 gold TRAIN clips and 24 VALIDATION clips per language. The audit will compare split-level WER/CER, blank frame rate, nonblank activity, posterior blank probability, frame entropy and top-1 token distribution. It uploads aggregate-only results. Publisher TEST is never loaded. This audit is intended to determine whether the CTC setup cannot fit even the training subset or whether a train/development generalization gap is the primary failure.

### Completed gold TRAIN versus VALIDATION audit — 30 December 2026

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52749320766  
Aggregate-only artifact: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52749320766/artifacts/18241025867

The exact 640-update checkpoint was evaluated on the same deterministic FLEURS samples used in the original experiment:

| Split | Clips | Macro WER | Macro grapheme CER | Mean blank posterior | Mean frame entropy |
|---|---:|---:|---:|---:|---:|
| Gold TRAIN | 192 (48/language) | 100.00% | 100.00% | 0.9079 | 0.657 nats |
| VALIDATION | 96 (24/language) | 100.00% | 100.00% | 0.9093 | 0.654 nats |

On gold TRAIN, all 235,960 evaluated frames had blank as top-1; on VALIDATION, all 112,350 frames did too. Every language on both splits had 100% blank top-1 frames, zero nonblank frames and zero predicted graphemes.

This is not a validation-only generalization gap. The CTC student does not fit even this small gold TRAIN subset and has converged to a blank-dominated solution. A further long run with only a larger update count is not justified. The classifier's scalar blank bias is not unusually high; a bias-only adjustment is unsupported.

The next controlled check is a gold-only tiny-set overfit sanity test (four TRAIN clips per language). Its purpose is to determine whether this CTC implementation can learn any nonblank alignment when given repeated exposure to a very small fixed set. If that fails, stop this from-scratch CTC line and focus effort on a pretrained acoustic encoder or the intended upstream Zapformer-v10/TDT training stack.

The fixed-set overfit probe has now been added to the aggregate audit script. Workflow #52749853828 is running. It trains the same small CTC architecture from scratch on exactly four gold FLEURS TRAIN clips per language (16 total), repeatedly in fixed language-specific batches for 640 updates. Its only purpose is to test whether this model/loss/optimizer setup can emit any nonblank output when the examples are repeatedly presented. It is not a benchmark, uses no VALIDATION/TEST data for loss, and uploads aggregate metrics only.

## Final gold-only overfit check — 30 December 2026

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52749853828  
Aggregate-only artifact: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52749853828/artifacts/18241549833

The last controlled test repeatedly optimized the same BiGRU/CTC architecture on just 16 human-labelled TRAIN examples (four per language) for 640 updates. Loss decreased from 24.31 (first 10 updates) to 3.08 (last 10), with minimum 3.00. Yet the 16-clip gold-only evaluation had 100.00% macro WER and 99.34% grapheme CER. The blank class remained top-1 for 99.94% of frames (18,971/18,982); only a handful of isolated nonblank frames appeared.

Combined with the 100% blank top-1 result on all 192 gold TRAIN clips and 96 VALIDATION clips from the same 640-update checkpoint, this closes the CTC line as a failed negative control. Do not try another update-count/blank-bias/CTC hyperparameter sweep. Preserve the experiment record, and focus new student work on the separate upstream Zapformer-v10/TDT transducer architecture.
