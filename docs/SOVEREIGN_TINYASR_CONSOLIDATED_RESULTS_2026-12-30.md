# SOVEREIGN TinyASR — Consolidated Evidence Snapshot
Date: 2026-12-30
Scope: research-only evidence associated with PR #17 and the isolated TinyASR challenger branch.

## Executive decision

TinyASR INT4 is a strong **research challenger** for Assamese, Bengali, Hindi and Odia on CPU. The strongest speaker-aware read-speech evidence is now the expanded 454-clip Common Voice 19 sample across 287 speakers: macro WER improves by 4.41 percentage points, with a recording-independent-by-speaker cluster bootstrap 95% CI of 2.64–6.38 points. The evidence still does not establish natural conversation, noisy-field, streaming, or training-speaker-disjoint generalization. TinyASR must remain non-default and research-only.

No TinyASR fine-tuning, optimizer updates, student checkpoint, or production promotion is claimed in this snapshot.

## Completed matched evaluations

### FLEURS — 400 clips, 100 per language

- Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52685386968
- Macro WER: Pravega 20.05%; TinyASR 16.88% (3.17 pp better).
- Paired sentence-group bootstrap 95% CI: 1.94–4.35 pp.
- Macro CER: Pravega 6.50%; TinyASR 5.60%.
- Mean latency in this run: Pravega 2.392 s/clip; TinyASR 0.338 s/clip (~7.08x faster).
- Clean rerun: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52694119882
- Clean-rerun latency: Pravega 1.260 s/clip; TinyASR 0.347 s/clip (~3.63x faster). Preserve timing by run; do not blend timings.

FLEURS is read speech. Its sentence-group interval is not a speaker-cluster interval.

### Common Voice 19 — initial 193-clip speaker-balanced read-speech pilot

- Preflight: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52695175925
- Completed inference: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52695525412
- Aggregate artifact: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52695525412/artifacts/18218320937
- 193 paired clips from 120 speakers across four languages; deterministic cap of 30 speakers/language and up to two clips/speaker.
- Macro WER: Pravega 23.74%; TinyASR 16.86% (6.88 pp better).
- Macro CER: Pravega 7.27%; TinyASR 4.92% (2.34 pp better).
- Mean latency: Pravega 0.675 s/clip; TinyASR 0.163 s/clip (~4.13x faster).
- Speaker-cluster bootstrap 95% CI for macro WER gain: 4.08–10.20 pp.
- Per-language WER point estimates improved, but Assamese and Hindi intervals include zero; Bengali and Odia intervals are positive.

This is prompted/read speech, not spontaneous conversation. The source is an unofficial mirror and possible overlap with model-training data is unknown.



### Common Voice 19 — expanded speaker-balanced read-speech sample (454 clips)

- Successful workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52717296674
- Aggregate-only artifact: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52717296674/artifacts/18227631951
- Pinned unofficial mirror: `fsicoli/common_voice_19_0`, revision `590c8abec6cf7c8d06e650f1438e60332a796e11`, declared license CC0-1.0.
- 454 paired clips across 287 speaker clusters: Assamese 68/36 speakers, Bengali 123/100, Hindi 182/100, Odia 81/51. Maximum two clips per selected speaker.
- CPU, four threads; TinyASR packs and runtime pinned to immutable revisions. Same paired audio was scored by Pravega full-context beam and TinyASR INT4 full-context second pass, beam 4.
- Macro WER: Pravega 25.25%; TinyASR 20.84% (4.41 pp better).
- Macro CER: Pravega 14.90%; TinyASR 13.64% (1.27 pp better).
- Micro WER: Pravega 22.05%; TinyASR 17.62% (4.43 pp better).
- Micro CER: Pravega 13.20%; TinyASR 11.96% (1.24 pp better).
- Mean latency: Pravega 0.800 s/clip; TinyASR 0.087 s/clip (~9.17x faster in this run).
- Paired speaker-cluster bootstrap: 2,000 replicates; macro WER gain 95% CI **2.64–6.38 pp**.

Per-language paired WER improvements (Pravega minus TinyASR) and 95% speaker-cluster intervals:
- Assamese: +1.50 pp, CI −2.15 to +5.14 (includes zero).
- Bengali: +7.39 pp, CI +5.06 to +9.81.
- Hindi: +2.90 pp, CI +0.69 to +5.18.
- Odia: +5.85 pp, CI +1.32 to +11.53.

Hindi WER improves, but its CER is effectively flat and slightly worse by 0.05 pp (7.16% to 7.21%). Assamese remains statistically inconclusive in this sample. The very high absolute Odia WER for both systems (46.32% Pravega; 40.47% TinyASR) remains a major quality gap despite the relative improvement.

This expands speaker coverage substantially over the earlier 193-clip pilot, but it remains prompted/read speech from an unofficial mirror. Potential overlap with model training data is unknown, so this is not verified training-speaker-disjoint evaluation and does not substitute for natural turn-taking or noisy-field validation. Keep this result separate from FLEURS, NortheastBench and eQOURSE; do not pool dataset scores.



## New speaker-aware extempore/code-mixing follow-up — TinyASR × IndicContextEval

- Stacked draft PR: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/21
- Workflow run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52719898421
- The extension adds TinyASR INT4 to the existing IndicContextEval matched speaker-grouped CPU comparison across Bengali, Hindi and Odia.
- The pinned public CC BY 4.0 data includes Read and Extempore strata, with code-mixing labels; every model receives the same selected utterances, and speaker-cluster bootstrap remains the uncertainty unit.
- At the latest check, the workflow was active during CPU PyTorch installation. Model build, contract tests, inference and metrics upload had not yet completed. **No TinyASR IndicContextEval score exists yet.**
- This benchmark is evaluation-only; no rows are used for training, pseudo-labelling, calibration or tuning. It remains separate from the natural two-speaker eQOURSE smoke test and the locked Indic DiarBench release test.
- TinyASR remains research-only because the weight-license declarations still conflict.

### NortheastBench Assamese — independent external test

- Completed workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52694119916
- Aggregate artifact: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52694119916/artifacts/18218576295
- 1,000 utterances.
- WER: Pravega 23.99%; TinyASR 23.03% (0.96 pp better).
- CER: Pravega 7.26%; TinyASR 7.45% (0.19 pp worse).
- Latest rerun latency: Pravega 1.075 s; TinyASR 0.219 s (~4.92x faster).

This is a modest, mixed Assamese result. Exposed test metadata has no speaker IDs, so speaker-disjoint status is not independently verifiable. Do not pool this test with other datasets.

### eQOURSE conversational smoke — exploratory only

- Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52689268436
- 41 valid segments across Assamese (9), Bengali (11), Hindi (12) and Odia (9).
- Micro WER: Pravega 64.50%; TinyASR 53.78%.
- Micro CER: Pravega 52.25%; TinyASR 39.57%.
- Macro WER by language: Pravega 63.44%; TinyASR 53.15%.
- Mean latency: Pravega 1.423 s; TinyASR 0.188 s.
- Critical warning: Odia regressed (WER 48.53% to 51.47%; CER 27.02% to 37.88%).

The sample is too small and speaker coverage too limited to establish conversational robustness. Treat this as a diagnostic smoke test, not an acceptance benchmark.

## Latest preflight / unfinished evaluations

### Indic DiarBench four-model locked evaluator

- Latest synthetic preflight: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52716413586
- Model-preflight job completed successfully. It built and tested the pinned TinyASR worker, verified model assets, compiled the evaluator, passed 21 synthetic evaluator tests, smoke-tested models using synthetic silence only, and confirmed that publisher TEST data was not accessed.
- Manifest artifact: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52716413586/artifacts/18226697037
- **No DiarBench real-speech accuracy result exists.** The four-model synthetic preflight [#52716413586](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52716413586) recorded zero publisher TEST rows/audio/transcripts during that preflight only. A later one-time locked attempt [#52688505338](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52688505338) streamed a publisher TEST row and failed annotation validation on an invalid segment time interval, before audio decoding, ASR inference or metrics. The TEST split has therefore been opened; the one-time attempt is consumed and must not be rerun or repurposed. The only uploaded artifact was the synthetic model-preflight manifest [#18215410731](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52688505338/artifacts/18215410731). No DiarBench WER/CER result exists.

### Expanded Common Voice speaker sample — completed after the earlier failed attempt

- The earlier attempt #52714301871 failed before inference because a unit-test default referenced a removed constant; the correction was made in commit `0e5562aa52def826558c687ff162064a23eed00d`.
- The corrected 454-clip / 287-speaker run #52717296674 then completed successfully, with aggregate artifact #18227631951.
- The 454-clip result above supersedes the 193-clip pilot as the largest completed speaker-clustered Common Voice estimate; retain the 193-clip run as historical evidence, not as the current sample-size ceiling.



## Latest implementation and CPU-student follow-up — 30 Dec 2026

### TinyASR × IndicContextEval extension

- Stacked draft PR #21: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/21
- First CI attempt #52719898421 failed during Python compilation because the model-revision metadata contained a literal escaped line break. It did not reach dataset loading or ASR inference and produced no metrics.
- The correction in commit `934eae74fe6e653fd9cce9bcae513e1ee8f59c3d` exposed a second escaped line break in the limitations/licensing metadata; run #52720766120 failed at compilation before dataset access.
- Both malformed metadata separators were fixed. Rerun #52721515888 completed successfully: the pinned CPU runtime and TinyASR worker built, regression tests and dataset-contract validation passed, and the matched speaker-grouped benchmark plus artifact upload completed.
- Completed matched result: 228 segments / 79 speakers across Bengali, Hindi and Odia. TinyASR macro native WER 20.98% vs Pravega 18.30%; macro native CER 11.21% vs 5.47%. Paired 2,000-replicate speaker-cluster bootstrap estimated −2.68 pp macro improvement (95% CI −4.62 to −0.98), i.e. TinyASR is significantly worse in this contextual subset. TinyASR averaged 0.89 s/segment vs 3.76 s for Pravega, a run-specific CPU speed advantage.
- The main regression is Hindi: TinyASR 25.00% WER vs Pravega 16.31%, bootstrap CI −13.79 to −4.35 pp for the improvement metric. Bengali gain is inconclusive; Odia is slightly worse with interval crossing zero. Code-mixed and Extempore slices are also materially harder for TinyASR.
- IndicContextEval omits Assamese and is not a two-speaker turn-taking/noisy-field test. Do not generalize to four-language or field-conversation performance. Keep TinyASR non-default and research-only; exclude its Hindi pseudo-labels from student targets until independently corrected. Full result: PR #21 extension report and artifact #18230489804.

### First actual SOVEREIGN Micro CPU student checkpoint

- PR #19: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/19
- Completed CPU training workflow #52715511879.
- Aggregate metrics and checkpoint artifact #18228365818: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52715511879/artifacts/18228365818
- FLEURS TRAIN only: 192 gold clips; 192 separate pseudo pool clips; 159 accepted teacher-consensus pseudo labels (minimum normalized character similarity 0.88).
- FLEURS VALIDATION only: 96 clips (24 per language). Publisher TEST was not accessed.
- 160 optimizer updates on four CPU threads; elapsed ~1,798 seconds; loss first-10 mean 22.54, last-10 mean 4.32, minimum 4.22.
- Actual checkpoint: 559,957 parameters; 2,250,384 bytes (2.1461 MiB); no INT4/TZF export.
- Validation macro WER/CER: student 100.00%/100.00%; TinyASR 15.21%/5.78%; Pravega 18.15%/7.23%. The student has complete language coverage but is unusable on this DEV sample. The aggregate score alone does not establish whether the cause is blank collapse, vocabulary/decoding behavior or generalization failure.
- The 640-update follow-up workflow #52721041457 completed successfully in 7,264.71 seconds on four CPU threads. Loss fell from first-10 mean 22.54 to last-10 mean 3.80 (minimum 3.61), but the same 96-clip VALIDATION sample again scored 100.00% macro WER/CER. Aggregate diagnostics confirm CTC blank collapse in all four languages: mean blank-frame fraction 1.0, zero nonblank frames, zero unique nonblank labels, and zero predicted/reference grapheme ratio. Checkpoint artifact #18239192156; no TEST access. A separate gold TRAIN-vs-VALIDATION localization audit #52749320766 completed successfully (artifact #18241025867). On 192 gold TRAIN clips, macro WER/CER remained 100.00%; on 96 VALIDATION clips, both were also 100.00%. Every evaluated frame on both splits was blank top-1: mean blank posterior 0.9079 on TRAIN (mean frame entropy 0.657 nats) and 0.9093 on VALIDATION (entropy 0.654 nats). This rules out validation-only generalization as the primary failure: the model does not fit even the small gold TRAIN subset and converges to a blank-dominated CTC solution. A 4-clips-per-language gold-only overfit sanity test is the next controlled check; do not repeat another long run with only more updates.
- This small BiGRU/character-CTC feasibility baseline is separate from the intended CUDA-dependent Zapformer-v10/TDT Micro-v0 path. Do not represent it as the intended architecture or a deployment candidate.

## Parallel research tracks

- PR #18, SOVEREIGN Micro teacher-distillation/student design: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/18. CPU preflight and contract tests passed; no intended Zapformer/TDT student training is claimed.
- PR #19, small independent CPU CTC feasibility pilot: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/19. The first 160-update CPU run completed and produced a 2.15 MiB checkpoint, but its student scored 100% macro WER/CER on the 96-clip DEV set; a 640-update diagnostic follow-up is pending. It is a separate feasibility experiment, not the intended Micro architecture and not evidence of GPU student training.
- PR #16 contains the wider challenger/evaluation design: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/16.
- PR #17 is the TinyASR INT4 evaluation branch: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/17.

## Guardrails and next gates

1. Keep the original IndicConformer 600M checkpoint protected and default routing unchanged.
2. Keep TinyASR optional, non-default and research-only until the model-weight licensing discrepancy is resolved.
3. Do not train on publisher TEST, external test-only sets, or locked DiarBench TEST.
4. Prioritize a genuinely natural, speaker-labelled, noisy/conversational evaluation; investigate the Odia regression.
5. Advance natural conversational/noisy-speech testing using the frozen protocol; do not convert read-speech gains into conversation claims.
6. Keep accuracy metrics dataset-specific and timing run-specific. Do not pool incompatible datasets or overstate external validity.

## Licensing boundary

At the pinned TinyASR model revision, the README declares GPL-3.0-or-later while current Hub metadata says Apache-2.0. The upstream Rust runtime's Apache-2.0 status does not by itself resolve the model-weight declaration. Treat weights as research-only; do not redistribute or package them until the publisher resolves the conflict.


- A follow-on 16-clip gold-only CTC overfit sanity probe was added to the audit script and running as workflow #52749853828. It repeatedly trains the same architecture/loss on four deterministic gold TRAIN clips per language for 640 updates; no validation or test rows enter its loss. This isolates whether the current model/CTC setup can memorize even a tiny fixed sample before abandoning the CTC pilot or changing architecture.

## TDT path readiness and IndicVoices corpus — 30 Dec 2026

- Draft PR #18 now includes the IndicVoices corpus plan and corrected split contract. Dataset-card metadata lists 469,187 Assamese, 335,367 Bengali, 445,160 Hindi and 394,263 Odia TRAIN rows (1,643,977 total) plus 19,846 held-out `valid` rows. These are row counts, not hours. The dataset is gated (CC BY 4.0); no account token, dataset rows or audio were used in this prep.
- Split names are dataset-specific: IndicVoices `train` / `valid`; FLEURS `train` / `validation`. Both held-out names are blocked from pseudo-labelling by the existing fail-closed script and config tests.
- Upstream source preflight [#52752668287](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52752668287) passed against pinned TinyASR revision `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`. It verified `train/recipes/zapformer_c6.json`, run/prepare/tokenizer/export scripts, 22 Zapformer Python files and 15 TDT-related files. No weights, speech data or transcripts were downloaded. This is source verification, not GPU training.
- Added local metadata-only IndicVoices audit utility `experiments/audit_indicvoices_metadata.py`. It requires the user's own gated HF token, a full dataset commit and a private speaker-HMAC key. It selects only text/duration/speaker/scenario/task metadata (not audio), emits aggregate-only counts and overlap results, and never writes transcript values or raw speaker IDs. CI contract test workflow [#52753207648](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52753207648) passed all steps, including the new privacy/split tests; no actual IndicVoices rows have been read.
- Teacher guardrail: due the contextual Hindi regression (TinyASR 25.00% WER vs Pravega 16.31%), exclude TinyASR Hindi pseudo-labels from natural IndicVoices targets until independent Hindi DEV qualification; first Hindi build should remain human-gold anchored.
- The fixed 16-clip gold-only CTC overfit probe [#52749853828](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52749853828) completed: 640 updates, loss 24.31 → 3.08, but 100.00% WER / 99.34% CER and 99.94% blank top-1 frames. Combined with blank collapse on all 192 gold TRAIN and 96 VALIDATION clips, this closes the improvised BiGRU/CTC branch as a failed negative control. Do not spend more effort on CTC update or bias sweeps; keep all further student work on upstream Zapformer-v10/TDT.


- The gated IndicVoices dataset card's current README snapshot resolves to full immutable commit `c96f9088f138cf89d419da7e8e643e1f05c00a87`. This pin is now recorded in the Micro-v0 config, corpus plan and local metadata-audit runbook; future dataset refreshes must deliberately re-check and update the revision. No gated IndicVoices data was fetched.


## Final CTC negative-control conclusion and upstream Micro-v0 recipe

- Final 16-example gold-only probe [#52749853828](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52749853828), artifact #18241549833: after 640 updates, loss fell 24.31 → 3.08, but WER remained 100.00%, CER 99.34%, and blank was top-1 for 99.94% of frames. The 192-gold TRAIN/96-clip VALIDATION audit also showed 100% blank top-1 frames. Stop the from-scratch CTC experiment; retain it only as a negative control.
- The Micro-v0 recipe overlay `experiments/configs/sovereign_tinyasr_micro_v0_recipe.json` now matches the pinned C6 recipe except the five intended encoder args. Successful validation [#52756111679](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52756111679) confirmed 42 other args, TDT/chunk/context settings, 1024 tokenizer size and C6 environment are preserved.
- The pinned `train/run.py` supports scratch training by omitting `--init` and setting `--start-step 0`; the convenience `finetune.sh` wrapper requires an initial float32 checkpoint and is not the scratch path.
- This is still source/config preflight, not a TDT training result. No CUDA/k2/icefall training, IndicVoices access, model weights download, checkpoint, parameter count, or exported TZF size is claimed.


## Direct upstream scratch-launch dry-run verified — 30 Dec 2026

- CPU preflight [#52757237178](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52757237178) successfully executed the pinned upstream `train/run.py --dry-run` using placeholder experiment/tokenizer/mix/dev paths, one GPU id (`0`) for command generation, four target languages, `--start-step 0`, `--end-step 8`, `--cooldown 2`.
- It generated the actual `zapformer_v10/train.py` command with the verified Micro encoder settings, TDT settings, `--start-batch 0`, and `--v5-mix` / `--v5-valid` paths. It did not include `--init` or `--v5-init`.
- This proves the pinned upstream launcher can construct a scratch-mode command with the Micro overlay. The dry-run returns before manifest/file-existence checks and before training, so this does not verify actual audio/manifests, CUDA/k2, optimizer execution or model quality. No weights or speech data were downloaded.
- The real GPU run remains blocked on gated IndicVoices access, completed private train/dev manifests, a matching CUDA/k2/icefall environment and explicit GPU-budget authorization. The documented first data smoke run uses `--max-duration 600`; no paid GPU job was started.
