# SOVEREIGN TinyASR — Consolidated Evidence Snapshot
Date: 2026-12-30
Scope: research-only evidence associated with PR #17 and the isolated TinyASR challenger branch.

## Executive decision

TinyASR INT4 is a strong **research challenger** for Assamese, Bengali, Hindi and Odia on CPU. The best speaker-aware read-speech evidence is the 193-clip Common Voice pilot: macro WER improves from 23.74% (Pravega beam) to 16.86% (TinyASR), with a speaker-cluster bootstrap 95% CI of 4.08–10.20 percentage points in TinyASR's favour. However, the evidence does not yet establish natural conversation, noisy-field, streaming, or broad speaker-disjoint generalization. TinyASR must remain non-default and research-only.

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

### Common Voice 19 — speaker-balanced read-speech pilot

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
- **No DiarBench real-speech accuracy result exists.** The locked one-time TEST workflow has not been started. Do not start it as a routine rerun or use its TEST split for training, tuning, routing, or candidate selection.

### Expanded Common Voice speaker sample

- Attempt #52714301871 failed before inference because a unit-test default still referenced a removed constant. The correction is recorded in commit `0e5562aa52def826558c687ff162064a23eed00d`.
- A successful post-fix rerun is not yet verified in the evidence available for this snapshot.
- Therefore, the 193-clip / 120-speaker result above remains the only completed Common Voice result. Do not report the planned up-to-100-speaker expansion as complete.

## Parallel research tracks

- PR #18, SOVEREIGN Micro teacher-distillation/student design: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/18. CPU preflight and contract tests passed; no intended Zapformer/TDT student training is claimed.
- PR #19, small independent CPU CTC feasibility pilot: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/19. It is a separate feasibility experiment, not the intended Micro architecture and not evidence of GPU student training.
- PR #16 contains the wider challenger/evaluation design: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/16.
- PR #17 is the TinyASR INT4 evaluation branch: https://github.com/Prakash-codeMaker/AI-ML-Files/pull/17.

## Guardrails and next gates

1. Keep the original IndicConformer 600M checkpoint protected and default routing unchanged.
2. Keep TinyASR optional, non-default and research-only until the model-weight licensing discrepancy is resolved.
3. Do not train on publisher TEST, external test-only sets, or locked DiarBench TEST.
4. Prioritize a genuinely natural, speaker-labelled, noisy/conversational evaluation; investigate the Odia regression.
5. Verify the expanded Common Voice rerun before adding any larger-sample score.
6. Keep accuracy metrics dataset-specific and timing run-specific. Do not pool incompatible datasets or overstate external validity.

## Licensing boundary

At the pinned TinyASR model revision, the README declares GPL-3.0-or-later while current Hub metadata says Apache-2.0. The upstream Rust runtime's Apache-2.0 status does not by itself resolve the model-weight declaration. Treat weights as research-only; do not redistribute or package them until the publisher resolves the conflict.
