# PRISM source recovery audit — 29 December 2026

## Question

Can the original SOVEREIGN PRISM 0.2.6 training/kernel implementation be restored from the currently available project archives, Library or connected GitHub repository?

## Artifacts inspected

The following Library archives were materialized and their ZIP directories and text/code contents inspected:

| Artifact | Result |
|---|---|
| `SOVEREIGN_Speech_Lab_recovered_v0.26.0.zip` | General SOVEREIGN package; no PRISM/SVD implementation file or content references |
| `SOVEREIGN_Speech_Lab_G1.2_v0.27.0.zip` | General SOVEREIGN package; no PRISM/SVD implementation file or content references |
| `SOVEREIGN_Speech_Lab_G1.3.1_v0.28.1.zip` | General SOVEREIGN package; no PRISM/SVD implementation file or content references |
| `SOVEREIGN_PRISM_0_2_7_BASELINE_HARNESS.zip` | Frozen-base baseline harness; README explicitly states it is not the 0.2.6 source tree |
| `SOVEREIGN_PRISM_0_2_7_EXECUTION_SUPPLEMENT.zip` | Data/baseline execution supplement; says prior PRISM adapter source must be integrated later |
| `SOVEREIGN_PRISM_0_2_8_EXECUTION_SUPPLEMENT.zip` | Reproducible data/baseline suite; documents that custom PRISM kernel loading is not implemented |
| `SOVEREIGN_PRISM_0_2_8_RESEARCH_HARNESS.zip` | Research protocol, experiment matrix and baseline tooling; no training kernel or PRISM checkpoint |

The 0.2.8 research harness gives useful method-level context:
- complete PRISM policy is described as adaptive rank, residual-informed sampling and calibrated/language routing;
- its experiment matrix includes fixed-rank, no-residual-sampler, no blank/nonblank CTC KD, no dynamic routing and teacher-consensus pseudo-label ablations;
- it explicitly calls itself an execution harness, not the trained PRISM model or original training implementation.

This method description is not sufficient to reconstruct the 0.2.6 SVD-summed kernel, tensor dimensions, initialization, forward pass, optimizer integration or version-specific routing logic. Those must come from the source archive or a complete versioned mathematical specification.

## Library and repository search

- Enumerated the user's Library recursively: 3,868 items across 20 pages. No file matching the original 0.2.6 kernel/archive or SVD-summed kernel was found.
- Searched Library content for the exact archive name, PRISM 0.2.6 source, SVD-summed adapter and kernel terminology. Results point only to the 0.2.7/0.2.8 harness and its statements that the original source is missing.
- Searched the connected `Prakash-codeMaker/AI-ML-Files` repository for PRISM/SVD code and commits; no kernel implementation was returned. The repository currently exposes `main` and three SOVEREIGN research branches; none is an earlier PRISM kernel source branch.
- No additional installed GitHub repository named or described as SOVEREIGN/PRISM was returned by repository discovery.

## Conclusion

**Status: BLOCKED — original 0.2.6 kernel not recovered.**

Do not create a substitute and label it PRISM. A plausible reconstruction from the 0.2.8 method summary would be a new method, not the original. Keep `prism_original` blocked in the experiment matrix until one of these is supplied:
1. the original 0.2.6 source archive/repository/commit; or
2. a complete, versioned specification covering the SVD-summed adapter math, adaptive rank, language routing, residual-informed sampling, calibrated/dynamic routing, CTC distillation objective, training schedule and expected parameter shapes.

## Next useful execution path

The non-PRISM portions can proceed when IndicVoices access is accepted and its schema/speaker semantics are verified. A frozen-base/ordinary-LoRA/DAMA comparison can be prepared as a separate study, but it must not be presented as a PRISM result. A faithful DAMA reproduction must use the paper's backbone and implementation details; a port to OmniASR or another encoder must be called DAMA-inspired and compared on the same backbone as other arms.

No paid jobs, dataset downloads or gated access attempts were made during this audit.


## Additional historical project note found during the 29 December 2026 review

A Library file named Pasted text.txt contains the historical 0.1–0.2.6 release hand-off text, including a list of claimed 0.2.6 ZIP/wheel filenames, feature summaries and test counts. It is **not** the corresponding ZIP or wheel and contains no source-code payload. It improves our understanding of what the earlier project intended to implement, but it does not verify the old implementation.

The hand-off describes:
- frozen SVD-summed basis with routed low-rank updates;
- a depth-aware/language-specific adaptation policy;
- calibrated independent-teacher consensus with abstention;
- grapheme substitution/deletion/insertion analysis;
- square-root-hour sampling and capped pseudo-label weights;
- supervised CTC plus factorized blank/nonblank distillation;
- confidence/OOD/code-switch routing and a possible dynamic CTC-blank trigger.

The 0.2.8 research-harness protocol/matrix independently lists the corresponding PRISM components and E03–E08 ablations. None of these records replaces the missing 0.2.6 source. The new docs/PRISM_REVERSE_ENGINEERING_AND_READINESS_AUDIT_2026-12-29.md maps each component to the public paper basis, states which parts remain hypotheses, and identifies OmniASR compatibility gates.

## New alternative data route

The Mozilla Common Voice 28.0 release pages (14 December 2026) list CC0-1.0 read-speech releases for Assamese, Bengali, Hindi and Odia. The new local stager sovereign_speech_lab/stage_common_voice_v28.py supports all four. It is an offline staging utility, not a downloader; the account holder must use Mozilla Data Collective and personally accept the exact release terms. The new code and synthetic test suite are covered by PR#3 CI.

- Push CI: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52447576987
- Pull-request CI: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52447582150
