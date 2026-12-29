# SOVEREIGN — Humyn multi-speaker natural conversational results

**Completed:** 29 December 2026  
**Workflow:** [GitHub Actions run 52527909740](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527909740)  
**Artifact:** `sovereign-humyn-multispeaker-natural-metrics` (aggregate and per-clip metrics only; no audio, transcripts, hypotheses, or raw speaker IDs).

## Dataset and sampling

- Dataset: `humyn-labs/Indic-High-Fidelity-MultiSpeaker-ASR`
- Immutable revision: `2e4879d569bd57f675c227a41fecf4a2e56f467c`
- License declared by dataset card: CC BY 4.0; preserve attribution.
- Available release is a single `train` split, not publisher-held-out train/dev/test.
- 37 source-recording rows were scanned.
- Actual target coverage: Assamese, Bengali and Hindi. **No Odia rows** exist in this release. This is a three-language natural-speech track, not a four-language replacement.
- At least two two-speaker recordings per language are required. The deterministic sample selected 20 clips/language over two recordings/language:
  - Assamese: 2 recordings, 10 clips each.
  - Bengali: 2 recordings, 7 and 13 clips.
  - Hindi: 2 recordings, 10 clips each.
- 60 clips total, seed 20261229.
- Speaker labels are local to each recording; speakers are nested in recordings. Confidence intervals resample whole source recordings within language, 5,000 replicates.
- Evaluation-only; no training used. No source audio, reference transcript, ASR hypothesis or raw speaker label was exported.

This is better evidence than the earlier one-recording-per-language eQOURSE smoke test, but it is **not publisher-held-out or speaker-disjoint generalisation evidence**. There are only two recording clusters per language, so the intervals are very coarse and should be treated as exploratory.

## Results

### Per-language WER / CER

| Language | Pravega beam+LM WER / CER | IndicConformer CTC WER / CER | IndicConformer RNNT WER / CER |
|---|---:|---:|---:|
| Assamese | 51.67% / 46.68% | **50.56% / 47.32%** | 50.83% / 47.55% |
| Bengali | 35.73% / 25.53% | 32.90% / 23.66% | **32.13% / 23.66%** |
| Hindi | 24.62% / 18.01% | 27.66% / 18.08% | **24.92% / 19.09%** |

### Three-language aggregate

| System | Covered-language macro WER | Macro CER | Micro WER | Micro CER | Mean CPU RTF | p50 latency |
|---|---:|---:|---:|---:|---:|---:|
| Pravega beam+LM | 37.34% | 30.07% | 37.66% | 31.32% | 0.180 | 0.997 s |
| IndicConformer INT8 CTC | 37.04% | **29.69%** | 37.20% | **30.83%** | **0.110** | **0.677 s** |
| IndicConformer INT8 RNNT | **35.96%** | 30.10% | **36.18%** | 31.17% | 0.129 | 0.746 s |

The macro is explicitly the unweighted average across Assamese, Bengali and Hindi only. No Odia result or four-language macro is claimed.

### Paired recording-cluster bootstrap against Pravega

The reported improvement is Pravega WER minus candidate WER; positive values favour the candidate.

| Candidate | Macro WER point improvement | 95% CI |
|---|---:|---:|
| IndicConformer CTC | +0.30 pp | [-0.70, +1.79] pp |
| IndicConformer RNNT | +1.38 pp | [+0.07, +3.35] pp |

The RNNT interval is just above zero on this tiny two-recording-per-language sample. Because the number of recording clusters is very low and the dataset has no held-out publisher test split, do not treat this as a production-level statistical win. It is a promising development signal to replicate with more independent recordings. The CTC interval crosses zero.

## Interpretation

1. **RNNT is the current quality-first conversational candidate** on this three-language sample: best macro WER point estimate, with its recording-cluster interval just favouring RNNT.
2. **CTC is the current latency/character-accuracy candidate**: fastest mean RTF (0.110), lowest mean latency, lowest macro/micro CER; WER is essentially tied with Pravega.
3. Language behaviour differs: CTC is close to Pravega on Assamese and improves Bengali; RNNT improves Bengali strongly and is close to Pravega on Hindi. Neither head dominates every metric in every language.
4. Both heads are materially faster than Pravega beam+LM on this sample.
5. The high absolute WER (24.6–51.7% by language for Pravega) shows this is genuinely harder than read FLEURS and that all systems still need major work on conversational speech.
6. The Q8 community SraVaani conversion is not part of this test; the earlier eQOURSE smoke test indicated it was fast but had a large accuracy penalty. Do not mix the two corpora.

## Decision

- Keep IndicConformer CTC and RNNT both in the CPU release candidate matrix.
- For this specific development sample, test RNNT as the accuracy-first head and CTC as the low-latency head; **do not add automatic language routing yet**.
- Do not change SOVEREIGN's default CLI routing from this single dataset.
- Collect at least 10–20 independent recordings per language in a future evaluation set, with explicit speaker and recording boundaries, and add another natural-speech corpus.
- Build a separate code-switch and mixed-script track; do not infer code-switch quality from language-level WER alone.
- Add Odia natural conversational data before any four-language natural-speech claim.
- Freeze speaker/recording groups before tuning a router; do not tune on the same clusters used for the final report.

## Reproducibility

The runner, model hashes, model revisions, recording-pseudonym diagnostics and exact commands are in:
`experiments/run_humyn_multispeaker_natural_benchmark.py`,
`docs/SOVEREIGN_HUMYN_MULTISPEAKER_NATURAL_PROTOCOL_2026-12-29.md`,
and workflow [52527909740](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52527909740).
