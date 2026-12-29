# SOVEREIGN — Natural Indic conversational-speech CPU pilot

**Date:** 29 December 2026  
**Run:** [52521591730](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52521591730)  
**Artifact:** [18144028709](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52521591730/artifacts/18144028709)

## Purpose

This is a first sanity check outside FLEURS read speech. It uses the public `eQOURSE/multilingual-speech` dataset with metadata revision `68de945ebf85bf150419a895a3ee9653d9372020`, audio revision `ce601c80f7061172080ebebe4713697c563cf2d1`, and CC BY 4.0 metadata. It contains short conversational segments from one source recording per target language. The protocol and model regressions passed before inference; the artifact intentionally omits speaker IDs/demographics, raw audio, references and ASR transcripts.

## Dataset size and limitations

| Language | Segments | Total audio | Segments with Latin characters in reference |
|---|---:|---:|---:|
| Assamese | 9 | 44 s | 2 |
| Bengali | 11 | 73 s | 6 |
| Hindi | 12 | 88 s | 5 |
| Odia | 9 | 65 s | 0 |
| **Total** | **41** | **270 s** | **13** |

There is one source conversation recording per language, with two turn/speaker groups represented in memory per recording. The public manifest does not declare a train/dev/test split. These are therefore descriptive smoke-test figures, **not** speaker-disjoint or representative population estimates. The 13-segment Latin-script slice is a coarse heuristic based on reference text, not verified word-level language-switch annotations. Results must not be pooled with FLEURS read-speech figures.

## Matched CPU results

| System | Macro WER | Macro CER | Micro WER | Micro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|---:|---:|
| Pravega beam+LM | 63.44% | 51.98% | 64.50% | 52.25% | 0.2529 | 1.15 s |
| IndicConformer INT8 CTC | **55.80%** | **40.52%** | 56.94% | 40.82% | 0.1537 | 0.76 s |
| IndicConformer INT8 RNNT | 56.67% | 42.98% | **57.12%** | **43.21%** | 0.2179 | 1.00 s |
| SraVaani 1.5 GGUF Q8_0 | 69.75% | 64.90% | 69.95% | 64.93% | **0.1132** | **0.52 s** |

IndicConformer CTC has the best descriptive WER/CER among these four systems, and is also faster than Pravega on this small sample. RNNT is slightly behind CTC in macro scores. The Q8_0 GGUF is the fastest, but transcription fidelity is materially worse in this conversational sample.

## Per-language WER

| Language | Pravega beam+LM | IndicConformer CTC | IndicConformer RNNT | SraVaani GGUF Q8_0 |
|---|---:|---:|---:|---:|
| Assamese | 41.80% | **32.79%** | 34.43% | 67.21% |
| Bengali | 87.39% | **73.95%** | 72.27% | 80.67% |
| Hindi | 76.04% | **67.19%** | 60.42% | 74.48% |
| Odia | 48.53% | 49.26% | **59.56%** | 56.62% |

IndicConformer CTC is strongest in Assamese and overall macro WER/CER; RNNT has the best Bengali and Hindi WER point estimates; Pravega remains marginally best on Odia. This is not enough data to implement a language router: there is only one source recording per language and no independent recording split. It does, however, motivate targeted work on Odia and Bengali/Hindi conversational/code-switch errors.

## Code-switch proxy / script observations

The evaluation also reports a coarse split based on whether the reference segment contains Latin characters:
- 13 Latin-script-present segments: Pravega WER 92.47%, CTC 82.01%, RNNT 74.90%, Q8 92.47%.
- 28 segments with no Latin characters detected: Pravega WER 44.24%, CTC 38.79%, RNNT 44.24%, Q8 53.64%.

This does **not** prove code-switch performance because the Latin-script heuristic does not identify language spans or distinguish English named entities, spelling conventions and transliteration. Even the CTC WER on this subset is high. The next dataset needs verified token-level language spans and more recordings per language.

## Decision

1. Use IndicConformer CTC as the leading current CPU candidate to expand and diagnose on natural speech; retain RNNT as a complementary option.
2. Do not promote a language-wise CTC/RNNT router based on one recording per language.
3. Treat SraVaani GGUF Q8_0 as latency-first only; its much higher WER/CER is particularly concerning in conversational audio.
4. Prioritize fresh licensed conversational recordings from many speakers, recording sessions and regions, with verified native-script transcripts and token-level code-switch spans.
5. Build recording-disjoint and speaker-disjoint partitions before any tuning; hold the evaluation set completely out of pseudo-labelling and training.
6. Add acoustic-condition slices (noise, distance, room, clipping, telephony), overlap, disfluencies, fillers, names and number formatting.
7. Keep privacy: metrics artifacts contain no source audio, raw references, hypotheses, speaker IDs or demographics.

**Conclusion:** this small conversational pilot points toward IndicConformer CTC as our strongest measured open CPU path so far, but the evidence is intentionally descriptive and far too small for a general model-quality claim. It shows the importance of not optimising solely on clean read speech.
