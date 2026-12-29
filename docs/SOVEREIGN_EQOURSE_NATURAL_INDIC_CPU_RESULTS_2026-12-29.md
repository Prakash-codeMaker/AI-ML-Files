# SOVEREIGN — eQOURSE natural conversational Indic CPU pilot results

Date: 2026-12-29

## Run provenance

- GitHub Actions run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52521591730
- Run ID: `52521591730`; job conclusion: success.
- Dataset: `eQOURSE/multilingual-speech`, pinned metadata revision `68de945ebf85bf150419a895a3ee9653d9372020`, audio revision `ce601c80f7061172080ebebe4713697c563cf2d1`.
- Declared license: CC BY 4.0. The dataset publishes 168 metadata rows in one public split and no train/dev/test split.
- Target sample: 41 valid utterance segments across four languages: Assamese 9, Bengali 11, Hindi 12, Odia 9. One additional Hindi metadata row was invalid and skipped. No duration mismatches were found.
- Source content: one full two-speaker conversation recording per language; two speaker groups in each recording; roughly 270 seconds of target-language audio in total.
- Audio source formats: 48 kHz mono Assamese and Bengali; 44.1 kHz stereo Hindi and Odia. Audio was downmixed and resampled to mono float32 16 kHz for inference.
- Same 41 segments were scored by Pravega beam, IndicConformer INT8 CTC, IndicConformer INT8 RNNT, and SraVaani 1.5 Q8_0 GGUF (164 prediction rows).
- No training or fine-tuning on these evaluation clips.

## Aggregate results

| Model | Macro WER | Micro WER | Macro CER | Micro CER | Mean latency | Mean RTF |
|---|---:|---:|---:|---:|---:|---:|
| Pravega beam | 63.44% | 64.50% | 51.98% | 52.25% | 1.553 s | 0.253 |
| IndicConformer INT8 CTC | **55.80%** | **56.94%** | **40.52%** | **40.82%** | 0.866 s | 0.154 |
| IndicConformer INT8 RNNT | 56.67% | 57.12% | 42.98% | 43.21% | 1.177 s | 0.218 |
| SraVaani 1.5 Q8_0 GGUF | 69.75% | 69.95% | 64.90% | 64.93% | **0.729 s** | **0.113** |

On this small conversational set, IndicConformer CTC has the strongest aggregate WER/CER and is faster than Pravega beam. RNNT is close overall and performs best on Hindi. SraVaani Q8_0 is the fastest candidate but has the weakest error rates on this sample.

Do not compare these numbers directly with FLEURS read-speech results. The audio conditions, reference sources, segment lengths and sample sizes are different.

## Per-language WER / CER

| Language | Pravega beam | IndicConformer CTC | IndicConformer RNNT | SraVaani Q8_0 |
|---|---:|---:|---:|---:|
| Assamese (9) | 41.80% / 22.57% | **32.79% / 18.68%** | 34.43% / 19.43% | 67.21% / 63.98% |
| Bengali (11) | 87.39% / 83.11% | 73.95% / 59.70% | **72.27%** / 61.48% | 80.67% / 68.59% |
| Hindi (12) | 76.04% / 75.22% | 67.19% / 56.80% | **60.42% / 46.63%** | 74.48% / 74.46% |
| Odia (9) | **48.53% / 27.02%** | 49.26% / **26.89%** | 59.56% / 44.37% | 56.62% / 52.58% |

IndicConformer CTC is strongest on Assamese and Bengali point estimates; RNNT is strongest on Hindi; Pravega is marginally best on Odia WER, while CTC is marginally best on Odia CER. These are descriptive point estimates, not reliable language rankings.

## Latin-script presence analysis

The benchmark detects whether a reference transcript contains Latin-script characters. This is only a **coarse script-presence proxy**; it is not a verified token-level English-language or code-switch annotation.

| Reference text slice | Segments | Pravega WER | CTC WER | RNNT WER | Q8_0 WER |
|---|---:|---:|---:|---:|---:|
| Latin-script present | 13 | 92.47% | 82.01% | **74.90%** | 92.47% |
| No Latin-script detected | 28 | 44.24% | **38.79%** | 44.24% | 53.64% |

The Latin-script-present subset has much higher errors for every model. It is an important robustness signal, but must not be presented as definitive code-switch WER until token-level language labels are available.

## Decision

- Keep IndicConformer CTC as the best point-estimate candidate from this particular four-language conversational smoke sample; RNNT is competitive and notably better on Hindi.
- Keep SraVaani Q8_0 as a speed-oriented option only; its WER/CER are poor on this set despite the best mean latency and RTF.
- Do not claim a natural-speech or code-switching win from this dataset. It contains only one source recording and two speaker groups per language, so there are too few independent conversations for robust inference.
- No speaker-cluster bootstrap confidence interval is reported. Although two speaker labels occur in each recording, they do not make the dataset a meaningful speaker-disjoint evaluation.
- The biggest visible weakness is Bengali; it needs a much larger speaker-diverse and domain-balanced corpus and analysis of annotation conventions before model selection.
- Next evaluation: IndicContextEval, which has multiple speakers per language, explicit `code_mixing` and `speech_style` fields, and speaker IDs. Run it separately from eQOURSE and FLEURS.

## Artifact and privacy

- Artifact: `sovereign-eqourse-natural-indic-speech-pilot` from run 52521591730.
- Artifact contains `dataset_manifest.json`, `metrics/summary.json` and `metrics/prediction_metrics.jsonl`.
- It records hashes, error counts, segment IDs and reference Latin-script presence; it contains no audio, source transcripts, ASR hypotheses, speaker IDs or speaker demographics.
- The dataset manifest contains speaker-group counts but no speaker identifiers.
- Artifact SHA-256: `5af5f2fca76ed8c80d16518269337f3551c75f2cd2be983a15153ff0fa0c091a`.

## Sources

- eQOURSE dataset: https://huggingface.co/datasets/eQOURSE/multilingual-speech
- eQOURSE viewer schema and 168-row split: https://huggingface.co/datasets/eQOURSE/multilingual-speech/viewer
- SOVEREIGN pilot workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52521591730
