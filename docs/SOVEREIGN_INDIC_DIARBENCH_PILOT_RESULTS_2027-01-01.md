# SOVEREIGN natural-speech Indic DiarBench pilot — 1 Jan 2027

## Executive result

A local paired inference run completed on 80 short, non-overlapping speaker turns from the pinned public Indic DiarBench release. Hima-ASR Q4 ONNX had a lower descriptive macro WER and CER than SOVEREIGN upstream INT4 on this selected sample, but it was approximately 4.92x slower. The paired recording-cluster bootstrap's WER interval narrowly includes zero, while the CER interval is below zero.

This is a small exploratory comparison on the dataset publisher's test split. It is not an independent generalization result, a training corpus, or a promotion gate. Keep SOVEREIGN INT4 / beam 4 as the release baseline.

## Run provenance

- Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53170097217
- Aggregate artifact: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53170097217/artifacts/18414766183
- Dataset: `sarvamai/indic-diarbench`
- Dataset revision: `dc576310b20db241c7e76f95ed9eb0d23f1d8b3d`
- Source split: `test` (explicitly recorded; never eligible for student training)
- License: CC-BY-4.0
- Languages: Bengali and Odia
- Selection: 40 clips/language, 20 independent recording clusters/language, two clips per selected recording
- Total audio: 457.583 seconds (7.626 minutes)
- Manifest SHA-256: `ad9701ba7e074e8e2339d213640c5dedac5b82c9dfa257bd3f7627a072956a69`
- Paid Saaras API calls: not authorized; estimated spend ₹0

Only turns between 1 and 20 seconds and without material cross-speaker overlap were included. Both systems received the known language; this is not an automatic language-identification test.

## Results

| Language | System | WER | CER | Mean latency/clip |
|---|---|---:|---:|---:|
| Bengali | SOVEREIGN INT4 | 39.516% | 28.334% | 0.101 s |
| Bengali | Hima Q4 ONNX | 32.097% | 20.278% | 0.344 s |
| Odia | SOVEREIGN INT4 | 51.418% | 39.843% | 0.116 s |
| Odia | Hima Q4 ONNX | 50.118% | 30.603% | 0.724 s |
| **Macro** | **SOVEREIGN INT4** | **45.467%** | **34.088%** | **0.109 s** |
| **Macro** | **Hima Q4 ONNX** | **41.107%** | **25.440%** | **0.534 s** |

Micro WER was 46.385% for SOVEREIGN and 42.497% for Hima; micro CER was 35.232% and 26.466%, respectively. Mean real-time factor was 0.0190 for SOVEREIGN and 0.0934 for Hima.

Hima took 42.74 seconds of inference over 457.58 seconds of selected audio, versus 8.68 seconds for SOVEREIGN. The mean latency ratio is about 4.92x.

## Paired recording-cluster uncertainty

The paired bootstrap sampled complete anonymised source-recording clusters within language (5,000 replicates; seed 20270101). Positive improvement means Hima has fewer errors than SOVEREIGN.

- Macro WER improvement: **+4.292 percentage points**, 95% CI **[-0.040, +8.704] pp**. The interval narrowly crosses zero; the primary WER advantage is not established by this run.
- Macro CER improvement: **+8.595 percentage points**, 95% CI **[+4.449, +12.975] pp**. This interval is below zero for the candidate-minus-baseline error difference, indicating a consistent CER reduction in this selected sample.

These intervals describe uncertainty within this subset and its 40 selected recording clusters. They do not establish population-level generalization or resolve corpus/provider familiarity.

## Interpretation and decision

1. **Hima is an accuracy lead worth investigating, not a release candidate.** It reduces both point-estimate metrics on both languages, but the WER interval crosses zero.
2. **The latency trade-off is material.** Hima averages about 4.92x SOVEREIGN latency overall, with the largest gap on Odia. Product suitability depends on whether this additional cost is acceptable on the target device; current release routing remains unchanged.
3. **The speech-domain shift is substantial.** These natural conversational turns have much higher WER/CER than the 90-clip FLEURS read-speech comparison. Do not mix the corpora or compare the absolute rates as if they were the same task.
4. **This does not evaluate diarization.** Overlapping turns were excluded and the models transcribed single turns; no speaker-attribution performance was measured.
5. **Do not train on this dataset split.** The report explicitly records `source_split=test`; these examples are evaluation-only.

## Privacy and licensing

The artifact contains aggregate metrics and a manifest hash only. Raw audio, transcripts, hypotheses, utterance-level hypotheses, raw recording IDs, speaker IDs and local HMACs were not exported. The benchmark made no paid Saaras calls.

Hima's Q4 encoder / INT8 decoder package includes a Gemma-derived text decoder and remains subject to Gemma Terms of Use. This inference-only comparison does not grant rights to redistribute its weights, use its outputs for a distributable student, or integrate it into a commercial product. Keep the existing license restriction.

## Workflow validation defect

The inference and aggregate artifact upload succeeded, but workflow #53170097217 ended in failure because a post-inference assertion checked `summary["publisher_test_accessed"]`; the runner correctly writes this flag under `summary["dataset"]["publisher_test_accessed"]`. This was a workflow contract-path defect, not an inference failure. The assertion has been corrected and the unit-test suite now checks the expected summary structure. A clean rerun will validate the repaired workflow.

## References

- Workflow run and logs: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53170097217
- Aggregate-only artifact: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53170097217/artifacts/18414766183
- Dataset card: https://huggingface.co/datasets/sarvamai/indic-diarbench
