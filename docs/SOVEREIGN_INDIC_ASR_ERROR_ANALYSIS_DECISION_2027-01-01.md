# SOVEREIGN Indic ASR error-analysis decision — 1 Jan 2027

## Decision

Keep the upstream pretrained SOVEREIGN INT4 pack (native CPU runtime, beam 4) as the only release baseline. Do not promote the current TinyASR adaptations, do not replace beam 4 with language-specific beams, and do not train on any benchmark/test material.

The next research step is a data-backed Odia and long-utterance diagnosis, followed by a separately licensed TRAIN-only student experiment. The completed evidence does not yet establish a statistically reliable challenger.

## Completed matched FLEURS evidence

All systems below used the same 90-clip FLEURS validation manifest (30 Assamese, 30 Bengali and 30 Odia); publisher TEST was not accessed. Manifest SHA-256:
`f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d`.

| System | Macro WER | Macro CER | Mean CPU latency/clip |
|---|---:|---:|---:|
| SOVEREIGN upstream INT4, beam 4 | 18.826% | 4.640% | 0.398 s |
| Hima-ASR Q4 ONNX | 18.048% | 4.514% | 1.402 s |
| IndicConformer-120M CTC ONNX | 18.714% | 4.815% | 0.650 s |

The paired, language-stratified utterance bootstrap gives Hima-minus-SOVEREIGN macro WER delta -0.800 pp, 95% CI [-2.548, +0.958] pp; CER delta -0.127 pp, 95% CI [-0.958, +0.658] pp. IndicConformer-120M-minus-SOVEREIGN WER delta is -0.096 pp, 95% CI [-1.868, +1.732] pp; CER delta +0.183 pp, 95% CI [-0.656, +1.134] pp. All intervals cross zero. Hima is approximately 3.52x slower than SOVEREIGN in this run; the 120M comparator is approximately 1.63x slower.

Sources:
- Competitive run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53102478994
- Aggregate artifact: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53102478994/artifacts/18386169077
- Error profile run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53102478925
- Beam sweep run: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53102478920

## Error profile signals (descriptive, 30 clips/language)

### Odia deserves a focused audit

On paired Odia clips, Hima had fewer word errors on 14 clips, SOVEREIGN on 2, and they tied on 14. At the aggregate level, Hima Odia WER was 18.74% versus 22.07% for SOVEREIGN on this 30-clip slice. This is a useful investigation signal, not a promotion claim: the overall paired confidence interval crosses zero and the sample is small.

Both systems share the same most frequent Odia character confusion: reference U+0B35 ORIYA LETTER VA emitted as U+0B71 ORIYA LETTER WA (six occurrences each in the aggregate profile). Because the confusion appears in both models, do not patch it with a blanket character replacement. First inspect the dataset's text convention, Unicode normalization, reference provenance, and whether the two glyphs are linguistically/orthographically interchangeable in the affected contexts. Any scoring normalization change must be pre-registered and applied identically to all models.

### Assamese is a counter-signal

On Assamese word-error clip outcomes, SOVEREIGN had fewer errors on 12 clips, Hima on 7, and 11 tied. Hima therefore is not a uniformly better teacher across these three languages. Bengali outcomes were nearly even: SOVEREIGN better on 11 clips, Hima on 10, 9 ties.

### Longer utterances are a descriptive risk area

Both systems showed higher error rates on >10-second FLEURS clips than on 5–10-second clips in the reported profile. The effect is strongest in the Hima Bengali slice and is also visible for SOVEREIGN Odia. These buckets are small and non-random; treat them as a stratification hypothesis, not causal evidence. The next test should stratify duration and recording condition before changing chunking or VAD.

## Decoder selection did not justify language-specific beams

The beam sweep selected Assamese 6, Bengali 6 and Odia 2 on a separate tuning slice, then evaluated them on a disjoint 90-clip validation slice. The selected per-language beams produced macro WER 19.010% and CER 4.929%, versus beam-4 baseline 18.826% and 4.640%. Paired delta was +0.189 pp WER (95% CI [-0.331, +0.781]) and +0.286 pp CER (95% CI [-0.027, +0.758]). Mean latency also rose from 0.434 s to 0.456 s. Retain beam 4; do not ship the language-specific selection.

## Next experiments — in order

1. **Completed the exploratory DiarBench comparison.** The run compared SOVEREIGN INT4 and local Hima on 80 selected Bengali/Odia clips from 20 recording clusters per language. Hima reduced macro WER from 45.467% to 41.107% (paired recording-bootstrap improvement 4.292 pp, 95% CI [-0.040, +8.704], narrowly crossing zero) and macro CER from 34.088% to 25.440% (improvement 8.595 pp, 95% CI [+4.449, +12.975]). Hima was about 4.92x slower (0.534 vs 0.109 s/clip). This is a small, single-release test-split sample from Sarvam, the Saaras provider, so it is exploratory and excluded from training; it does not justify promotion. Paid Saaras calls remained disabled. See [the report](SOVEREIGN_INDIC_DIARBENCH_PILOT_RESULTS_2027-01-01.md).
2. **Odia error audit without text leakage.** Re-run the pinned FLEURS validation inference in a private runner and compute in-memory, aggregate-only Unicode confusion counts, duration buckets, insertion/deletion/substitution counts, and paired per-recording/utterance outcomes. Do not export references, hypotheses, raw audio, or per-utterance metrics. Specifically inspect VA/WA, vowel-sign confusions, and the relative contribution of deletions versus substitutions.
3. **Duration-stratified evaluation.** On licensed, non-test data, predefine 1–5 s, 5–10 s and >10 s groups; balance by speaker/recording; report language × condition × duration. Only then evaluate VAD/chunk-size/context changes. Do not tune on the current 90-clip evaluation slice.
4. **Use only authorized TRAIN data for learning.** Common Voice 28.0 is a potential CC0 source, but the Mozilla Data Collective terms and authenticated download must first be accepted/completed by the account holder. Use only source TRAIN; preserve a speaker-disjoint private DEV split; never include source DEV/TEST, “Other”, or invalidated rows in training. Vaani/SraVaani gated assets stay out until access is authorized.
5. **Small, falsifiable student experiment.** Begin with one Odia-targeted adaptation plus a balanced Assamese/Bengali replay mixture, use an untouched pretrained baseline, and pre-register checkpoint selection. Do not use Hima or IndicConformer outputs as training labels until their redistribution/derivative-data rights are confirmed. Compare on a new speaker-disjoint DEV set and a separate natural-speech holdout.
6. **Promotion gate.** No candidate is promotion-eligible unless native-runtime WER improves with a paired recording/speaker-cluster 95% CI entirely below zero on the primary independent holdout, CER does not materially regress, no target language has a material regression, latency/size remain within the product budget, and license/data lineage is cleared. Keep the current release route unchanged until every gate passes.

## Current natural-speech run

Workflow: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53170097217

The inference completed and uploaded aggregate artifact [18414766183](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53170097217/artifacts/18414766183). The workflow was marked failed only because its final assertion looked for `publisher_test_accessed` at the top level, although the report correctly stores it under `dataset.publisher_test_accessed`. The correction and a unit-test regression guard are included in the next commit; a clean re-run is triggered there. The benchmark report records 80 clips, 40 per language, 20 recording clusters per language, 7.626 audio minutes, manifest SHA-256 `ad9701ba7e074e8e2339d213640c5dedac5b82c9dfa257bd3f7627a072956a69`, and ₹0 paid API spend.

## Safety and release boundaries

- No publisher TEST rows are used for training.
- No private Common Voice, Vaani, or DiarBench audio/transcripts are committed or uploaded.
- No paid Saaras/Gemini calls are implied by this plan.
- No checkpoint, model pack, or production routing is changed.
- All benchmark-derived error profiles remain aggregate-only.
