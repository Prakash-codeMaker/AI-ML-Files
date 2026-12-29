# SOVEREIGN — IndicContextEval speaker-clustered code-mixing CPU benchmark

**Evaluation date:** 29 December 2026  
**Initial inference:** [run 52524831906](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52524831906) wrote a complete metrics artifact but exited non-zero in a final console formatter.  
**Validated clean rerun:** [run 52551984895](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52551984895) completed successfully, including the same matched inference, regression tests, dataset checks and artifact upload.  
**Privacy-safe rerun artifact:** artifact `18158193378`, `sovereign-indiccontexteval-speaker-grouped-asr` (metrics JSON, prediction error counts and opaque segment hashes only; no audio, references, hypotheses, speaker IDs or demographics).  
**Result status:** use the clean rerun numbers below as canonical; they supersede the first-run point estimates. The evaluation protocol and dataset sample are unchanged.

## Evaluation design

- Dataset: `ai4bharat/IndicContextEval`
- Immutable dataset revision: `d9c03758652771b6ac9dc98d06a5ba6e15c6bd5a`
- Immutable project README revision: `fe8f683740d6b3d814d8f671d9786ddc37da47c5`
- License: CC BY 4.0.
- Dataset is evaluation-only. The named language splits are used; no training or tuning is performed on any selected row.
- Languages: Bengali, Hindi and Odia. Assamese is not present in this particular pilot.
- Speakers selected: Bengali 30, Hindi 30, Odia 19 (all available Odia speakers).
- Segments: Bengali 89, Hindi 81, Odia 58; 228 total.
- Selection: deterministic, speaker-balanced, at most one clip per available `code_mixing × speech_style` stratum per speaker.
- Seed: 20261229.
- Reference metrics: primary native-script reference without entity tags, with per-segment WER error cap of 2× reference length; a separate surface-form/no-brackets score is reported as a sensitivity metric. The normalizer is SOVEREIGN NFC/casefold/punctuation normalization, not claimed to be exact Indic NLP Library parity.
- Uncertainty: 2,000 paired speaker-cluster bootstrap replicates, resampling whole speakers within each language. Speaker IDs are never written to output artifacts.

## Aggregate native-script accuracy

| System | Segments | Macro WER | Micro WER | Macro CER | Mean RTF | p50 latency |
|---|---:|---:|---:|---:|---:|---:|
| Pravega beam+LM | 228 | 18.30% | 17.84% | 5.47% | 0.138 | 1.58 s |
| IndicConformer INT8 CTC | 228 | 17.78% | 17.19% | **5.01%** | **0.075** | **0.87 s** |
| **IndicConformer INT8 RNNT** | 228 | **17.22%** | **16.49%** | 5.08% | 0.107 | 1.22 s |
| SraVaani 1.5 community Q8 GGUF | 228 | 24.13% | 24.03% | 17.08% | **0.096** | 1.16 s |

On the clean rerun, RNNT is 1.10 percentage points better than Pravega on macro WER, with a paired speaker-cluster 95% interval of **+0.25 to +1.92 points** (positive means candidate improvement). That interval excludes zero. RNNT improves macro CER from 5.47% to 5.08%; mean RTF is 0.107 versus 0.138 for Pravega on this runner.

CTC's macro WER improvement is +0.50 points, but its rerun 95% interval [-0.45, +1.40] crosses zero. CTC has the best macro CER (5.01%) and the fastest latency/RTF, but the data does not establish a statistically decisive aggregate WER win over Pravega.

The Q8 GGUF conversion is substantially worse in native-script accuracy: -5.84 WER points relative to Pravega, with 95% speaker-cluster interval [-7.56, -4.06]. It is fast, but its native CER is 17.08% versus 5.47% for Pravega. Do not use this conversion for accuracy-oriented routing.

## Per-language native-script WER and paired uncertainty

| Language | Speakers | Segments | Pravega | CTC | RNNT | Q8 GGUF |
|---|---:|---:|---:|---:|---:|---:|
| Bengali | 30 | 89 | 17.54% | 16.78% | **15.95%** | 22.86% |
| Hindi | 30 | 81 | 16.31% | 15.18% | **14.05%** | 24.56% |
| Odia | 19 | 58 | **21.04%** | 21.39% | 21.65% | 24.96% |

Speaker-cluster bootstrap improvement over Pravega:

| Candidate | Bengali improvement (95% CI) | Hindi improvement (95% CI) | Odia improvement (95% CI) | Macro improvement (95% CI) |
|---|---|---|---|---|
| CTC | +0.77 pp [-0.63, +2.12] | +1.14 pp [0.00, +2.26] | -0.40 pp [-2.43, +1.54] | +0.50 pp [-0.45, +1.40] |
| RNNT | +1.59 pp [+0.32, +2.91] | +2.30 pp [+1.11, +3.46] | -0.61 pp [-2.37, +1.20] | **+1.10 pp [+0.25, +1.92]** |
| Q8 GGUF | -5.39 pp [-7.93, -3.11] | -8.22 pp [-12.27, -4.57] | -3.90 pp [-6.81, -1.09] | -5.84 pp [-7.56, -4.06] |

The clean rerun preserves the central result: RNNT improves Bengali and Hindi with speaker-cluster intervals excluding zero, while Odia does not improve by point estimate and its interval crosses zero. CTC remains the lower-latency/lower-CER alternative, without a statistically decisive aggregate WER win. These results support an opt-in research preview, not a default route.

## Code-mixing and speech style

Native WER by code-mixing flag:

| Model | Code-mixed | Not code-mixed |
|---|---:|---:|
| Pravega beam+LM | 20.01% | 14.32% |
| IndicConformer CTC | 18.88% | 14.42% |
| IndicConformer RNNT | **18.53%** | **13.16%** |
| SraVaani Q8 GGUF | 29.94% | 14.42% |

Native WER by speech style:

| Model | Read | Extempore |
|---|---:|---:|
| Pravega beam+LM | 15.72% | 21.62% |
| IndicConformer CTC | 15.44% | 20.29% |
| IndicConformer RNNT | **14.25%** | **20.45%** |
| SraVaani Q8 GGUF | 20.12% | 30.99% |

Code-mixed and extempore speech remain harder than ordinary read/non-code-mixed speech across all systems. RNNT has the best native WER point estimate in both code-mixed and non-code-mixed subsets in this balanced sample, and clearly improves on the Q8 conversion.

## Routing and product decision

1. **Bengali/Hindi code-mixed ASR:** make IndicConformer RNNT the leading candidate for a limited, opt-in CPU route. Its improvement is speaker-cluster supported in this evaluation.
2. **Odia:** keep Pravega beam+LM as the conservative route for now. Neither IndicConformer head improved the point WER on the Odia sample.
3. **CTC:** retain as a separate candidate where lower CER / latency is more important; it is not the aggregate WER winner with decisive evidence.
4. **SraVaani Q8 GGUF:** do not route for transcript-accuracy use. It is speed-first but loses substantially in native-script WER/CER.
5. Do not change the default CLI route solely from this one dataset. First repeat with another independent conversational/code-mix corpus and validate on an untouched, speaker-disjoint held-out set.
6. Do not fine-tune on these evaluation rows. This run is for comparison and selection only.

## Limitations

- Only three languages; Assamese is absent.
- The balanced subset selects at most four clips per speaker, so this is not the full dataset.
- The evaluation split is language-named; there is no separate training/dev/test split to exploit. No tuning was done on this set.
- SraVaani Q8 uses automatic language detection, whereas Pravega and IndicConformer were routed with known language. This is a useful real-world operating-condition comparison, but not identical prompting conditions.
- Primary reference normalization is explicitly SOVEREIGN normalization, not exact Indic NLP parity.
- Results are CPU-only with four threads and depend on the pinned models/runtime. They are not evidence for GPU performance or all ordinary consumer CPUs.
- No real-world global superiority claim follows from one dataset.

## Reproducibility and provenance

The model revisions, dataset revision, sample seed, selected speaker/segment counts, reference policy, metrics and cluster bootstrap are captured in the benchmark artifact. The first run's console-formatter schema mismatch was fixed. The corrected run [52551984895](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52551984895) passed all workflow steps and uploaded the clean rerun artifact (ID `18158193378`). The table and bootstrap values in this document are derived from that clean rerun's `metrics/summary.json`.

The run's artifact contains no speaker IDs, demographics, raw audio, transcript references or ASR hypotheses.
