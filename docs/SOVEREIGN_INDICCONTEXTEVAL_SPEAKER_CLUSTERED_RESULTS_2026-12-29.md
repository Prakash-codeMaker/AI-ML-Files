# SOVEREIGN — IndicContextEval speaker-clustered code-mixing CPU benchmark

**Evaluation date:** 29 December 2026  
**Completed inference:** GitHub Actions run [52524831906](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52524831906)  
**Privacy-safe artifact:** `sovereign-indiccontexteval-speaker-grouped-asr` (metrics JSON, prediction error counts and opaque segment hashes only; no audio, references, hypotheses, speaker IDs or demographics).  
**Result status:** Metrics and speaker-cluster bootstrap are valid and complete. The original CLI process exited non-zero after metrics writing because its final console formatter requested two keys that do not exist. That presentation bug is fixed and the full benchmark is being rerun under [run 6](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52551984895). Do not confuse the formatter failure with an inference failure; the uploaded metrics artifact was complete.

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
| Pravega beam+LM | 228 | 18.30% | 17.84% | 5.47% | 0.251 | 2.93 s |
| IndicConformer INT8 CTC | 228 | 17.78% | 17.17% | 5.02% | 0.120 | 1.40 s |
| **IndicConformer INT8 RNNT** | 228 | **17.06%** | **16.33%** | 5.11% | 0.172 | 1.99 s |
| SraVaani 1.5 community Q8 GGUF | 228 | 24.02% | 23.93% | 17.06% | **0.113** | **1.39 s** |

RNNT is 1.26 percentage points better than Pravega on macro WER and has a paired speaker-cluster 95% interval of **+0.42 to +2.08 points** (positive means candidate improvement). That interval excludes zero. RNNT also improves macro CER from 5.47% to 5.11%, while its mean RTF is about 31% lower than Pravega's.

CTC's macro WER improvement is +0.50 points, but its 95% interval [-0.39, +1.37] crosses zero. CTC has the best macro CER (5.02%) and the fastest IndicConformer latency, but the data does not establish a statistically decisive aggregate WER win over Pravega.

The Q8 GGUF conversion is substantially worse in native-script accuracy: -5.73 WER points relative to Pravega, with 95% speaker-cluster interval [-7.44, -4.00]. It is fast, but its native CER is 17.06% versus 5.47% for Pravega. Do not use this conversion for accuracy-oriented routing.

## Per-language native-script WER and paired uncertainty

| Language | Speakers | Segments | Pravega | CTC | RNNT | Q8 GGUF |
|---|---:|---:|---:|---:|---:|---:|
| Bengali | 30 | 89 | 17.54% | 16.78% | **15.19%** | 22.86% |
| Hindi | 30 | 81 | 16.31% | 15.08% | **14.34%** | 24.41% |
| Odia | 19 | 58 | **21.04%** | 21.48% | 21.65% | 24.78% |

Speaker-cluster bootstrap improvement over Pravega:

| Candidate | Bengali improvement (95% CI) | Hindi improvement (95% CI) | Odia improvement (95% CI) | Macro improvement (95% CI) |
|---|---|---|---|---|
| CTC | +0.77 pp [-0.65, +2.14] | +1.23 pp [+0.05, +2.39] | -0.49 pp [-2.42, +1.35] | +0.50 pp [-0.39, +1.37] |
| RNNT | +2.38 pp [+1.03, +3.82] | +2.00 pp [+0.84, +3.18] | -0.61 pp [-2.43, +1.17] | **+1.26 pp [+0.42, +2.08]** |
| Q8 GGUF | -5.39 pp [-7.93, -3.10] | -8.07 pp [-12.14, -4.50] | -3.72 pp [-6.62, -1.06] | -5.73 pp [-7.44, -4.00] |

The directional result is consistent for RNNT in Bengali and Hindi: the speaker-cluster intervals exclude zero and favour RNNT. Odia does not improve for either IndicConformer head in this sample, though the Odia interval crosses zero. This supports a language-aware fallback strategy for Odia, not a claim that a production router has already been validated.

## Code-mixing and speech style

Native WER by code-mixing flag:

| Model | Code-mixed | Not code-mixed |
|---|---:|---:|
| Pravega beam+LM | 20.01% | 14.32% |
| IndicConformer CTC | 19.14% | 13.95% |
| IndicConformer RNNT | **18.30%** | **13.11%** |
| SraVaani Q8 GGUF | 29.91% | 14.21% |

Native WER by speech style:

| Model | Read | Extempore |
|---|---:|---:|
| Pravega beam+LM | 15.72% | 21.62% |
| IndicConformer CTC | 15.44% | 20.23% |
| IndicConformer RNNT | **14.04%** | **20.40%** |
| SraVaani Q8 GGUF | 19.99% | 30.93% |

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

The model revisions, dataset revision, sample seed, selected speaker/segment counts, reference policy, metrics and cluster bootstrap are captured in the benchmark artifact. The runner's final console formatter had a schema mismatch after all metrics were written; the report is derived from the complete artifact, not the failed stdout. The formatter has been corrected and is being validated in [run 52551984895](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52551984895).

The run's artifact contains no speaker IDs, demographics, raw audio, transcript references or ASR hypotheses.
