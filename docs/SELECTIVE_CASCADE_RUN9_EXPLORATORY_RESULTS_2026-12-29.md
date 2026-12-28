# SOVEREIGN selective cascade — first exploratory result

**Source artifact:** GitHub Actions Run 9, `52354338442`  
**Artifact:** `sovereign-real-speech-cpu-evidence-52354338442`  
**Dataset:** Google FLEURS validation, pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`  
**Scope:** 240 exactly waveform-matched clips across Bengali, Hindi, Kannada, Malayalam, Marathi, Punjabi and Telugu? No — the exact shared set is **Bengali, Hindi, Kannada, Malayalam, Marathi, Punjabi, Tamil and Telugu** (30 clips per language).  
**Test split:** Not accessed.

## Pairing and model evidence

Pravega produced 360 predictions across 12 languages; the third-party SraVaani INT8 conversion produced 240 predictions across its eight declared languages. The analysis correctly restricts Pravega to those eight shared languages, then requires a one-to-one waveform SHA-256 match and equal language/reference before scoring. One SraVaani row had no emitted token confidence; 239/240 did, above the pre-registered 80% minimum coverage gate.

No speaker IDs were present in the sampled predictions. The risk models therefore use **five-fold stratified clip-level CV**, not speaker-grouped CV. Bootstrap uncertainty is clip-level and stratified by language.

| Baseline | Micro WER | Micro CER | Mean inference |
|---|---:|---:|---:|
| Always SraVaani INT8 | 24.84% | 16.33% | 0.988 s |
| Always Pravega beam+LM | 20.19% | 8.85% | 2.572 s |

These mean latencies are measured on the same artifact's per-clip inferences. They are not comparable to median figures elsewhere in the PR without accounting for the different summary statistic and run setup.

## Objective-specific cross-fitted risk models

| Objective | Brier score | 10-bin ECE | Validation method |
|---|---:|---:|---|
| Predict Pravega lower WER | 0.2442 | 0.0870 | 5-fold stratified clip CV |
| Predict Pravega lower CER | 0.2356 | 0.0990 | 5-fold stratified clip CV |

Features were limited to SraVaani token-confidence summaries, waveform-quality descriptors, duration and language. Pravega transcript text, confidence, and cross-model disagreement were excluded. Reference-derived edit counts were labels only.

## WER-optimised cascade threshold sweep

The fallback probability is the cross-fitted estimate that Pravega will make fewer word edits than SraVaani. Latency estimates are sequential SraVaani inference plus Pravega inference on fallback clips; they exclude model loading, memory residency and CPU contention.

| Threshold | Fallback rate | WER | CER | Mean sequential latency | Δ WER vs Pravega (95% CI) | Δ CER vs Pravega (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 92.9% | 19.91% | 8.84% | 3.375 s | -0.28 pp [-0.66, +0.09] | -0.02 pp [-0.27, +0.24] |
| 0.35 | 79.2% | 20.00% | 9.54% | 3.065 s | -0.18 pp [-0.69, +0.36] | +0.69 pp [+0.13, +1.31] |
| 0.45 | 60.0% | 20.10% | 10.12% | 2.584 s | -0.09 pp [-0.85, +0.65] | +1.27 pp [+0.57, +1.98] |
| 0.55 | 39.2% | 21.09% | 11.48% | 2.053 s | +0.90 pp [-0.12, +1.84] | +2.62 pp [+1.73, +3.56] |
| 0.65 | 20.4% | 22.42% | 13.28% | 1.570 s | +2.23 pp [+0.58, +4.01] | +4.42 pp [+3.00, +5.97] |
| 0.75 | 6.7% | 23.43% | 14.83% | 1.181 s | +3.25 pp [+1.42, +5.16] | +5.97 pp [+4.32, +7.82] |
| 0.85 | 2.1% | 24.06% | 15.62% | 1.024 s | +3.87 pp [+2.01, +5.83] | +6.77 pp [+5.04, +8.60] |

## CER-optimised cascade threshold sweep

| Threshold | Fallback rate | WER | CER | Mean sequential latency | Δ WER vs Pravega (95% CI) | Δ CER vs Pravega (95% CI) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.25 | 97.9% | 20.00% | 8.82% | 3.512 s | -0.18 pp [-0.42, 0.00] | -0.03 pp [-0.12, +0.02] |
| 0.35 | 79.6% | 20.10% | 9.13% | 3.097 s | -0.09 pp [-0.60, +0.37] | +0.27 pp [-0.14, +0.68] |
| 0.45 | 55.8% | 20.76% | 10.08% | 2.560 s | +0.58 pp [-0.40, +1.63] | +1.23 pp [+0.43, +2.08] |
| 0.55 | 39.6% | 21.62% | 11.48% | 2.147 s | +1.43 pp [-0.02, +3.02] | +2.62 pp [+1.26, +4.14] |
| 0.65 | 24.2% | 22.88% | 13.40% | 1.709 s | +2.69 pp [+1.02, +4.56] | +4.55 pp [+2.78, +6.31] |
| 0.75 | 9.6% | 23.73% | 14.92% | 1.312 s | +3.55 pp [+1.69, +5.47] | +6.07 pp [+4.38, +7.87] |
| 0.85 | 2.9% | 24.31% | 15.70% | 1.080 s | +4.12 pp [+2.17, +6.03] | +6.85 pp [+5.11, +8.65] |

All paired intervals above use **1,000 paired clip-bootstrap replicates stratified by language**; negative deltas favour the cascade. No confidence interval is speaker-clustered because the source artifact did not expose speaker IDs.

## What this pilot establishes

1. **The risk signal can be used to produce a tunable operating curve.** Raising the escalation threshold progressively lowers Pravega fallback usage and average sequential latency.
2. **It does not beat Pravega beam+LM on accuracy at comparable latency.** The near-Pravega operating points use fallback on 93–98% of clips, run slower than Pravega alone, and paired WER/CER intervals cross zero.
3. **At lower escalation rates, the system is faster but less accurate than Pravega.** For example, the WER-oriented 0.55 threshold uses fallback on 39.2% of clips and estimates 2.053 s mean sequential latency versus 2.572 s for always-Pravega, but has +0.90 pp WER and +2.62 pp CER relative to Pravega; the CER regression interval excludes zero.
4. **The cascade is an accuracy/latency slider, not a quality win.** It may be useful under a latency budget when some loss relative to Pravega is acceptable, but SraVaani alone is still faster. The routing complexity is not yet justified for a default.
5. **No threshold should be promoted from this report.** Thresholds were examined on OOF development predictions from the same validation sample; there is threshold selection bias. Lock a policy on DEV and validate once on an untouched TEST set.

## Next decision

Keep the fixed backend profiles. Retain the cascade as an experimental research branch only. Add speaker-disjoint, spontaneous, noisy, telephony and code-switch datasets before re-evaluating. Measure model-load/cold-start cost, peak RAM, CPU contention and warm latency on the intended device. Do not claim a commercial competitor win from this pilot.

This result uses the Run 9 validation artifact and does not include audio files or rerun inference.