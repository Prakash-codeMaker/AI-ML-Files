# SOVEREIGN selective cascade

Use the completed CPU pilot artifact; do not rerun ASR merely to analyze thresholds.

1. Open Actions and select SOVEREIGN selective cascade analysis.
2. Supply the source CPU pilot run ID whose artifact contains predictions.jsonl.
3. Keep the default 1,000 bootstrap replicates unless an exploratory quick check is needed.
4. Review separate WER and CER objectives, fallback rate, paired intervals versus both single-model baselines and sequential latency.
5. Choose a threshold on DEV, lock it, and evaluate once on an untouched TEST set.

The risk estimator uses only SraVaani confidence/audio/duration/language features. It never uses Pravega transcript or confidence features. See docs/SELECTIVE_CASCADE_AND_RESEARCH_2026-12-29.md.
