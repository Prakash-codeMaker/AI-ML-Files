# PRISM-R1 candidate: speaker-safe DEV residual sampling

**Status:** Research component and test harness only. No model-quality claim.  
**Version:** PRISM-R1 candidate v1.1  
**Historical fidelity:** This is not the missing SOVEREIGN PRISM 0.2.6 kernel and must not be labelled as its recovery.

## Why this component exists

The historical PRISM design notes describe language-conditioned grapheme residual analysis and residual-informed TRAIN sampling. The original 0.2.6 implementation archive remains unavailable. This PR adds a narrow, independently versioned candidate that can be tested without inventing the contents of that archive.

## Pipeline

1. \`grapheme_residuals.py\` accepts DEV predictions only. It requires one \`dataset_id\`, immutable 40-character \`dataset_revision\`, verified \`speaker_scope\` (\`global\` or \`language\`), and HMAC-SHA256 speaker pseudonyms. Text is NFC-normalized, segmented into Unicode extended grapheme clusters, and deterministically aligned.
2. The residual profile contains only the pseudonymized DEV speaker inventory, not raw speaker IDs, paths or audio.
3. \`residual_sampler.py\` accepts TRAIN rows only and requires the exact same dataset ID/revision and speaker scope. It rejects any TRAIN speaker HMAC that appears in DEV, as well as a revision mismatch.
4. Base language mass is proportional to square-root licensed TRAIN hours. A bounded per-example boost uses DEV grapheme residual risk. Within each language, speaker and repeated-exact-phrase group-mass caps are applied iteratively.
5. The final output reports both concentration constraints, cap iteration counts, effective sample size and realized language mass. A trainer must reject the weights when \`all_concentration_caps_satisfied\` is false.

## Formula

For language \`l\` and grapheme \`g\`:

\`risk_l(g) = min(1, (sub_l(g) + del_l(g) + insertion_after_l(g)) / reference_support_l(g))\`

For a TRAIN transcript \`x\` with graphemes \`g_i\`:

\`R_l(x) = mean_i risk_l(g_i)\`

\`boost(x) = min(max_residual_boost, 1 + residual_strength * R_l(x))\`

For \`H_l\` TRAIN audio hours, the language target mass is:

\`p_l = sqrt(H_l) / sum_j sqrt(H_j)\`

Raw row weights start at \`p_l / N_l * boost(x)\`. Speaker and phrase caps alter within-language allocation only; language totals are restored to \`p_l\` after capping.

## Overlapping concentration caps

Speaker groups and exact-transcript phrase groups overlap. One capping pass can redistribute mass into a group constrained by the other partition. The implementation alternates the two capped-mass redistributions, checks both partitions after every cycle, and stops only when both pass, the weights stop moving, or the iteration ceiling is reached. Infeasible constraints are reported, not hidden. No combined training experiment may proceed when the final diagnostic is false.

## Run locally

\`\`\`bash
python -m pip install 'regex>=2024.11'
python -m unittest discover -s experiments -p 'test_prism_r1.py' -v
python experiments/prism_r1/grapheme_residuals.py \\
  --predictions experiments/fixtures/prism_r1/dev_predictions.synthetic.jsonl \\
  --output /tmp/sovereign_prism_r1_dev.json
python experiments/prism_r1/residual_sampler.py \\
  --train-manifest experiments/fixtures/prism_r1/train_manifest.synthetic.jsonl \\
  --dev-residual-profile /tmp/sovereign_prism_r1_dev.json \\
  --output /tmp/sovereign_prism_r1_weights.json
\`\`\`

Fixtures are synthetic and prove software behavior only. They are not speech data or recognition results.

## Required experiment before any claim

Use one lawfully accessed, immutable dataset revision with verified global/language speaker-ID semantics. Build canonical speaker-disjoint TRAIN and DEV manifests. Generate DEV predictions from a selected frozen baseline; create TRAIN weights; compare uniform sampling with PRISM-R1 sampling under identical model revision, tokenizer, training examples, optimizer, seed, update count and checkpoint selection. Run at least three seeds. Keep TEST sealed until all policies are frozen.

Report per-language WER/CER, grapheme CER, macro/micro scores, speaker-cluster uncertainty intervals, training throughput, parameter count, peak memory and end-to-end latency. A gain on a synthetic fixture, FLEURS read speech alone, or the DEV set is not proof of improved real-world Indic ASR.

## Current research boundary

- No PRISM-R1 optimizer step or ASR fine-tuning has been run.
- No new WER/CER score or trained checkpoint is claimed.
- Original PRISM 0.2.6 source remains unrecovered.
- IndicVoices remains gated; no gate was bypassed or accepted by this code.
- The earlier 200-recording FLEURS TEST subset is exposed and must not be reused for tuning or final claims.
- No paid API, paid job, rented accelerator or gated data was used.
