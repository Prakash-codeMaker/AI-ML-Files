# SOVEREIGN Indic ASR competitive benchmark — 31 Dec 2026

## Executive status

The benchmark harness and local SOVEREIGN reference evaluation completed successfully in [workflow #53002712933](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53002712933), then passed a clean end-to-end rerun in [workflow #53010646410](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53010646410) after the Gemini price estimate was aligned with Google's current published blended price. The latest artifact is [18347779068](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53010646410/artifacts/18347779068). Both runs used 90 FLEURS validation clips (30 Assamese, 30 Bengali, 30 Odia), a pinned validation manifest and aggregate-only output.

**This is not yet a Saaras/SraVaani/Gemini head-to-head.** SOVEREIGN was evaluated; all three external providers were marked skipped because the GitHub Actions environment had no required provider credentials/access. No paid API calls were made. The paid-provider switches remain off by default.

## SOVEREIGN reference result

| Language | Clips | WER | CER |
|---|---:|---:|---:|
| Assamese | 30 | 18.75% | 4.47% |
| Bengali | 30 | 15.66% | 4.19% |
| Odia | 30 | 22.07% | 5.26% |
| **Macro mean** | **90** | **18.83%** | **4.64%** |
| Micro pooled | 90 | 18.90% | 4.66% |

- Model: current SOVEREIGN upstream pretrained INT4 CPU pack (not the unpromoted replay checkpoint).
- Runtime: pinned local Linux CPU C API, two threads, beam 4.
- Mean inference latency: 0.4854 seconds/clip; real-time factor 0.0399 on the runner. Treat latency as runner-specific; vendor APIs will have network and queue overhead.
- Manifest SHA-256: `f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d`.
- Total audio: 18.243 minutes.
- Publisher TEST was not accessed; the materializer explicitly reported `publisher_test_split_accessed=false`.
- Raw transcripts and per-utterance hypotheses were not persisted; the report keeps audio hashes and aggregate counts only.

Artifact: [aggregate competitor benchmark report, artifact 18345726194](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53002712933/artifacts/18345726194).

## External-provider status

| Provider | Intended endpoint/model | Current result |
|---|---|---|
| SraVaani 1.5 | Local CPU inference from `ARTPARK-IISc/SraVaani-1.5` | Skipped: gated repo access token was not present in Actions secrets |
| Sarvam Saaras v4 | REST `saaras:v4` transcription | Skipped: API key absent and paid API opt-in false |
| Google Gemini Transcribe 1 | Vertex AI `gemini-transcribe-1`, VERBATIM | Skipped: GCP service-account/project secrets absent and paid API opt-in false |

No external provider result or paired confidence interval is claimed. The harness has shared audio hashes, a common text normalizer, macro/micro WER and CER, latency/RTF, and paired language-stratified utterance bootstrap intervals (2,000 iterations) ready for any provider that is enabled.

The benchmark code and workflow are:
- [`experiments/benchmark_indic_competitors.py`](../experiments/benchmark_indic_competitors.py)
- [`sovereign-indic-competitive-benchmark.yml`](../.github/workflows/sovereign-indic-competitive-benchmark.yml)

## Public reported context — not a same-audio comparison

The current [SraVaani 1.5 model card](https://huggingface.co/ARTPARK-IISc/SraVaani-1.5) reports FLEURS WER of 17.45% Assamese, 14.51% Bengali, and 18.38% Odia. Its card describes a gated ~458M-parameter FastConformer/TDT-CTC model, MIT licensed, with an FP16 TorchScript release (~940 MB). On those published FLEURS numbers, SOVEREIGN's current same-day sample is higher by roughly 1.30, 1.15, and 3.69 percentage points respectively. **Do not treat that as a controlled ranking:** the public card does not establish that its exact audio rows, exclusions, normalization and decoding match this 90-clip manifest.

### Stronger public peer comparison from Project Vaani

The [December 2026 Project Vaani SraVaani 1.5 evaluation](https://vaani.iisc.ac.in/models/sravaani-1.5) also compares SraVaani 1.5 with Sarvam Saaras v4 and Gemini 3.5 Transcribe on the same available test sets within each language. Its per-language average WER figures are:

| Language | SraVaani 1.5 | Saaras v4 | Gemini 3.5 Transcribe |
|---|---:|---:|---:|
| Assamese | 13.70% | 15.75% | 20.90% |
| Bengali | 14.49% | 17.74% | 17.09% |
| Odia | 22.33% | 20.40% | 28.74% |
| **Unweighted mean of these three rows** | **16.84%** | **17.96%** | **22.24%** |

This is a useful published, common-test-set reference for SraVaani vs Saaras vs **Gemini 3.5 Transcribe**. It is not our 90-clip FLEURS manifest, and Gemini 3.5 Transcribe must not be conflated with the newer **Gemini Transcribe 1** API target in this workflow. The three-row means above are simple averages of the published per-language rows, not a separately published aggregate or a statistical test.

ARTPARK also hosts a [running SraVaani multilingual demo Space](https://huggingface.co/spaces/ARTPARK-IISc/SraVaani-Multilingual-ASR). Its [AI-agent instructions](https://huggingface.co/spaces/ARTPARK-IISc/SraVaani-Multilingual-ASR/agents.md) require an `HF_TOKEN` in an `X-HF-Authorization: Bearer ...` header on every request, including the first. So the demo is a possible hosted route but it is not anonymous; this run did not call it. The current workflow instead loads the gated model weights locally.

Sarvam documents `saaras:v4` as its current STT model, supports Assamese/Bengali/Odia, and limits the synchronous REST endpoint to 30 seconds per file. Its public pay-as-you-go rate is ₹0.49/minute before GST; batch supports longer audio. Google documents `gemini-transcribe-1` synchronous transcription and lists Assamese, Bengali (India) and Oriya as Experimental readiness. The benchmark therefore uses a known-language hint and VERBATIM output for Gemini and a language-hinted `transcribe` mode for Saaras.

Official source links:
- [SraVaani 1.5 model card and FLEURS table](https://huggingface.co/ARTPARK-IISc/SraVaani-1.5)
- [Project Vaani SraVaani 1.5 common-test-set comparison](https://vaani.iisc.ac.in/models/sravaani-1.5)
- [ARTPARK SraVaani hosted demo and agent access instructions](https://huggingface.co/spaces/ARTPARK-IISc/SraVaani-Multilingual-ASR)
- [Sarvam Saaras model docs](https://docs.sarvam.ai/api/api-guides-tutorials/models/saaras)
- [Sarvam speech-to-text REST API and limits](https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/rest-api)
- [Sarvam pricing](https://www.sarvam.ai/api-pricing)
- [Google Gemini Transcribe 1 docs](https://docs.cloud.google.com/gemini/platform/models/gemini/transcribe-1)

## How to enable the missing comparisons

The repository owner must add these under **GitHub → repository Settings → Secrets and variables → Actions**. Do not paste secret values into chat or commit them.

1. `HF_TOKEN`: a Hugging Face read token for an account that has accepted access to the gated [SraVaani 1.5 model card](https://huggingface.co/ARTPARK-IISc/SraVaani-1.5).
2. `SARVAM_API_KEY`: Sarvam subscription key.
3. `GCP_SA_KEY`: Vertex AI service-account JSON.
4. `GCP_PROJECT_ID`: project ID with access to Gemini Transcribe 1.

After secrets are available, manually dispatch the workflow. Enable `run_sravaani` to attempt the gated local model. Paid calls require both `allow_paid_apis=true` and the individual `run_sarvam=true` and/or `run_gemini=true` input. For the current 18.243 audio minutes, published-rate estimates are approximately ₹8.94 ex GST for Saaras and US$0.05815 for Gemini; actual billing, minimums and taxes may differ. No spend has occurred in the runs documented here.

## Replay-balanced adaptation — separate experiment

[Workflow #52998382475](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52998382475) completed with 32 CPU updates on an equal-weight five-language mixture (Assamese, Bengali, Gujarati, Odia, Punjabi). The corrected evaluator explicitly selected `model_avg` for both untouched baseline and adapted checkpoint.

The EMA INT4 comparison on the same 90 Assamese/Bengali/Odia clips produced:

| Decoder | Pretrained INT4 WER / CER | Replay EMA INT4 WER / CER | Candidate delta |
|---|---:|---:|---:|
| Beam 4 | 18.826% / 4.640% | 18.882% / 4.658% | +0.056 pp WER / +0.018 pp CER |
| Beam 1 | 20.190% / 5.362% | 19.666% / 5.237% | -0.523 pp WER / -0.124 pp CER |

At beam 4 the candidate is fractionally worse; at beam 1 it is better. This decoder-dependent outcome is promising but inconclusive on 90 read-speech clips. The run itself marks the candidate `promotion_eligible=false`; no production bundle or route was changed.

Artifacts: [replay aggregate diagnostics, artifact 18345248963](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52998382475/artifacts/18345248963) and [verified 32-update checkpoint, artifact 18345064269](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52998382475/artifacts/18345064269).

## Cautious 64-update adaptation — native INT8/INT4

The separate cautious-adaptation checkpoint from [training workflow #52998346739](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52998346739) was exported and evaluated on the same 90 FLEURS validation clips with the native CPU C API. The native comparisons are [beam 1, workflow #53001143199](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53001143199) and [beam 4, workflow #53002638792](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53002638792).

| Decoder / pack | Macro WER | Macro CER | Δ WER vs upstream INT4 | Δ CER vs upstream INT4 | Relative latency |
|---|---:|---:|---:|---:|---:|
| Beam 1 — upstream INT4 | 20.190% | 5.362% | — | — | 1.000× |
| Beam 1 — adapted INT8 | 19.978% | 5.190% | -0.211 pp | -0.172 pp | 1.123× |
| Beam 1 — adapted INT4 | 20.246% | 5.415% | +0.056 pp | +0.053 pp | 0.992× |
| Beam 4 — upstream INT4 | 18.826% | 4.640% | — | — | 1.000× |
| Beam 4 — adapted INT8 | 19.218% | 4.746% | +0.393 pp | +0.106 pp | 0.970× |
| Beam 4 — adapted INT4 | 19.055% | 4.675% | +0.229 pp | +0.035 pp | 0.918× |

The small beam-1 improvement is specific to the adapted INT8 export and disappears at beam 4; the adapted INT4 export is slightly worse at both settings. The INT8 pack is about 12.3% slower at beam 1, while beam-4 latency is modestly lower for both adapted exports. Per-language results also show trade-offs rather than a uniform win. These results are decoder- and quantization-dependent and do not qualify the checkpoint for promotion.

## Replay-balanced adaptation — strengthened 64-update follow-up

The strengthened five-language replay experiment completed successfully in [workflow #53011029804](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53011029804), using 64 CPU TDT updates from the pretrained checkpoint. The training mixture was equal-weight Assamese, Bengali, Gujarati, Odia and Punjabi; Assamese/Bengali/Odia were adaptation targets, while Gujarati and Punjabi were replay languages. The workflow seeded `model_avg` from the pretrained weights, passed strict checkpoint/tokenizer preflight, and kept publisher TEST audio out of evaluation.

The checkpoint did move, but EMA smoothing retained only a small fraction of the live update:
- Live vs pretrained relative L2: `0.005536` (0.5536%).
- EMA vs pretrained relative L2: `0.000206` (0.0206%).
- Live vs EMA relative L2: `0.005336` (0.5336%).

The same 40-clip Python DEV smoke (8 clips per language across Assamese, Bengali, Odia, Gujarati and Punjabi) moved from 37.137% to 37.260% macro WER (+0.122 pp), while macro CER moved from 21.945% to 21.718% (-0.227 pp). Assamese WER regressed slightly; Gujarati WER regressed; Bengali WER was unchanged; Odia and Punjabi WER improved. This is a small read-speech diagnostic, not a powered quality test.

### Native CPU result — same 90 clips, beam 1 and beam 4

| Decoder / pack | Macro WER | Macro CER | Δ WER vs upstream INT4 | Δ CER vs upstream INT4 | Mean latency |
|---|---:|---:|---:|---:|---:|
| Beam 4 — upstream INT4 | 18.826% | 4.640% | — | — | 0.6361 s |
| Beam 4 — adapted INT8 | 19.214% | 4.730% | +0.388 pp | +0.090 pp | 0.6899 s |
| Beam 4 — adapted INT4 | 18.815% | 4.426% | -0.011 pp | -0.215 pp | 0.6346 s |
| Beam 1 — upstream INT4 | 20.190% | 5.362% | — | — | 0.5708 s |
| Beam 1 — adapted INT8 | 20.102% | 5.367% | -0.088 pp | +0.005 pp | 0.6452 s |
| Beam 1 — adapted INT4 | 19.958% | 5.388% | -0.231 pp | +0.027 pp | 0.5677 s |

The adapted INT4 export therefore has slightly lower macro WER at both beam settings, but the beam-4 WER difference is only 0.011 pp. It improves CER at beam 4 and slightly worsens CER at beam 1. Language-level movement is mixed: beam-4 INT4 improves Bengali but regresses Assamese and Odia; beam-1 INT4 improves Assamese and Odia WER, leaves Bengali WER unchanged, and slightly worsens CER for Bengali/Odia. Mean latency is effectively unchanged versus the baseline INT4 pack (about 0.2–0.6% lower in these runs). The adapted INT8 export is slower and is worse on both beam-4 accuracy metrics.

**Decision: not promotion-eligible.** The positive macro-WER movement is small, the CER and per-language results are not uniformly better, and the short Python DEV smoke does not show an overall WER gain. Keep upstream pretrained INT4 as the only release baseline. Treat the adapted INT4 result as a research signal worth retesting on a larger, speaker-disjoint natural-speech set, not as a model replacement. The workflow itself records `promotion_eligible=false`.

Artifacts: [aggregate diagnostics, artifact 18352415243](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53011029804/artifacts/18352415243) and [64-update checkpoint, artifact 18351112476](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53011029804/artifacts/18351112476).

## Same-checkpoint live-versus-global-model_avg diagnostic — 1 Jan 2027

[Workflow #53026752637](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53026752637) extracted the live and `model_avg` states from the exact same 64-update checkpoint (step 1064; SHA-256 `829fd756ccfd1437083ae910b957a44955e6c85bc945df2070d81b043c731ef2`). Both states were exported to INT8 and mixed INT4, then evaluated in the native Linux CPU C API on the same 90 FLEURS validation clips (30 each Assamese, Bengali, Odia) at beam 1 and beam 4. Publisher TEST was not accessed.

The native evaluation step completed. The workflow's final summary step failed before writing its combined summary because of a malformed per-language dictionary expression (`SyntaxError: ':' expected after dictionary key`). The four per-beam reports and checkpoint-state diagnostics were uploaded and inspected directly; the measured native results below come from those artifacts, not from the failed summary step. The workflow summary expression has since been corrected, and this expensive comparison is now manual-dispatch only to avoid an automatic repeat.

### Important averaging-semantics correction

The candidate previously called “EMA” is the trainer's Icefall `model_avg`, but it is **not an exponential moving average or a fine-tune-only average**. The pinned TinyASR Zapformer trainer imports Icefall's `update_averaged_model`; the pinned Icefall helper updates it using:

```python
weight_cur = average_period / batch_idx_train
weight_avg = 1 - weight_cur
model_avg = model_avg * weight_avg + model_cur * weight_cur
```

This is a cumulative average whose denominator is the absolute training step. In this run, `average-period=8`, the warm-start checkpoint was created at step 1000 with `model_avg` seeded as an exact copy of the pretrained model, and training ended at step 1064. Therefore, at step 1064, the cumulative average assigns approximately **1000/1064 = 93.985%** of its weight to the pretrained seed and only **64/1064 = 6.015%** to the fine-tuning trajectory. The measured closeness of `model_avg` to the pretrained weights is thus expected from the averaging arithmetic; it must not be interpreted as proof that fine-tune-only EMA rescued the candidate.

The pinned source references are the [TinyASR Zapformer trainer](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train/zapformer_v10/train.py), [Icefall checkpoint averaging helper](https://github.com/k2-fsa/icefall/blob/b7d623af542d6100cbe0e982bf69ca36dbc5fe83/icefall/checkpoint.py), and the [TinyASR checkpoint-averaging instructions](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train/README.md). TinyASR documents a separate fine-tuning approach: uniformly average the last 3–5 checkpoints from the learning-rate cooldown tail (a “model soup”).

### Checkpoint movement

| State | Relative L2 distance from pretrained |
|---|---:|
| Live weights | 0.005536 (0.5536%) |
| Global `model_avg` | 0.000206 (0.0206%) |
| Live vs global `model_avg` | 0.005336 (0.5336%) |

### Native CPU comparison

All values are macro means. Deltas are percentage points (pp) versus the upstream INT4 baseline at the same beam. “Global model_avg” refers to the cumulative warm-start average described above, not a fine-tune-only average.

| Decoder | Candidate | WER | CER | Δ WER | Δ CER |
|---|---|---:|---:|---:|---:|
| Beam 4 | Upstream INT4 | 18.826% | 4.640% | — | — |
| Beam 4 | Live INT8 | 22.206% | 6.050% | +3.380 | +1.409 |
| Beam 4 | Global model_avg INT8 | 19.214% | 4.730% | +0.388 | +0.090 |
| Beam 4 | Live INT4 | 23.609% | 6.903% | +4.783 | +2.263 |
| Beam 4 | Global model_avg INT4 | 18.815% | 4.426% | -0.011 | -0.215 |
| Beam 1 | Upstream INT4 | 20.190% | 5.362% | — | — |
| Beam 1 | Live INT8 | 23.734% | 6.554% | +3.545 | +1.193 |
| Beam 1 | Global model_avg INT8 | 20.102% | 5.367% | -0.088 | +0.005 |
| Beam 1 | Live INT4 | 24.910% | 6.926% | +4.720 | +1.564 |
| Beam 1 | Global model_avg INT4 | 19.958% | 5.388% | -0.231 | +0.027 |

The live checkpoint is worse than the global `model_avg` at every tested setting, and its absolute WER/CER is worse than the upstream INT4 baseline. However, the global `model_avg` is dominated by the pretrained seed (about 94%); its near-baseline score is not evidence that a fine-tune-only average would perform similarly. The same 90-clip result does show that the raw live endpoint from this short run is not usable as an inference candidate.

### Decision and next controlled test

- Keep the upstream pretrained INT4 pack as the only release baseline. No checkpoint is promoted.
- Do not describe this result as evidence that EMA is generally superior or that fine-tuning succeeded.
- The previous artifact uploaded only `epoch-1.pt`; it did not retain the periodic `checkpoint-1032.pt`, `checkpoint-1048.pt`, and `checkpoint-1064.pt` files. A cooldown-tail model soup cannot be reconstructed from the uploaded final checkpoint alone.
- The next matched experiment now has a prepared workflow in `.github/workflows/sovereign-tinyasr-indic-replay-cpu-finetune.yml`. It preserves the 64-update schedule and 90-clip manifest, finds the final three available snapshots in the cooldown window (step 1032–1064), and uses the pinned TinyASR `train/checkpoint.py` to uniformly average their live `model` states. It runs the DEV smoke check, exports the soup to INT8/INT4, and compares it with the global `model_avg` and upstream INT4 at native beam 1 and beam 4. Snapshot selection fails closed unless three valid checkpoints are present. The workflow is manual-dispatch-only; it has been committed to this draft PR but has not been run. No new training run, paid compute, external API call, merge or production promotion has occurred.

Artifacts: [same-checkpoint live-versus-global-average reports and diagnostics, artifact 18356476369](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53026752637). The artifact's filenames still use the legacy `ema-*` label; the values are the global `model_avg` state.

## Decision

- Keep the current pretrained INT4 runtime as the only validated release baseline.
- Do not claim superiority over Saaras, SraVaani or Gemini until their hypotheses are obtained on the exact same audio manifest and paired confidence intervals are calculated.
- The next external-model run is blocked only on gated/API credentials and paid-provider opt-in; the local benchmark harness, native runtime build and FLEURS materialization are verified.
- A larger, speaker-disjoint, spontaneous and code-switched evaluation is still required for release qualification.


## Competitive reality check — 1 Jan 2027

This section distinguishes measured SOVEREIGN performance from external published evidence. It is a strategy and evidence update, not a new head-to-head measurement.

### How close is SOVEREIGN?

Using the published Project Vaani per-language table above, the simple unweighted means across Assamese, Bengali and Odia are 16.84% for SraVaani 1.5, 17.96% for Saaras v4 and 22.24% for Gemini 3.5 Transcribe. SOVEREIGN's measured 18.83% macro WER on its own 90-clip FLEURS validation manifest is directionally:
- 1.99 percentage points higher than the three-row SraVaani mean.
- 0.87 percentage points higher than the three-row Saaras mean.
- 3.42 percentage points lower than the three-row Gemini 3.5 Transcribe mean.

**These differences are not an apples-to-apples ranking or confidence interval.** Project Vaani averaged multiple shared datasets per language; SOVEREIGN ran a specific 90-clip FLEURS validation slice. This suggests SOVEREIGN is within a small directional WER band of Saaras/SraVaani on this narrow language subset, but only the common-manifest run can determine whether it is actually ahead or behind. The Gemini result is Gemini 3.5 Transcribe, not Gemini Transcribe 1.

SOVEREIGN's local runtime is a genuine differentiator worth preserving: 0.4854 seconds mean inference latency per clip and 0.0399 RTF on the two-thread GitHub runner (about 25.1× real-time). This excludes network latency because inference is local. Do not extrapolate this to mobile hardware until it is measured there.

### Competitor capability and scale gap

| System | Current public positioning | Consequence for SOVEREIGN |
|---|---|---|
| SOVEREIGN current release | Upstream TinyASR INT4, local CPU; measured on three languages in this run | Strong footprint/offline baseline; accuracy and coverage need more evidence |
| SraVaani 1.5 | 67 languages/dialects; ~39,000 h transcribed speech; mixed-language transcription; 458M parameters | Need code-switch, broader language coverage and far more diverse speech |
| Sarvam Saaras v4 | 23 languages, five output modes, keyterm prompting, REST/batch/streaming interfaces | Need domain vocabulary, streaming and robust production interfaces |
| Gemini Transcribe 1 | 85+ languages; audio-file, long-form and live transcription; Assamese, Bengali (India) and Oriya listed as Experimental | Current documented target; language-specific accuracy remains unverified publicly |
| Indic-Transcribe Core/Flex | 27 languages, 1.2B parameters, code-mixing and automatic language identification; trained with 1.3M hours of audio | A more recent India-focused architecture/data-scale reference, not yet run on our FLEURS manifest |

Indic-Transcribe is an especially important new reference: the Bodhan AI × AI4Bharat technical overview describes its 1.2B-parameter Core/Flex family, coverage of 27 languages, code-mixed audio and automatic language ID, and 1.3 million hours of training audio. Those are model-author claims and do not replace independent evaluation. The available OIWER results are on a separate Voice of India benchmark with multi-reference scoring and must not be mixed numerically with this WER report.

### New no-payment SraVaani route

Project Vaani now advertises Vaani Studio API access for SraVaani 1.5 as free until **31 January 2027**, with no payment needed. The public instructions say to create an account, create an API key (shown once), and send WAV files up to 25 MB and 10 minutes; this route automatically detects language. This avoids relying on direct access to the gated Hugging Face checkpoint and is the fastest no-payment path for obtaining a SraVaani result.

The public service health endpoint currently reports the SraVaani 1.5 model loaded and ready and advertises `POST /v1/transcribe`; unauthenticated `GET /v1/models` returns HTTP 401. The detailed Vaani Studio quickstart is behind sign-in, so do not guess the key header, multipart fields or response schema. No audio was submitted and no account/API key was created in this investigation.

### What must change to win

1. **Evidence first:** run SraVaani 1.5 on the exact 90-clip manifest through the free Vaani Studio API, then add Saaras v4 and Gemini Transcribe 1 only when credentials and explicit paid-call authorization are present. Preserve the existing manifest hash and paired bootstrap.
2. **Stop relying on tiny update counts for a large quality jump:** the 32- and 64-update experiments did not produce a consistent beam-4 WER improvement. The larger competitors explicitly report tens of thousands to over a million hours of diverse/weakly-supervised speech. The next quality plan should be data-centric: speaker-disjoint Assamese/Bengali/Odia speech, natural/noisy and code-switched audio, careful transcript normalization, language-balanced sampling, and teacher-student distillation only where teacher checkpoint/API terms permit it.
3. **Add domain adaptation, not just a broad leaderboard chase:** the current evidence shows a potentially viable small offline CPU niche. Build a separate finance/customer-support evaluation with names, numbers, amounts, tickers, addresses, and code-switching; measure entity accuracy and downstream task success in addition to WER/CER.
4. **Close feature gaps:** add explicit evaluation for automatic language identification, chunked/streaming latency, vocabulary/keyterm biasing, word timestamps, and speaker attribution. Keep these separate from the current single-speaker read-speech WER score.
5. **Keep promotion gated:** no adapted checkpoint should replace upstream INT4 until quality improves on a larger speaker-disjoint set without language regressions and latency/footprint are measured on target edge devices.

### Current decision

SOVEREIGN is **near the published Saaras/SraVaani WER band only as a directional three-language signal**, and its measured local CPU speed is promising. It is **not yet demonstrated to outperform either on a controlled shared audio set**, and it is not yet a feature-equivalent speech platform. There is no reliable published same-language WER yet for Gemini Transcribe 1 to set a numeric gap. The fastest next milestone is the free SraVaani API head-to-head before its 31 January 2027 offer expires; the Vaani account/API key remains an external authentication prerequisite.

Official sources:
- Project Vaani SraVaani 1.5 comparison and free Vaani Studio trial: https://vaani.iisc.ac.in/models/sravaani-1.5
- Live Vaani Studio health endpoint: https://api.platforms.vaani-artpark.in/health
- Gemini Transcribe 1 capabilities and language readiness: https://docs.cloud.google.com/gemini/platform/models/gemini/transcribe-1
- Indic-Transcribe technical overview: https://ai4bharat.iitm.ac.in/static-blogs/bodhan-asr/bodhan-asr.html
- Sarvam Saaras v4 model/API capabilities: https://docs.sarvam.ai/api/api-guides-tutorials/models/saaras


## Independent open-model comparator added — Hima-ASR (1 Jan 2027)

To avoid waiting for Vaani Studio registration or any vendor API credential, an additional publicly downloadable model has been added to the same 90-clip benchmark:

- Model: `Prahaladha/hima-asr-ONNX`, public ONNX package.
- Runtime: CPU-only q4 encoder + int8 decoder, two threads.
- Languages: Assamese, Bengali, Odia are all supported.
- Inputs: exact same 90 FLEURS validation audio files, same reference texts, normalization, macro/micro WER/CER and paired clip-stratified bootstrap against SOVEREIGN.
- No prompt, keyterms or transcript correction; explicit language code; native-script output.
- Only aggregate metrics and audio hashes are saved.

The public model card reports its own overall WER as 17.0% Assamese, 12.3% Bengali and 12.5% Odia across its broader evaluation datasets. These are author-reported mixed-set figures, not the exact SOVEREIGN 90-clip manifest, and are not a direct comparison. The card also reports q4 CPU latency of 31× real time on an M4 Pro; that hardware-specific vendor measurement is not comparable to our GitHub runner until measured there.

**License caution:** the model's own components and Qwen3 audio encoder are Apache 2.0, but its text decoder derives from Gemma 3 270M and is subject to the Gemma Terms of Use. This candidate is being evaluated as a research comparator only; do not assume it is a clean Apache-only commercial dependency.

Implementation:
- Benchmark runner: `experiments/benchmark_indic_competitors.py`, provider ID `hima_asr_onnx_q4`.
- Workflow: `.github/workflows/sovereign-indic-competitive-benchmark.yml`, `run_hima` enabled by default on branch pushes and manual workflow dispatch.
- Script commit: `19e4bf8f8cf356aecec69ec76c166d31a6ef8c1e`.
- Workflow commit: `cf90a6f1c3bdacf61755e04845b7b3650c756db4`.
- First run from script commit: [#53031010360](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53031010360) (started before workflow-file update; it is not the Hima-enabled run).
- Hima-enabled workflow update run: [#53031042361](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53031042361) (queued behind the first run at time this record was written).

No Vaani login, API key, paid API request or paid compute was needed for this additional comparator. No model superiority claim is made until the workflow produces a completed 90/90 result and paired CI.


## Hima-ASR q4 ONNX — pinned same-audio comparison (1 Jan 2027)

The public Hima-ASR ONNX candidate was run on the same 90-clip FLEURS validation manifest as SOVEREIGN, with the exact public Hub revision pinned to `18fa854f8ecaf2f48fe7416035643f86da3834d8`. The reproducibility run completed successfully in [workflow #53032689015](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53032689015), aggregate artifact [#18356948462](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53032689015/artifacts/18356948462). The Hima-only pinned rerun also completed in [workflow #53032689027](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53032689027), artifact #18357203629. These pinned results supersede the earlier unpinned Hima figures in the first run.

### Pinned paired aggregate results

| System | Macro WER | Macro CER | Mean latency / clip | RTF |
|---|---:|---:|---:|---:|
| SOVEREIGN upstream INT4 | 18.83% | 4.64% | 0.255 s | 0.0209 |
| Hima-ASR q4 ONNX | 18.05% | 4.51% | 0.967 s | 0.0795 |
| Hima minus SOVEREIGN | -0.80 pp | -0.13 pp | +0.712 s | +0.0585 |

Hima's macro WER is lower by 0.800 percentage points. However, the paired, language-stratified, 2,000-replicate utterance bootstrap 95% confidence interval is **[-2.548, +0.958] percentage points** for macro WER. The interval crosses zero, so this 90-clip experiment does **not** establish statistically reliable superiority. Macro CER delta is -0.126 pp with 95% CI **[-0.958, +0.658] pp**, also crossing zero. No superiority claim or promotion is justified.

### Per-language results

| Language | SOVEREIGN WER | Hima WER | Hima minus SOV WER |
|---|---:|---:|---:|
| Assamese | 18.75% | 19.93% | +1.18 pp |
| Bengali | 15.66% | 15.47% | -0.19 pp |
| Odia | 22.07% | 18.74% | -3.33 pp |

Hima's strongest signal is Odia. It gives a very small Bengali improvement but performs worse on Assamese. This is a good reason to investigate Odia error patterns and Assamese robustness separately, not to replace SOVEREIGN wholesale.

### Language-level latency

| Language | SOVEREIGN mean latency | Hima mean latency |
|---|---:|---:|
| Assamese | 0.252 s | 0.921 s |
| Bengali | 0.263 s | 0.720 s |
| Odia | 0.248 s | 1.258 s |

Hima's measured mean latency is about **3.8× SOVEREIGN's** on this runner. Both remain faster than real time; SOVEREIGN has a materially smaller inference cost. CI runner latency is hardware-specific and must be measured again on target edge hardware.

### Exact model revision and license

- Model: `Prahaladha/hima-asr-ONNX`
- Exact Hub revision: `18fa854f8ecaf2f48fe7416035643f86da3834d8`
- Precision: q4 encoder + int8 decoder, ONNX Runtime CPU, two threads.
- Implementation pin: commit `bce7d372e60b85fadb3c0b0416ac6f3a7066e328`.
- License caution: Hima's code/ONNX components and Qwen3-derived audio encoder are Apache 2.0, but the Gemma-derived text decoder is subject to Gemma Terms of Use. This is not an unrestricted Apache-only commercial dependency; preserve the publisher NOTICE and review Gemma terms before redistribution or commercial deployment.

### Data and provider status

- Exact held-out manifest SHA-256: `f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d`.
- 90 clips total: 30 Assamese, 30 Bengali, 30 Odia.
- `publisher_test_split_accessed=false`.
- Same normalization, native-script hypotheses, explicit language hints, no prompts/keyterms/transcript correction.
- Aggregate metrics and audio hashes only; no raw audio, references or per-utterance hypotheses persisted.
- SraVaani 1.5, Saaras v4 and Gemini Transcribe 1 remain skipped because credentials/access have not been configured. No paid API calls were made.
- `promotion_eligible=false`; retain SOVEREIGN upstream INT4 as the release baseline.

### Next experiment: per-language decoder beam sweep

A separate workflow [#53089387349](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53089387349) now selects beam sizes from `{1,2,4,6,8}` using a disjoint 90-clip tuning slice (30/language). It then applies the chosen beam independently to Assamese, Bengali and Odia and measures it on the original 90-clip manifest. The materializer requests 60 clips/language in one pinned pass, verifies that the first 30 recreate the historical test-manifest hash, and confirms the following 30 are disjoint tuning clips. The held-out set is not used to choose the configuration.

The decision criterion is the paired held-out WER/CER and per-language deltas, with latency measured in the same run. Even a positive decoder result remains research-only until it survives a larger speaker-disjoint natural-speech evaluation.


### Completed per-language decoder beam sweep — 1 Jan 2027

The beam sweep completed successfully in [workflow #53089387349](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53089387349), with aggregate-only [artifact 18381721741](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53089387349/artifacts/18381721741). The run materialized 60 FLEURS validation clips per language (Assamese, Bengali, Odia): 30 clips/language for tuning and 30 disjoint clips/language for held-out evaluation. The original evaluation manifest was reproduced exactly (SHA-256 `f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d`); the tuning manifest SHA-256 is `6454556202af5820123e8f4c612bf75b8ddfdc682b251b53004882dc383947ce`. The workflow verifies zero hash overlap between the two slices. Publisher TEST audio was not accessed.

The selection rule chose the lowest WER on the tuning slice independently per language, among beams {1, 2, 4, 6, 8}. It selected Assamese 6, Bengali 6 and Odia 2. The held-out comparison is:

| Held-out setting | Macro WER | Macro CER | Mean latency/clip |
|---|---:|---:|---:|
| Fixed beam 4 baseline | 18.826% | 4.640% | 0.3840 s |
| Selected per-language beams (as=6, bn=6, or=2) | 19.010% | 4.929% | 0.4024 s |
| Candidate minus baseline | +0.189 pp | +0.286 pp | +4.8% |

Paired utterance bootstrap, stratified within language and paired by audio SHA-256 (2,000 iterations, seed 20261231), gives candidate-minus-baseline macro WER delta **+0.189 pp**, 95% CI **[-0.331, +0.781] pp**; macro CER delta **+0.286 pp**, 95% CI **[-0.027, +0.758] pp**. Both intervals cross zero. This does not establish a statistically reliable regression or improvement, but the point estimates and latency both favor retaining fixed beam 4.

| Language | Selected beam | Baseline WER | Candidate WER | WER delta | CER delta |
|---|---:|---:|---:|---:|---:|
| Assamese | 4 → 6 | 18.75% | 19.09% | +0.338 pp | +0.054 pp |
| Bengali | 4 → 6 | 15.66% | 16.23% | +0.566 pp | +0.679 pp |
| Odia | 4 → 2 | 22.07% | 21.72% | -0.350 pp | +0.132 pp |

The Odia WER improvement is small and is accompanied by slightly worse CER; the Assamese/Bengali candidate settings regress on both WER and CER. The selected candidate is also 4.8% slower overall; only Odia is faster (0.353 s vs 0.378 s/clip). The aggregate runtime remains comfortably faster than real time, but there is no accuracy/latency trade-off that justifies adopting per-language beams.

**Decision: not promotion-eligible.** Keep fixed beam 4 and the upstream pretrained INT4 pack as the release baseline. Do not treat the tuning-slice beam selections as model improvements. The workflow records `promotion_eligible=false`, persists aggregate metrics and audio hashes only, and uses no raw audio/hypothesis persistence.

### Next technical direction

Stop spending experiments on decoder beam width alone. The next useful evidence should come from a larger speaker-disjoint, natural-speech validation set and targeted language error analysis. In particular:
- **Odia:** investigate whether the remaining errors are lexical/orthographic, accent/domain mismatch, or acoustic confusions before selecting a training intervention. Hima-ASR's pinned same-audio result still shows a stronger Odia signal than its Assamese/Bengali result, but its paired confidence intervals cross zero and its mean latency is about 3.8× SOVEREIGN's.
- **Assamese:** do not increase beam width; beam 6 did not generalize from the tuning slice. Prioritize representative speech coverage and error categorization.
- **Training:** retain the upstream model as the production baseline. Any future language-balanced adaptation should be a new isolated experiment, use a clean warm-start, retain cooldown-tail checkpoints for a fine-tune-only uniform model soup, and pass native-runtime evaluation on speaker-disjoint audio before considering promotion.



### Follow-up error-profile diagnostic started — 1 Jan 2027

To avoid choosing another training intervention by guesswork, an aggregate-only error-profile diagnostic has been added in [workflow #53090497711](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53090497711). It compares SOVEREIGN's native beam-4 predictions and the exact pinned Hima-ASR revision on the same 90-clip FLEURS manifest. The script performs word-token and Unicode-codepoint Levenshtein alignment in memory, then persists only per-language operation counts, grouped word-substitution edit-distance buckets, top codepoint-confusion counts (with Unicode names), clip-duration aggregates and paired model-level metrics. No reference transcript, hypothesis text, word token or per-utterance row is written to the artifact. This diagnostic is not a model-selection or promotion run; it is intended to inform the next Odia/Assamese data and training experiment.


### Completed paired ASR error-profile analysis — 1 Jan 2027

The aggregate-only [error-profile workflow #53090497711](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53090497711) succeeded and uploaded [artifact 18382830161](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53090497711/artifacts/18382830161). It decoded the exact 90-clip manifest with SOVEREIGN beam 4 and pinned Hima revision `18fa854f8ecaf2f48fe7416035643f86da3834d8`. Word/codepoint alignment was performed in memory. The artifact contains per-language edit-operation counts, duration buckets and codepoint confusion counts only—not references, hypotheses, words or per-utterance rows.

| Language | SOV WER | Hima WER | Clips where Hima has fewer word errors | Clips where SOV has fewer | Ties |
|---|---:|---:|---:|---:|---:|
| Assamese | 18.75% | 19.93% | 8/30 | 10/30 | 12/30 |
| Bengali | 15.66% | 15.47% | 10/30 | 10/30 | 10/30 |
| Odia | 22.07% | 18.74% | 13/30 | 2/30 | 15/30 |

Odia shows the clearest relative Hima signal, but only 30 validation clips are available in this slice and this is descriptive rather than a language-level significance test. Hima has fewer character errors on 16 Odia clips versus 6 for SOV (8 ties). Both models share a frequent confusion `U+0B35 ORIYA LETTER VA → U+0B71 ORIYA LETTER WA` (six occurrences each). On the same Odia sample, Hima reduces word-level edit operations from 91 substitutions / 21 deletions / 14 insertions to 77 / 20 / 10. This supports targeted Odia data collection and native-speaker adjudication, not replacement of SOVEREIGN by Hima.

Assamese shows high word substitutions for both systems and recurrent vowel-sign confusions. Bengali shows many codepoint deletions in SOVEREIGN and more insertions in Hima; common confusions include Bengali vowel signs `U+09C0` and `U+09BF`. These are hypothesis-generation signals only; the gold transcripts and acoustic clips must be reviewed on a larger speaker-disjoint set before changing normalization or model training.

### Teacher/student and small-model research plan

A new research note, [SOVEREIGN Indic ASR teacher–student roadmap](SOVEREIGN_INDIC_ASR_TEACHER_STUDENT_ROADMAP_2027-01-01.md), compares the 34M Moonshine option, the currently downloadable 600M IndicConformer, SraVaani, Indic-Transcribe Core, Hima and Whisper Tiny; records the dataset access/licensing path; and specifies sequence-level distillation, quality filtering and release gates.

A license-aware consensus pseudo-label builder is now committed at [`experiments/build_indic_consensus_pseudolabels.py`](../experiments/build_indic_consensus_pseudolabels.py). It requires at least two distinct teachers, explicit teacher-license allowlisting, same-audio hashes, language/script checks, agreement filtering, training-only rows and optional HMAC speaker grouping. Its fast synthetic CI [#53091310358](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53091310358) passed. The thresholds are calibration parameters and must be tuned on a separate gold speaker-disjoint development set.

**No large-scale teacher extraction or student distillation is claimed complete.** The SraVaani, Vaani, IndicConformer, Kathbath, Shrutilipi and Indic-Transcribe gated access has not been configured in Actions, and no pseudo-label corpus or new student checkpoint was generated. Do not paste secrets into chat; use the repository's `HF_TOKEN` secret after accepting each provider's access terms. SOVEREIGN upstream INT4/beam 4 remains the only release baseline.

## Competitive direction — 1 Jan 2027

A dedicated evidence-based roadmap now lives in [SOVEREIGN vs Saaras v4 — outperformance plan](SOVEREIGN_SAARAS_V4_OUTPERFORMANCE_PLAN_2027-01-01.md). The central conclusion is unchanged: there is no same-audio Saaras v4 measurement yet, so no Sarvam superiority claim is supported. The current 90-clip FLEURS comparison shows SOVEREIGN faster than pinned Hima-ASR on the GitHub CPU runner but with a slightly higher WER point estimate; paired confidence intervals cross zero. Keep the upstream INT4 runtime as the release baseline.

The multi-teacher pseudo-label builder was hardened against duplicate votes from one teacher across multiple files and mixed model revisions/licenses, and now requires speaker-HMAC protection. Its synthetic CI passed on the current code commit [run #53091888380](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53091888380). This validates data-contract safeguards only; no real pseudo-label corpus or student training was produced.


## IndicConformer-120M — completed pinned CPU comparison (1 Jan 2027)

The patched benchmark completed successfully in [workflow #53102478994](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53102478994), aggregate artifact [18386169077](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53102478994/artifacts/18386169077). The workflow now smoke-tests the actual import order (native C-API namespace first, repository adapter second); that step passed. The provider ran successfully on the **same 90 audio files** as SOVEREIGN and Hima (30 each Assamese, Bengali and Odia), with manifest SHA-256 `f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d`. Publisher TEST was not accessed.

| System | Macro WER | Macro CER | Mean latency / clip | RTF |
|---|---:|---:|---:|---:|
| SOVEREIGN upstream INT4 | 18.826% | **4.640%** | **0.3981 s** | **0.0327** |
| IndicConformer-120M CTC ONNX | **18.714%** | 4.815% | 0.6495 s | 0.0534 |
| Hima-ASR q4 ONNX | 18.048% | 4.514% | 1.4022 s | 0.1153 |

### Paired confidence intervals

The benchmark uses 2,000 language-stratified utterance-bootstrap replicates, paired by exact audio SHA-256.

- IndicConformer-120M minus SOVEREIGN macro WER: **-0.096 pp**, 95% CI **[-1.868, +1.732] pp**.
- IndicConformer-120M minus SOVEREIGN macro CER: **+0.183 pp**, 95% CI **[-0.656, +1.134] pp**.
- Hima minus SOVEREIGN macro WER: **-0.800 pp**, 95% CI **[-2.548, +0.958] pp**.
- Hima minus SOVEREIGN macro CER: **-0.127 pp**, 95% CI **[-0.958, +0.658] pp**.

Every interval crosses zero. The 120M point estimate is effectively tied on WER and worse on CER; this does not establish an accuracy improvement. On this runner it is about **1.63× slower** than SOVEREIGN, while Hima is about **3.52× slower**.

### Language-level results

| Language | SOVEREIGN WER | IndicConformer-120M WER | 120M minus SOV |
|---|---:|---:|---:|
| Assamese | 18.750% | 19.088% | +0.338 pp |
| Bengali | 15.660% | 16.038% | +0.377 pp |
| Odia | 22.067% | 21.016% | -1.051 pp |

The 120M model is slightly better on Odia but worse on Assamese and Bengali. Its per-language CER is 4.902% Assamese, 4.074% Bengali and 5.469% Odia. SOVEREIGN's corresponding CER is 4.471%, 4.193% and 5.258%. There is no consistent three-language win.

### Runtime and artifact facts

- Pinned model: `sulabhkatiyar/indicconformer-120m-onnx`, revision `16f1697d0631c9bb88e371fca24577efe0aa8617`.
- Architecture: per-language ~120M Conformer encoder with CTC head; greedy CTC decoding and native-script BPE vocabulary.
- Separate model file per target language: 493,060,285 bytes each (~470 MiB); only one language session is resident at a time.
- Per-language model load: Assamese 4.91 s, Bengali 4.29 s, Odia 4.14 s.
- Per-clip latency: Assamese 0.729 s, Bengali 0.613 s, Odia 0.607 s.
- ONNX Runtime CPUExecutionProvider only, two intra-op threads.
- The pinned README front matter declares CC-BY-4.0, while the current repository header displays MIT. The pinned README and current repository metadata therefore conflict; preserve this as a license/provenance hold, retain the source attribution, and do not put this model or its generated labels into a distributable student corpus until the publisher confirms the governing terms. See [pinned revision README](https://huggingface.co/sulabhkatiyar/indicconformer-120m-onnx/blob/16f1697d0631c9bb88e371fca24577efe0aa8617/README.md).

**Decision: not promotion-eligible.** Keep SOVEREIGN upstream INT4 / beam 4 as the release baseline. The 120M implementation is now a valid inference-only research comparator, but does not improve quality enough to replace the production pack. No student training or route change occurred.

## Repeated error-profile and beam diagnostics — 1 Jan 2027

Two further aggregate-only runs completed on the same fixed FLEURS validation manifest:

- [Error profile workflow #53102478925](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53102478925), artifact [18386368114](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53102478925/artifacts/18386368114).
- [Beam sweep workflow #53102478920](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53102478920), artifact [18386168803](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53102478920/artifacts/18386168803).

The repeated beam sweep selected Assamese 6, Bengali 6 and Odia 2 on its disjoint tuning slice, but the held-out score remained worse than fixed beam 4: 19.010% vs 18.826% macro WER and 4.929% vs 4.640% macro CER, with 4.8% more mean latency. Keep beam 4.

The repeated Hima/SOV error profile again shows Odia as the clearest Hima-favorable area: Hima had fewer word errors on 14/30 clips, SOVEREIGN on 2/30, and 14 ties. The paired macro WER delta is -0.920 pp, 95% CI [-2.664, +0.936] pp; the CER delta is -0.114 pp, 95% CI [-0.944, +0.662] pp. Both intervals cross zero. A recurring Odia confusion in both models is `U+0B35 ORIYA LETTER VA → U+0B71 ORIYA LETTER WA` (six aligned occurrences each). Use this only to prioritize native-speaker review and targeted data collection; do not add a blind orthographic rewrite.

### Updated next-step priorities

1. Collect and label a larger speaker-disjoint natural-speech set, prioritizing Odia diversity and Assamese robustness; include conversational, noisy and code-switched recordings rather than relying solely on FLEURS read speech.
2. Obtain native-speaker adjudication for recurring Odia and Assamese confusions before modifying text normalization.
3. Keep Hima and IndicConformer-120M as comparators, not production fallbacks. Hima's Gemma-derived decoder remains subject to Gemma Terms; IndicConformer-120M has unresolved pinned-vs-current license metadata.
4. Resume sequence-level student distillation only after clean teacher access, dataset rights and speaker-isolated data are available. No gated Vaani/SraVaani data were extracted in these runs.
