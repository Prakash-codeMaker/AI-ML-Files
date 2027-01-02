# SOVEREIGN Vistaar Kathbath Benchmark Protocol

**Date:** 2 January 2027  
**Status:** First corrected six-language matched evaluation completed successfully on 2 January 2027. Aggregate artifact was retrieved and inspected; the 900-clip result and interpretation limits are recorded below.

## Why Vistaar

FLEURS gave us reproducible read-speech diagnostics, but the SOVEREIGN decision needs a broader Indian speech reference. AI4Bharat's Vistaar benchmark includes Kathbath and other evaluation resources for Indian-language ASR. This first task isolates the public Kathbath benchmark archive and compares the current TinyASR-derived SOVEREIGN Edge runtime with Saarvam Saaras V4 on identical audio.

Source repository: https://github.com/AI4Bharat/vistaar  
Pinned source commit: \`21dce3406fddf0e18984165e735d23db38760dd3\`  
Official evaluation implementation: \`evaluation.py\`, blob SHA \`03c2736b5ea74a2891844f22a87318ffd6778398\`.

## Archive inspection

The archive is:

\`https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/kathbath.zip\`

A metadata-only and then remote-range ZIP inspection completed in GitHub Actions run [#53309167010](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53309167010). It established:

- Content length: **3,457,654,951 bytes**.
- ETag: \`"bab49044464c3d44b500ec4258894da7-207"\`.
- HTTP range requests supported.
- 19,709 ZIP entries, including 19,672 audio files across 12 language manifests.
- All 12 manifests contain \`audio_filepath\`, \`duration\` and \`text\`; manifest paths matched archive entries.
- No speaker-ID field was present in these manifests.
- The full 3.46 GB archive was not downloaded; only the ZIP directory and small manifests were fetched.

Audio entry counts per language:

| Language | Audio entries |
|---|---:|
| Bengali | 1,783 |
| Gujarati | 1,766 |
| Hindi | 1,929 |
| Kannada | 1,388 |
| Malayalam | 1,216 |
| Marathi | 1,631 |
| Odia | 1,862 |
| Punjabi | 1,914 |
| Sanskrit | 1,090 |
| Tamil | 1,642 |
| Telugu | 1,492 |
| Urdu | 1,959 |

The six languages overlapping current SOVEREIGN routes are Bengali, Gujarati, Hindi, Marathi, Odia and Punjabi. Assamese is supported by SOVEREIGN but absent from this Kathbath archive. SOVEREIGN does not currently have routes for Kannada, Malayalam, Sanskrit, Tamil, Telugu or Urdu. This is a real product coverage gap; it must not be obscured by the six-language score.

## Matched sample

The first benchmark sample is fixed at **150 clips per overlapping language (900 total)**. Selection is deterministic using SHA-256 over the pinned archive ETag, language code and manifest audio path. Only clips within the hosted Saaras API duration limit are eligible.

For each selected clip:

1. Resolve the manifest path to the corresponding archive entry.
2. Read the compressed WAV directly from the remote ZIP using bounded HTTP byte ranges. Full-archive download is forbidden.
3. Decode audio, convert to mono float32 at 16 kHz, and write a temporary PCM16 WAV.
4. Compute a waveform SHA-256. Both SOVEREIGN and Saaras receive this exact same WAV.
5. Keep references and hypotheses in memory only for scoring. Do not upload audio, transcript text, hypotheses, manifest paths or source utterance IDs.

The range reader verifies the archive ETag and every \`Content-Range\` header. It stops if the archive changes, range support disappears, or more than 750 MB of range data is requested. The full archive is 3.46 GB and is not copied to the runner.

## Scoring

Scoring follows the published AI4Bharat Vistaar normalization approach for these six languages:

1. Remove \`string.punctuation + "।۔'-॥"\`.
2. Apply \`IndicNormalizerFactory().get_normalizer(language_code).normalize(text)\`.
3. Collapse repeated spaces.
4. Compute WER and CER by edit distance.

SOVEREIGN uses the pinned upstream TinyASR INT4 CPU packs and native runtime. Saaras uses REST \`saaras:v4\`, \`transcribe\` mode, explicit language hints and no custom keyterms.

The paired interval is a 2,000-replicate utterance bootstrap, stratified by language and paired by waveform SHA-256. Because Kathbath's inspected manifests do not contain speaker IDs, it is **not** a speaker-cluster interval.

## Cost and privacy controls

- Saaras published rate used by the estimate: ₹0.49 per audio minute excluding GST.
- Workflow-level estimate cap: **₹500 ex GST**, with 15% headroom.
- The cap is checked after materialization and before the first paid request.
- No automatic provider retries are used, to avoid accidental duplicate billing.
- Actual provider invoice data is not accessible to the benchmark; estimated usage must be checked against account billing.
- The run sends only public Kathbath benchmark audio to Saaras.
- No training, student promotion, production routing change or leadership claim is authorized.

The workflow report is aggregate-only: aggregate WER/CER, per-language metrics, latency, real-time factor, model metadata, the archive ETag, sampled waveform hashes and request/cost accounting.

## Limitations

1. 150 clips per language is a useful first diagnostic, not the full Vistaar Kathbath evaluation.
2. No speaker IDs were found; speaker independence cannot be established.
3. The Vistaar repository MIT license does not automatically grant all original source-audio rights. This is evaluation-only; any future training use requires separate source-level license and consent review.
4. The audio is converted to mono 16 kHz for both systems, so this is a controlled matched comparison but not an exact reproduction of every Vistaar model's native preprocessing.
5. This six-language subset does not cover Assamese or the six other Vistaar language routes not yet supported by SOVEREIGN.
6. A strong result on this benchmark still cannot substitute for speaker-disjoint spontaneous conversational evaluation through IndicVoices and a private human-verified set.

## Current linked implementation

- \`experiments/benchmark_sovereign_kathbath_vistaar.py\`
- \`experiments/test_sovereign_kathbath_vistaar.py\`
- \`.github/workflows/sovereign-vistaar-kathbath-benchmark.yml\`

The first matched run is [GitHub Actions run #53310368872](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53310368872).


## First execution result and correction

The first full attempt (GitHub Actions run [#53310368872](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53310368872)) passed credential preflight, benchmark contract tests, the pinned native runtime build and all TinyASR checksum checks. It stopped during remote ZIP materialization when the 750 MB range budget was exceeded. The failure occurred before SOVEREIGN inference and before any Saaras request; no provider audio request or Saaras benchmark charge was incurred in that run.

The cause was excessive block overfetch: the original reader fetched 1 MiB for a selected WAV even when the compressed member occupied much less. The corrected reader now uses 256 KiB blocks, a 64-block cache, a selected-member range estimate with metadata headroom, and a fail-closed 750 MB cap. The next run must still prove that the selected sample fits the cap and that the archive remains byte-range stable. No WER/CER score exists from the failed attempt.


## Completed matched benchmark result — 2 January 2027

The corrected range-reader run [#53315827299](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53315827299) completed successfully and uploaded an aggregate-only report. It used 900 clips (150 per language) across Bengali, Gujarati, Hindi, Marathi, Odia and Punjabi. Both models received identical mono 16 kHz waveforms and the published Vistaar normalisation/scoring logic.

| System | Macro WER | Macro CER | Micro WER | Mean latency/clip |
|---|---:|---:|---:|---:|
| SOVEREIGN upstream TinyASR INT4 | 16.959% | 5.290% | 16.917% | **0.170 s** |
| Saaras V4 | **13.237%** | **3.398%** | **13.158%** | 0.399 s |

Paired utterance bootstrap, 2,000 replicates, stratified by language and paired by waveform SHA-256:
- Saaras minus SOVEREIGN macro-WER delta: **−3.720 pp**, 95% CI **[−4.412, −3.050]**.
- Saaras minus SOVEREIGN macro-CER delta: **−1.892 pp**, 95% CI **[−2.288, −1.542]**.
- Saaras has lower WER in all six languages in the sample.
- SOVEREIGN average inference latency is about **2.35× lower** on the benchmark runner.

Cost accounting: 90.894 audio minutes, estimated Saaras usage **₹44.54 ex GST**, configured cap **₹500 ex GST** with 15% headroom. Actual provider invoice data was not available to the run.

Per-language WER:

| Language | SOVEREIGN | Saaras V4 |
|---|---:|---:|
| Bengali | 12.168% | 11.550% |
| Gujarati | 18.847% | 14.566% |
| Hindi | 13.900% | 8.041% |
| Marathi | 19.652% | 14.919% |
| Odia | 21.791% | 18.785% |
| Punjabi | 15.398% | 11.563% |

No speaker ID exists in the inspected Kathbath manifests, so the paired bootstrap is utterance-level and no speaker-disjoint claim is made. This is a matched public Kathbath subset, not the full seven-dataset/nine-language Vistaar suite and not a private conversational benchmark. No audio, references, hypotheses, paths or source IDs were exported. No training, model promotion or production routing change was performed.

The original first attempt [#53310368872](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53310368872) failed before provider requests because 1 MiB range blocks exceeded the 750 MB materialisation budget. The corrected 256 KiB range-reader is the one used by the completed run.