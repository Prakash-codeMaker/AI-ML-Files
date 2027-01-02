# SOVEREIGN — expanded speaker-disjoint IndicVoices benchmark

**Protocol date:** 2 January 2027  
**Branch:** `sovereign-tinyasr-student-distill-2026-12-30`  
**Status:** Implementation committed; real gated-corpus execution is pending the GitHub Actions run. No accuracy result is claimed in this protocol note.

## Objective

Compare the current SOVEREIGN upstream INT4 CPU baseline with a strong open Indic ASR baseline on the exact same natural-speech audio, using a speaker-disjoint held-out sample. The benchmark is designed to run on a hosted CPU runner; developers do not need to install the ASR stack on their personal laptop.

## Dataset and split integrity

- Dataset: `ai4bharat/IndicVoices`
- Immutable revision: `c96f9088f138cf89d419da7e8e643e1f05c00a87`
- Source license: CC-BY-4.0; preserve attribution.
- Evaluation source: publisher `valid` split only.
- Leakage check: complete publisher `train` speaker metadata scan.
- Publisher `test` is not accessed.

The preparation script computes a corpus-global HMAC for every speaker ID in TRAIN, then selects only VALID speakers whose HMAC is absent from TRAIN. The HMAC is not language-scoped, so speaker IDs reused across language configurations are conservatively treated as the same person. Raw source speaker IDs remain in process memory only. An ephemeral 256-bit HMAC key is generated for each hosted run and is not stored as a repository secret.

## Sample contract

Default sample:
- Assamese: 64 non-overlapping speakers × 2 clips = 128 clips.
- Bengali: 64 × 2 = 128 clips.
- Odia: 64 × 2 = 128 clips.
- Total: 192 speakers and 384 clips.

At least 20 non-overlapping speakers per language are required. The default 64-speaker target is configurable between 20 and 100; the workflow fails closed if the selected held-out speakers cannot be found after duration, transcript and TRAIN-overlap filters. Each selected clip is between 1 and 30 seconds and is converted to mono 16 kHz PCM16 WAV. Selection is deterministic for the ephemeral HMAC key. Every selected audio file is SHA-256 hashed and checked again before inference.

## Systems

### SOVEREIGN upstream INT4 — reference

- Current published TinyASR INT4 model packs, native CPU C API.
- Two CPU threads, beam 4.
- Receives the known language label, as the model pack is language-routed.
- This is the release baseline; no student checkpoint is involved.

### SraVaani 1.5 — open local CPU baseline

- Official model: `ARTPARK-IISc/SraVaani-1.5`.
- ~458M parameters; published FP16 TorchScript checkpoint is about 940 MB.
- MIT license according to the official model card.
- CPU inference, two Torch threads, language-restricted decoding for the matching language.
- Requires `HF_TOKEN` with access to the gated model repository. The same token is already used for the gated IndicVoices dataset.
- No hosted inference API and no per-minute charge.

SraVaani 1.5 is selected because Project Vaani reports 67 Indian languages and dialects, all 22 scheduled languages, CPU/mobile suitability, and a multilingual evaluation spanning public and research test sets. The official model card warns that coverage and accuracy vary across languages; this benchmark therefore reports every tested language separately.

Official references:
- SraVaani 1.5 model card: https://huggingface.co/ARTPARK-IISc/SraVaani-1.5
- Project Vaani SraVaani 1.5 overview and evaluation: https://vaani.iisc.ac.in/models/sravaani-1.5
- Project Vaani open speech-model catalogue: https://vaani.iisc.ac.in/models

### Saaras v4 — optional paid comparison, disabled by default

Saaras v4 may be run on the identical clips with automatic language identification by omitting the `language_code` field. It requires all of the following: `run_sarvam=true`, `allow_paid_apis=true`, a `SARVAM_API_KEY` repository secret, and an estimated cost under the hard ₹50 ex-GST ceiling. This provider is not enabled by the default workflow. No paid audio requests are made unless the explicit switches are both selected.

## Deliberate exclusions

- Hima-ASR ONNX: not included in the promotion comparison because the current public package's license metadata combines Apache components with Gemma terms for its derived text decoder. It can be evaluated separately after its exact use and redistribution conditions are cleared.
- Community IndicConformer-120M ONNX conversion: not included in the promotion comparison because the repository's licence/provenance record has conflicting MIT and CC-BY-4.0 statements. A source-authenticated export should be selected before relying on it.
- Indic-Transcribe Core/Flex: important next GPU benchmark candidates. The official Core model is roughly 1.2B parameters and its published fine-tuning/evaluation toolkit currently specifies a Linux/NVIDIA GPU decoding stack; it is not silently treated as a CPU baseline. The Core/Flex weights have their own Indic Open Model License and derivative/base-model notices, separate from the repository's code license.

References:
- Indic-Transcribe Core fine-tuning toolkit and runtime requirements: https://github.com/AI4Bharat/indic-transcribe-core-finetune
- AI4Bharat Indic-Transcribe overview: https://ai4bharat.iitm.ac.in/blog/bodhan-asr/
- Official IndicConformer model card (which now recommends Indic-Transcribe): https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual

## Scoring and statistical comparison

- Identical clips are paired by audio SHA-256 across providers.
- Common text normalization and WER/CER implementation from `benchmark_indic_competitors.py`.
- Report macro and micro WER/CER, per-language scores, model-load time, per-clip latency and real-time factor.
- 5,000 paired bootstrap replicates resample complete speaker-HMAC clusters within each language, not individual clips.
- The bootstrap output reports `baseline minus candidate` percentage-point differences; positive values favour the named candidate.
- SOVEREIGN and SraVaani both receive the known language label. Saaras, if separately enabled, receives no language hint, so it is reported as a separate automatic-language end-to-end condition rather than falsely described as equal routing.

## Privacy and cost controls

The hosted run may access the gated corpus and selected audio only inside an ephemeral GitHub runner. It uploads only:
- aggregate preparation counts and hashes;
- aggregate system metrics and confidence intervals;
- model metadata, host/run status and estimated cost if Saaras is enabled.

It does not upload audio files, transcript/reference text, hypotheses, local file paths, raw speaker IDs, speaker HMACs or private manifests. Saaras remains off by default. No model training, checkpoint promotion or production routing change is part of this benchmark.

## Reproduction

- Preparation: `experiments/prepare_indicvoices_speaker_disjoint_eval.py`
- Evaluation: `experiments/run_indicvoices_speaker_disjoint_benchmark.py`
- Common model adapters and scoring: `experiments/benchmark_indic_competitors.py`
- Contract tests: `experiments/test_indicvoices_speaker_disjoint_benchmark.py`
- Hosted workflow: `.github/workflows/sovereign-indicvoices-speaker-disjoint-benchmark.yml`

Dispatch the workflow with `run_benchmark=true`. The default local comparison enables SraVaani 1.5 and does not call Saaras. The run is expected to fail closed if HF access, speaker-disjoint sample size, model loading, paired hashes or validation contracts do not pass.

## Promotion rule

This is development-split evidence from one natural-speech corpus, not hidden-test evidence or a field study. No student checkpoint or production model is promotion-eligible from this run alone. Promotion requires a reproducible improvement across languages with speaker-cluster confidence intervals, independent test data, robust noisy/telephony evaluation, and no material regression in any supported language.
