# SraVaani 1.5 — same-audio Bhojpuri evaluation

**Purpose:** compare the frozen OpenVoiceOS Bhojpuri Whisper-small baseline with SraVaani 1.5 on exactly the same 507 held-out Rural Women ASR v2 Bhojpuri test clips.

**This is an inference-only comparison.** It does not fine-tune SraVaani, does not create SOVEREIGN-trained weights, and does not use the held-out set for checkpoint selection or training.

## Why SraVaani 1.5

Project Vaani released SraVaani 1.5 in December 2026. The official model card describes a ~458M FastConformer model covering 67 Indian languages and dialects, including all 22 scheduled languages and Bhojpuri. Its published evaluation reports 20.1% average WER across 18 widely spoken languages on nine test sets, compared on those same test sets against Saaras V4 (20.9%), SraVaani 1.0 (22.3%) and Bodhan AI Core (22.4%). The model authors note that sub-one-point differences are within noise.

Its published Bhojpuri result is 32.20% WER on the Vaani test set (2.09 hours). That is **not** a SOVEREIGN result and is not the same audio as our Rural Women ASR v2 cohort.

Official references:
- Model and detailed results: https://vaani.iisc.ac.in/models/sravaani-1.5
- Hugging Face model and access conditions: https://huggingface.co/ARTPARK-IISc/SraVaani-1.5

## Access prerequisites — operator action required

The Hugging Face weights are gated.

**Runtime compatibility:** the workflow pins CPU PyTorch to `>=2.6,<2.16`. SraVaani is distributed as TorchScript; PyTorch 2.16 removed the Python `torch.jit.load` API used by the established wrapper implementation. Do not remove this upper bound without validating a compatible model loader.

Before running this workflow:

1. Open the SraVaani 1.5 model page while signed in to the Hugging Face account you will use for evaluation.
2. Review and accept the repository's access condition. The page requires accepting the condition to share your Hugging Face account information with the model owner.
3. Review the model repository's custom Python inference code (the sample loader uses `trust_remote_code=True`). Do not acknowledge code review until you have reviewed and trust the code.
4. In the GitHub repository, open **Settings → Secrets and variables → Actions → New repository secret**. Create a secret named `HF_TOKEN` containing a read token from the same Hugging Face account. Never paste the token into source code, workflow inputs, issues or chat.

The workflow does not accept model access or code terms on the operator's behalf. It also refuses to load the model unless the dispatch inputs explicitly acknowledge access, code review and CPU inference.

## Run the benchmark

In the GitHub repository:

1. Open **Actions**.
2. Select **SOVEREIGN SraVaani 1.5 Bhojpuri same-audio benchmark**.
3. Select **Run workflow** on branch `sovereign-asr-saaras-challenge-2027-01-02`.
4. Set all three acknowledgement inputs to true only after completing the prerequisites above.
5. Set `max_samples=0` for the full test set (507 clips). A positive value such as `50` is a smoke subset only and should not be presented as the final benchmark.
6. Start the run.

The workflow downloads the original pilot and the previous 5k baseline artifact, reconstructs the speaker-independent cohort, and **fails closed unless the rebuilt test sample IDs, speakers and references exactly match the frozen Whisper baseline test manifest**. It then runs SraVaani locally on a CPU, without a hosted API, GPU rental or audio upload.

The workflow is manual-only. It does not run on ordinary commits. Full CPU inference may be slow; a small smoke subset can verify model loading before starting the full set.

## What is compared

The candidate and baseline predictions are scored from scratch with the same code:
- same sample IDs, audio, speakers and reference texts;
- same NFC/casefold/punctuation-to-space/whitespace normalization;
- angle-bracket annotation tags removed, while square-bracket content remains in the strict primary reference;
- whitespace-token WER and Unicode-grapheme CER;
- 10,000 paired speaker-cluster bootstrap resamples for candidate-minus-baseline differences.

Interpretation of paired deltas:
- Negative candidate-minus-baseline WER/CER favours SraVaani 1.5.
- A 95% interval crossing zero does not establish a reliable difference.
- Strict scoring remains primary. SraVaani 1.5 writes code-switched English in Latin script; the dataset's reference convention may differ, so any alternative script-aware/normalized score must be clearly labelled as a diagnostic.

## Outputs

The artifact `SOVEREIGN-SraVaani-15-Bhojpuri-Same-Audio-Comparison` contains:
- SraVaani predictions, per-sample metrics and resolved model revision;
- exact decode configuration and summary metrics;
- paired per-sample comparison and speaker-bootstrap confidence intervals;
- Markdown comparison report and dataset/model attribution.

No WAV audio is uploaded into the artifact.

## Current benchmark limits

- Historical Whisper-small baseline: 56.34% micro WER and 32.41% micro CER on 503 scorable references from 507 test clips.
- This new evaluation will add a SraVaani 1.5 candidate on the exact same held-out test audio. The result has **not** been produced yet; it must not be guessed from the model card's published Vaani score.
- Even if SraVaani 1.5 outperforms Whisper-small on this Bhojpuri split, that would only be a Bhojpuri result on this domain/corpus. It would not establish a SOVEREIGN-trained model or pan-Indian performance.
- The broader Vaani Benchmark V1.0 is a separate gated test set and needs its own access approval before multi-language evaluation.


## Harness validation

- CPU-only static validation: passed.
- SraVaani manifest/audio/speaker-split tests: 3 passed.
- Paired scorer and speaker-bootstrap tests: 3 passed.
- Indic-Transcribe manifest safeguards: 4 passed.
- Bhojpuri export tests: 5 passed.
- Speaker split tests: 3 passed.
- Pilot-speaker exclusion tests: 2 passed.
- GitHub Actions validation: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53304629775

This validates the evaluator and its data-safety checks only. It does **not** mean SraVaani weights were downloaded or inference was performed. The same-audio performance result remains pending the operator's gated Hugging Face acceptance and protected GitHub Actions token.
