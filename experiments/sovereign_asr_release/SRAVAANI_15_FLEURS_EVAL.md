# SraVaani 1.5 — four-language FLEURS benchmark

**Purpose:** add a four-language, same-audio comparison against SraVaani 1.5 using the frozen SOVEREIGN FLEURS test cohort.

## Cohort

- Dataset: Google FLEURS, test split, pinned revision `70bb2e84b976b7e960aa89f1c648e09c59f894dd`.
- Languages: Assamese (`as`), Bengali (`bn`), Gujarati (`gu`) and Hindi (`hi`).
- Size: 50 utterances per language, 200 total.
- Split: test only.
- The exact source-prompt intersection, recording path tie-break, transcript, audio path and SHA-256 hash are frozen and verified against the existing SOVEREIGN FLEURS artifact before inference.
- FLEURS does not provide reliable speaker IDs in this feature schema. Confidence intervals therefore use stratified utterance bootstrap, not speaker-cluster bootstrap.

This cohort already has predictions from IndicConformer-600M, Whisper-small and Whisper-base. The new evaluator adds SraVaani 1.5 to the same exact audio IDs.

## Model and public evidence

SraVaani 1.5 is an approximately 458M-parameter FastConformer model covering 67 Indian languages and dialects. It includes all 22 scheduled languages and additional regional languages, including Bhojpuri. Its official benchmark page reports an average WER of 20.1% across 18 languages and several public/research test sets, with per-language results for Assamese, Bengali, Gujarati and Hindi.

The model card's per-language table is published model evidence, **not** SOVEREIGN's own result. Our test will use the frozen FLEURS audio and references, so its measured scores will be specific to this 200-utterance cohort.

Sources:
- Model and results: https://vaani.iisc.ac.in/models/sravaani-1.5
- Model repository and usage: https://huggingface.co/ARTPARK-IISc/SraVaani-1.5

## Access and security prerequisites

The Hugging Face weights are gated.

**Runtime compatibility:** the workflow pins CPU PyTorch to `>=2.6,<2.16`. SraVaani is distributed as TorchScript; PyTorch 2.16 removed the Python `torch.jit.load` API used by the established wrapper implementation. Do not remove this upper bound without validating a compatible model loader.

1. Sign in to Hugging Face and open https://huggingface.co/ARTPARK-IISc/SraVaani-1.5.
2. Review and accept the repository's access condition. This condition requires accepting that your account information is shared with the model owner.
3. Review the repository's custom Python code used by `trust_remote_code=True`. Do not acknowledge model-code review until you have personally reviewed and trust it.
4. In the GitHub repository, open **Settings → Secrets and variables → Actions** and add a protected repository secret named `HF_TOKEN` containing a read token from the same Hugging Face account. Never put the token in a commit, workflow input, issue or chat.

The workflow refuses to load the model unless the operator sets all three acknowledgement inputs:
- accepted gated model access;
- reviewed and trusted the model's custom code;
- approved CPU inference.

It does not accept terms, create credentials or make API calls on the operator's behalf.

## Run

Open the [SOVEREIGN SraVaani 1.5 — four-language FLEURS comparison workflow](../../.github/workflows/sra-vaani-15-fleurs-benchmark.yml) in GitHub Actions.

1. Choose branch `sovereign-asr-saaras-challenge-2027-01-02`.
2. Set the three acknowledgements to true only after completing the prerequisites.
3. Set `samples_per_language=50` for the full 200-clip run. Values 2–5 are smoke tests only and must not be described as final benchmark scores.
4. Run the workflow.

The workflow rebuilds the frozen FLEURS cohort from the pinned public dataset revision, then proves that every sample ID, reference transcript and audio hash exactly match the existing frozen manifest. It performs local CPU inference and does not upload any audio to a hosted ASR API.

## Comparison and outputs

SraVaani 1.5 is compared on the same audio/reference pairs against:
- DictionLabs/IndicConformer-600M (frozen existing predictions);
- OpenAI Whisper-small (frozen existing predictions);
- OpenAI Whisper-base (frozen existing predictions).

Both the old and new predictions are rescored with the same SOVEREIGN scoring implementation:
- NFC normalization and case-folding;
- punctuation converted to spaces and whitespace collapsed;
- whitespace-token WER and Unicode-grapheme CER;
- strict transcript references; no reference text is rewritten for model preference.

The report includes per-language WER/CER, equal-language macro summaries, descriptive pooled results and 10,000 paired utterance-bootstrap intervals, stratified by language. Negative candidate-minus-baseline deltas favour SraVaani. Intervals crossing zero do not establish a reliable difference.

The output artifact includes model revision, decode configuration, predictions, paired per-sample metrics, summary and attribution. It excludes WAV files.

## Scope and limits

This is a four-language evaluation, not an all-India or all-22-language claim. Together with the separate Bhojpuri Rural Women benchmark, it adds same-audio measurements in five language datasets, but does not yet establish general pan-Indian accuracy.

FLEURS is a read-speech benchmark with limited domain/style diversity. It does not replace spontaneous, noisy, code-switched or dialect-heavy test corpora. Do not merge its scores with the Bhojpuri Rural Women score; report each test cohort separately.

The benchmark is inference-only. SraVaani 1.5 is an external comparator; no SOVEREIGN model weights are trained or updated by this workflow.


## Harness validation

CPU-only validation passed in GitHub Actions: https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53305226633

The passing run includes:
- Python compile checks for the FLEURS exporter, SraVaani evaluator and paired comparator.
- 3 FLEURS manifest/audio-hash tests.
- 3 SraVaani Bhojpuri manifest/speaker-split tests.
- 3 paired FLEURS bootstrap/comparator tests.
- 4 Indic-Transcribe manifest-safety tests.
- 5 Bhojpuri exporter tests.
- 3 speaker-split tests.
- 2 pilot-speaker exclusion tests.

This validates code paths and safety checks only. It does not download the gated SraVaani weights and does not produce an inference result.
