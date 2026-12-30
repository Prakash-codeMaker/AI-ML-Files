# SOVEREIGN TinyASR challenger — benchmark protocol

Date: 30 December 2026 (Asia/Kolkata)

## Research question

Does the recently Apache-2.0-licensed Telegram TinyASR INT4 model improve on SOVEREIGN's current CPU baselines for Assamese, Bengali, Hindi and Odia, while offering a materially smaller offline model footprint?

Upstream claims are not treated as SOVEREIGN results. The comparison must run the model on the exact same FLEURS validation clips as the existing baselines.

## Pinned candidates

| Candidate | Source | Revision | Route |
|---|---|---|---|
| Pravega beam+LM | `dheeyantra/pravega-streaming-asr-v1` | `5c3ef886ca037b9b5d0df62348796ce2dcdca69c` | full-context beam |
| IndicConformer 600M INT8 CTC export | `yashwork-byte/indic-conformer-600m-int8-onnx` | `9c590ef62f537c30de47df62e525539938549f13` | CTC, CPU ONNX |
| TinyASR INT4 | `TelegramMessenger/TinyASR` | `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239` | native C API, full-context file mode, beam 4 |

TinyASR runtime source is pinned to `dkaraush/tinyasr` commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, C API version 10. The exact model/runtime provenance and licence references are in [third_party/tinyasr/UPSTREAM.md](../third_party/tinyasr/UPSTREAM.md).

## Languages and weights

- Assamese: `as`, pack `gu-bn-pa-si-or-as.tzf`
- Bengali: `bn`, pack `gu-bn-pa-si-or-as.tzf`
- Odia: `or`, pack `gu-bn-pa-si-or-as.tzf`
- Hindi: `hi`, pack `hi-mr-ur.tzf`

The benchmark downloads two quantized INT4 packs and Silero VAD from the pinned Hugging Face revision. The weights are not committed to Git and are not uploaded in the Actions artifacts.

## Data and evaluation

- Dataset: `google/fleurs`
- Revision: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`
- Split: publisher VALIDATION only
- Sample: 30 deterministic clips per language
- Seed: `20261229`
- Identical audio clips and references for all three systems
- Input: mono 16 kHz float32; explicit language code per recognition
- TinyASR mode: official full-context file API, beam width 4
- Primary metrics: per-language WER/CER, four-language macro and micro WER/CER, inference latency and real-time factor
- Uncertainty: paired sentence-group bootstrap (2,000 replicates); FLEURS IDs are sentence groups, not speaker identities.

The sample selection reuses the same FLEURS reservoir sampler as the established SOVEREIGN benchmark. Publisher TEST is never accessed. This is a read-speech development comparison, not a final speaker-disjoint or conversational evaluation.

## Engineering and privacy

- CPU-only GitHub Actions runner; no paid GPU or hosted transcription API.
- TinyASR runtime is built at its pinned source commit using the official C API.
- The integration bridge is SOVEREIGN-authored and does not reimplement ASR.
- Outputs contain aggregate numerical metrics, revision IDs, pack checksums and counts only.
- No audio, reference transcripts, hypotheses or per-clip prediction files are uploaded.


## Hindi Unicode error diagnostics

The FLEURS challenger now records an aggregate-only grapheme-level edit profile for each model and language. It aligns the same NFC/casefold-normalized text used by the scorer, then counts insertions, deletions and substitutions by Unicode class. It separately counts diagnostic touches involving Devanagari dependent vowel signs, nukta, virama/halant, nasal/visarga marks and letters.

Implementation:
- `experiments/tinyasr_unicode_diagnostics.py`
- `experiments/test_tinyasr_unicode_diagnostics.py`

The profile contains language-level category counts only. It does not store utterance text, references, hypotheses, audio or clip identifiers. The headline WER/CER scoring path is unchanged. These categories can indicate whether errors are concentrated around written marks or broader grapheme changes; they do **not**, by themselves, prove a tokenizer or acoustic-model root cause. The added synthetic tests are run by the FLEURS CPU workflow before the benchmark.

## Natural multi-speaker evaluation

TinyASR has also been added to the frozen Indic DiarBench candidate matrix:
- Dataset: `sarvamai/indic-diarbench`, immutable revision `2edac741ebf5aa3b669dfef9a584ddb344d210e4`, CC BY 4.0.
- Four target-language test configs have 273 clips in total: Assamese 27, Bengali 104, Hindi 94 and Odia 48. This is natural multi-speaker speech with speaker-labelled turns and overlap metadata.
- Track A scores non-overlapping speaker turns. Track B scores overlapping turns separately as a stress test. The two tracks are never pooled.
- Confidence intervals resample whole `recording_id` clusters within language. All candidates receive identical 16 kHz crops with 150 ms context padding, verified by crop-key and waveform hashes.
- TinyASR uses explicit language hints and full-context file mode, beam 4. Its Hindi Zipformer pack is kept separate from the Assamese/Bengali/Odia Zapformer pack.
- The evaluator exports only the aggregate summary. It does not export audio, transcript, hypotheses, speaker IDs, sample IDs or recording IDs.

This is a **one-time SOVEREIGN-held-out public test**, not a speaker-disjoint development set or a secret global test. Its outputs must not be used for training, pseudo-labelling, tuning, language routing or candidate selection for a subsequent run. It does not measure diarization, cpWER, WDER or DER. A separate Common Voice 28 DEV evaluation is still the appropriate route for iterative speaker-isolated development; those locale packages must be obtained from Mozilla Data Collective and are not staged by this workflow.

The DiarBench synthetic-only regression passed in [run 52687718102](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52687718102): all 20 evaluator tests passed and the no-dataset/no-model-assets guard passed. The locked test has not yet been opened.

## Decision gate

TinyASR remains an optional challenger until the run succeeds and its results are inspected. Even if its FLEURS score is better, it must also pass a separate natural conversational, code-switch and speaker-disjoint evaluation before any default routing change. No protected SOVEREIGN checkpoint is changed by this experiment.


## Locked-test execution outcome

On 30 December 2026, the TinyASR natural-speech one-time workflow [52688505338](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52688505338) successfully built the pinned native runtime and verified all local model assets. Synthetic-only preflight passed for all four languages. Once the locked evaluator opened the publisher TEST stream, annotation validation rejected a segment time interval. The failure occurred before audio decoding or ASR inference; no WER/CER metrics exist. The only artifact is the synthetic preflight manifest [18215410731](https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/52688505338/artifacts/18215410731).

The split is now considered consumed for this candidate. No retry, tuning, training or routing decisions will be based on it. This is an evaluator/data-contract failure, not a negative ASR result. Further iterative diagnosis belongs on a separate development corpus with its own split.
