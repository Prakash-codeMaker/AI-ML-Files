# SOVEREIGN — Gemini Transcribe 1 secondary matched-comparison protocol

**Date:** 29 December 2026  
**Status:** Secondary previous-generation comparator; adapter retained and unit-tested; external API execution not yet run.  
**Branch:** `sovereign-frontier-research-2026-12-29`

## 1. Role in the current benchmark

Gemini 3.5 Transcribe is now the primary Google comparator. See `docs/SOVEREIGN_GEMINI_35_TRANSCRIBE_COMPARISON_PROTOCOL_2026-12-29.md`. Gemini Transcribe 1 is retained as a previous-generation secondary baseline only. Do not present it as Google's latest transcription model.

## 2. Gemini Transcribe 1 capability snapshot

Google's current dedicated batch ASR API is `gemini-transcribe-1`. Google's documentation describes prerecorded synchronous transcription through `GenerateContent`, automatic language detection and code-switching, optional timestamps and diarization, and files up to eight hours for ordinary transcription. This is an external hosted service, not downloadable open weights.

Official model documentation:
- https://docs.cloud.google.com/gemini/platform/models/gemini/transcribe-1?hl=en
- https://deepmind.google/models/model-cards/gemini-transcribe-1/
- https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-transcribe-1/

Google's currently published language table lists the four SOVEREIGN pilot languages:
| SOVEREIGN language | API language code | Published readiness |
|---|---|---|
| Assamese | `as-IN` | Experimental |
| Bengali (India) | `bn-IN` | Experimental |
| Hindi | `hi-IN` | Supported |
| Odia (listed by Google as Oriya) | `or-IN` | Experimental |

Language support is not a quality guarantee. Keep readiness labels with every result. Do not infer quality on the experimental languages from the general claim of 93-language coverage.

## 3. Fair comparison settings

The runner adds the opt-in model identifier `gemini_transcribe_1` to:
`experiments/run_fleurs_validation_four_language.py`

The synchronous comparison uses the GenerateContent API with model `gemini-transcribe-1`, `VERBATIM` mode and one explicit BCP-47 language hint per clip. It uses the same deterministic FLEURS selection and SOVEREIGN scorer as Pravega. It does not use custom vocabulary, source text, diarization or timestamps.

VERBATIM is required for the first WER/CER comparison because SMART mode can remove fillers, repair disfluencies, normalize formatting and restructure speech. Those are useful product behaviours but are not directly comparable to a literal transcript reference. A separate SMART/formatting evaluation may be added later.

The API endpoint is provider-managed and does not expose an immutable downloadable checkpoint revision. The summary therefore records the API model alias, mode and request settings rather than pretending the model weights are pinned.

## 4. Cost, credentials and data-transfer gates

This is an external hosted API comparator; requests may incur charges depending on the account tier and billing configuration. The adapter:
- is excluded from the default local benchmark model list;
- requires an explicit `--allow-gemini-api` command-line flag (the API may incur charges);
- requires `GEMINI_API_KEY`;
- uses `google-genai>=3.8.0,<4` and `client.interactions.create` on API version `v1beta`;
- uploads each selected FLEURS clip via the Files API, requests `mode={"type":"verbatim"}` with its BCP-47 language code, and deletes the uploaded file resource after transcription where supported;
- sets `store=False` and `background=False` for the interaction;
- sends selected FLEURS audio clips to Google's API only when explicitly selected;
- does not make any request during ordinary CPU-only CI;
- does not use Gemini outputs for training or pseudo-labelling.

The Files API upload is still a transfer to Google's service and may be subject to provider-side file retention until deletion/expiry. The API adapter attempts to delete each uploaded file immediately after the transcription response; any failed deletion falls back to the provider's expiry policy. Review Google's current Files API retention and privacy terms before enabling this path.

Install the optional SDK separately:

```bash
pip install -r experiments/requirements-gemini-api.txt
```

Set the API key through the local environment (do not commit it):

```bash
export GEMINI_API_KEY="..."
```

Run the paired comparison:

```bash
python experiments/run_fleurs_validation_four_language.py \
  --out-dir /tmp/sovereign-gemini-fleurs \
  --models pravega_beam gemini_transcribe_1 \
  --sample-count-per-language 30 \
  --seed 20261229 \
  --threads 4 \
  --bootstrap-replicates 2000 \
  --allow-gemini-api
```

On PowerShell, set the environment variable with `$env:GEMINI_API_KEY="..."`.

The 120-call pilot sends the selected public FLEURS audio to Google and may incur API charges depending on the account tier. Each clip is uploaded through the Files API and the adapter attempts immediate deletion after transcription; review the provider's current retention policy before running. Review Google's current API terms, data handling and billing before running. SOVEREIGN does not accept terms, create a billing account, or use credentials on the account holder's behalf.

## 5. Reporting requirements

The optional adapter follows the official Interactions API pattern: upload audio with `client.files.upload`, pass an audio URI and MIME type to `client.interactions.create`, put `language_codes` and the verbatim mode under `generation_config.transcription_config`, and read `interaction.output_text`. See Google's current model and API documentation:
- https://docs.cloud.google.com/gemini/platform/models/gemini/transcribe-1
- https://github.com/google-gemini/gemini-skills/blob/main/skills/gemini-api-dev/SKILL.md

Every run must preserve:
- exact FLEURS revision, validation split, clip count, deterministic seed and audio SHA-256;
- model alias and all request settings;
- language readiness (supported vs experimental);
- per-language WER/CER, macro and micro metrics;
- paired sentence-group bootstrap interval against Pravega;
- per-clip latency and RTF, clearly labelled as end-to-end API timing rather than local CPU inference;
- external API disclosure and timestamp of the run.

FLEURS rows in this adapter do not provide reliable speaker IDs. Confidence intervals are sentence-group clustered, not speaker-clustered. FLEURS is read speech, not spontaneous conversational speech. A 30-clips-per-language run is a development screen, not final evidence.

Because Google's hosted model can change behind a provider-managed model alias, a result is a dated snapshot. Repeat the same matched audio and protocol on later dates before making longitudinal claims.

## 6. Relationship to the open SOVEREIGN objective

Gemini Transcribe 1 is a quality reference, not a deployable SOVEREIGN component:
- it has no downloadable open model weights;
- it cannot be packaged as an offline CPU runtime;
- it is not a legally cleared teacher for SOVEREIGN training by default;
- API outputs must not be used for training, distillation or redistribution unless applicable terms and output rights are separately reviewed.

The open-model objective remains independent: train and release SOVEREIGN-owned model weights and a reproducible pipeline under clearly compatible data and model licenses, with a genuinely offline CPU path.

## 7. Whisper Turbo diagnostic status

A completed four-language FLEURS run (GitHub Actions run 52482683380) found:
| Language | Pravega beam+LM WER | Whisper large-v3-turbo WER |
|---|---:|---:|
| Assamese | 21.79% | 126.74% |
| Bengali | 21.50% | 90.50% |
| Hindi | 15.93% | 34.54% |
| Odia | 23.79% | Not supported by the tested tokenizer path |

Whisper was evaluated on the same 30 Assamese, 30 Bengali and 30 Hindi clips. The covered-language macro WER was 83.93%; the paired sentence-group bootstrap for `Pravega minus Whisper` was -64.19 percentage points (95% interval -76.99 to -54.48 pp). Negative values mean lower error for Pravega under this comparison's sign convention.

This unexpectedly poor result is a diagnostic finding, not a general conclusion about Whisper. The completed artifact did not retain reference/hypothesis text, so it does not yet establish whether the failure arose from prompt/tokenizer behaviour, decoding, output script or language normalization. The runner now records reference and hypothesis text alongside metrics (without audio) so the next opt-in benchmark can expose the failure mode. Do not promote this Whisper run as a teacher until the diagnostics are reviewed.

## 8. Current decision

1. Run the new Gemini comparison only after the account holder explicitly enables the paid API request and supplies a key.
2. Inspect Whisper's per-clip text on a repeat run before changing prompts or rejecting the model family.
3. Continue using the Pravega result as the current measured baseline on this small FLEURS sample.
4. Keep all API comparisons separate from open-model eligibility and CPU deployment claims.
