# Gemini Transcribe 1 comparison runner

This adds a **hosted reference-model adapter** for the SOVEREIGN ASR FLEURS pilot. It does not replace the offline models and does not make the project dependent on Gemini.

## Important data notice

The Gemini API Free Tier is free of charge for Gemini Transcribe 1 at the time this guide was checked, but Google's pricing page marks free-tier content as **used to improve Google products**. Use only public benchmark audio whose licence permits upload to Google. Do not run this on private recordings, customer calls, health information, or any audio where the speaker has not consented to this transfer. Re-check Google's policy and quota before each benchmark run.

Sources:
- https://aistudio.google.com/docs/pricing
- https://docs.cloud.google.com/gemini/platform/models/gemini/transcribe-1

## Install

```bash
python -m pip install "google-genai>=1.0.0"
```

## Set an API key

Linux / macOS:

```bash
export GEMINI_API_KEY="YOUR_KEY"
```

Windows PowerShell:

```powershell
$env:GEMINI_API_KEY = "YOUR_KEY"
```

Create a key from Google AI Studio. Never commit the key or paste it into an issue, notebook or log.

## Run on a public FLEURS manifest

Run from the repository root, after downloading and extracting the benchmark artifact locally:

```bash
python experiments/sovereign_asr_release/gemini_transcribe_eval.py \
  --manifest path/to/data/fleurs-200/manifest.csv \
  --output artifacts/gemini_transcribe_1.csv \
  --acknowledge-google-free-tier-data-use
```

The explicit acknowledgement flag is mandatory. It confirms that the operator has checked the data-use notice and is sending only suitable public benchmark audio.

The script:
- calls `gemini-transcribe-1` in `VERBATIM` mode (not the text-cleaning SMART mode);
- applies a BCP-47 language hint for Assamese, Bengali, Gujarati and Hindi;
- saves each completed transcript as a checkpoint so interrupted runs can resume;
- stores sample IDs, status, latency and error messages in CSV;
- never writes the API key into the output.

To make a tiny connectivity test, add `--max-rows 2`. After the pilot run, compare the resulting `sample_id` values with the frozen manifest before scoring. Only successful rows should enter WER/CER.

## Evaluation requirements

Use the same normalization and WER/CER implementation as the open-model run. Do not compare the Gemini output with a different text normalizer. Report the exact model ID, timestamp, request config, language hint, missing/error rows and sample count. Use paired bootstrap intervals over the same utterances.

## Important limitations

This script is an experimental adapter, not a production service. It does not retry quota failures, upload audio to Google Cloud Storage, use diarization, or implement word-level timing. It stores transcripts locally in plaintext; protect and delete the output when no longer needed.
