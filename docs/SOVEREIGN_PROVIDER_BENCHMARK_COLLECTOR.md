# SOVEREIGN provider hypothesis collector

**Status:** prepared and tested with mocked HTTP only. No provider key was read, no live API call was made, no audio was uploaded, and no provider cost was incurred while developing this tool.

## Purpose

`experiments/collect_asr_provider_hypotheses.py` collects provider hypotheses on the same local DEV clips already used by the SOVEREIGN native CPU baseline. It currently supports:

| Provider | Model pinned | REST endpoint | Target-language coverage in this four-language study |
|---|---|---|---|
| Sarvam | `saaras:v4` | `https://api.sarvam.ai/speech-to-text` | Assamese, Bengali, Hindi, Odia |
| Gnani | `prisma-v3.0` | `https://api.vachana.ai/stt/v3` | Hindi and Bengali only |

The collector uses auto language detection for the primary comparison (`unknown` for Saaras v4 and `indic-auto` for Prisma v3.0), with Saaras mode pinned to `transcribe`. This avoids giving one system a known-language hint while the other receives none. Language-conditioned runs and Saaras keyterm prompting belong in separately labelled ablations, not in the primary matched comparison.

Gnani's current published language list includes Hindi and Bengali but not Assamese or Odia. Make a Hindi/Bengali-only manifest for the Gnani run; the collector refuses to upload a mixed four-language manifest to Gnani rather than silently generating incomplete rows.

## Safety and data contract

Every upload requires all of the following:

- A DEV-only JSONL manifest. TEST or unknown splits are refused.
- A human reference, 64-hex speaker HMAC, unique clip ID and unique audio SHA-256.
- A local relative `audio_path` under `--audio-root`.
- A pre-existing local baseline hypothesis in each row.
- A valid mono, uncompressed PCM16 WAV at 8 kHz or 16 kHz, no longer than 30 seconds. The actual bytes are SHA-256 checked against the manifest and the WAV duration must match within 0.10 seconds.
- The explicit `--allow-provider-upload` flag, a provider API key in the environment, and an explicit `--max-clips` cap from 1 to 100.

The collector never prints transcripts, references, audio paths, hashes, HMACs, API keys or raw provider response bodies. It measures client wall-clock latency and preserves detected-language metadata when returned. It does not automatically retry failed requests, so a timeout or provider error cannot trigger hidden repeat charges. After each successful clip, it atomically checkpoints the private output JSONL. Use `--resume` to continue and skip already-collected clips.

The output contains references, hypotheses, HMACs, hashes and local audio paths. Treat it as private data: do not commit it, attach it to a public issue, or upload it to GitHub Actions. Do not use recordings unless their licence, consent and dataset terms permit transmission to the named external provider. Provider requests may incur charges; inspect each vendor's current pricing and account limits before enabling a run.

## Input JSONL shape

One row per unique clip:

```json
{
  "clip_id": "dev-0001",
  "audio_path": "dev-0001.wav",
  "audio_sha256": "<64 lowercase hex characters>",
  "speaker_hmac": "<64 lowercase hex characters>",
  "language": "hi",
  "domain": "read_speech",
  "split": "dev",
  "reference": "नमस्ते दुनिया",
  "duration_seconds": 1.0,
  "hypotheses": {
    "SOVEREIGN_TINYASR_INT4": {
      "text": "नमस्ते दुनिया",
      "latency_seconds": 0.02
    }
  }
}
```

The sample values are placeholders, not a real benchmark record. Never commit a real manifest.

## Run from Windows PowerShell

Use a small, public, licensed, speaker-disjoint DEV sample first. Set the API key only in the current terminal session; do not paste it into source code or a command that is saved in shell history.

Sarvam:

```powershell
$env:SARVAM_API_KEY = "<your Sarvam key>"
python experiments/collect_asr_provider_hypotheses.py `
  --provider sarvam `
  --manifest C:\private\asr\sarvam-input.jsonl `
  --audio-root C:\private\asr\audio `
  --output C:\private\asr\sarvam-dev-with-hypotheses.jsonl `
  --max-clips 10 `
  --allow-provider-upload
```

Gnani (input manifest must contain only Hindi and Bengali rows):

```powershell
$env:GNANI_API_KEY = "<your Gnani key>"
python experiments/collect_asr_provider_hypotheses.py `
  --provider gnani `
  --manifest C:\private\asr\hi-bn-input.jsonl `
  --audio-root C:\private\asr\audio `
  --output C:\private\asr\hi-bn-with-gnani.jsonl `
  --max-clips 10 `
  --allow-provider-upload
```

On macOS/Linux, use the same Python arguments after exporting the matching environment variable.

To resume a previous output after a partial collection, keep the original source `--manifest`, reuse the same existing `--output` path, and add `--resume`. The collector checks that both files describe the same clips and skips completed provider hypotheses; the source manifest is never modified in place.

## Score the collected rows

After every system has a hypothesis for every clip in a particular comparison subset, run the aggregate-only evaluator:

```bash
python experiments/compare_asr_systems.py \
  --input /private/asr/paired-dev.jsonl \
  --output /private/asr/aggregate-report.json \
  --candidate SOVEREIGN_TINYASR_INT4 \
  --replicates 10000
```

Use a separate Hindi/Bengali report for Gnani and a four-language report for Sarvam. Do not compare scores from different clip subsets as if they were paired. Do not include provider outputs collected on a different audio revision or different segmentation. The evaluator reports paired speaker-cluster 95% confidence intervals both overall (macro/micro WER/CER) and separately for each language (WER/CER). Review the per-language intervals alongside the point estimates; do not promote a system solely because its aggregate interval improves.

## Official API references

- Sarvam Saaras v4 REST: https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/rest-api
- Sarvam language codes and automatic detection: https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/how-to/specify-language-codes
- Gnani Prisma v3.0 REST quickstart: https://docs.gnani.ai/api/STT/quickstart
- Gnani current supported language list: https://docs.gnani.ai/api/STT/faq

This collector prepares reproducible comparison data. It does not establish that SOVEREIGN beats either provider; that requires completed matched DEV results, uncertainty intervals and native-runtime verification.
