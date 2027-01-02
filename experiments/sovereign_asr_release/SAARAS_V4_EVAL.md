# Saaras v4 paired evaluation (explicitly paid; never runs automatically)

This evaluator compares SOVEREIGN ASR with Sarvam's current Saaras v4 API using the same public audio manifest and reference transcripts. It is intentionally separate from local inference and **is not free**.

## Cost and safety gate

Sarvam's published pay-as-you-go rate is ₹0.49 per audio minute, billed by the second (check the pricing page again before each run). Other account plans can have different rates. This runner:
- requires `--acknowledge-paid-usage`;
- requires a hard `--max-cost-inr` ceiling;
- estimates all pending audio before sending the first request and adds a 10% safety margin;
- refuses clips longer than the REST API's 30-second limit;
- does not retry failed calls automatically;
- checkpoints successful transcripts so the same rows are not billed twice on resume.

No Sarvam request is made by GitHub Actions or the project tests. Never place API keys in source control, workflow logs or benchmark artifacts.

Official references:
- Saaras v4 docs: https://docs.sarvam.ai/api/api-guides-tutorials/models/saaras
- REST endpoint: https://docs.sarvam.ai/api/api-guides-tutorials/speech-to-text/rest-api
- Pricing: https://docs.sarvam.ai/api/getting-started/pricing

## Zero-cost preflight (recommended first)

The preflight reads only the local manifest/audio metadata. It does not require an API key and makes no network calls:

```bash
python experiments/sovereign_asr_release/saaras_v4_eval.py \\
  --manifest path/to/fleurs-200/manifest.csv \\
  --output artifacts/saaras-v4.csv \\
  --max-rows 2 \\
  --max-cost-inr 1.00 \\
  --dry-run
```

It prints the estimated charge and exits without contacting Sarvam. The ceiling must exceed the estimate plus the 10% safety margin.

## Install and configure

Only after deciding to approve paid use, install from the repository root:

```bash
python -m pip install sarvamai soundfile
```

Linux/macOS:
```bash
export SARVAM_API_KEY="YOUR_KEY"
```

Windows PowerShell:
```powershell
$env:SARVAM_API_KEY = "YOUR_KEY"
```

## Run a deliberately tiny, bounded comparison

```bash
python experiments/sovereign_asr_release/saaras_v4_eval.py \
  --manifest path/to/fleurs-200/manifest.csv \
  --output artifacts/saaras-v4.csv \
  --max-rows 2 \
  --max-cost-inr 1.00 \
  --acknowledge-paid-usage
```

Do not increase the sample count or cost ceiling until you have inspected the preflight estimate. After the 2-row test, compare successful `sample_id` values and score with exactly the same normalization and WER/CER implementation as local models.

## Fairness requirements

- Use the exact same frozen source files and references for every model.
- Use `mode=transcribe` for the standard normalized transcription comparison. Record the mode; `verbatim`, `codemix` and `translit` are different tasks.
- Set the language explicitly from the manifest; don't give one model a reference transcript or custom word list.
- Report per-language WER/CER, sample counts, missing/error rows, latency and the exact date/model/mode.
- Use paired bootstrap confidence intervals over utterances.
- Do not compare Saaras' vendor-reported aggregate against a small FLEURS pilot and call it a win or loss.
- Use only public, appropriately licensed recordings. Do not upload private or sensitive user speech.
