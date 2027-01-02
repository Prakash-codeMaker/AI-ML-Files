# Indic-Transcribe Core: paired FLEURS evaluation

This adds the Bodhan AI / AI4Bharat Core checkpoint as an additional **local** candidate in the existing four-language FLEURS benchmark. It does not replace IndicConformer, Whisper Small/Base, the benchmark manifest or any existing predictions.

## What is established before running

- The model card specifies a 1.2B-parameter FastConformer + Transformer model and a 4.6 GB checkpoint.
- It supports Assamese (\`as\`), Bengali (\`bn\`), Gujarati (\`gu\`) and Hindi (\`hi\`), among 25 language codes.
- It is gated: accept the terms on the model page and authenticate to Hugging Face before downloading.
- The model ships custom Python code. Review it before execution; the runner requires an explicit acknowledgement.
- The published Core benchmark reports OIWER and includes a comparison to Saaras V3, **not Saaras V4**. Do not present those figures as a Saaras V4 comparison.
- The model's inference code expects native-script output and has a 45-second single-pass limit; use its supplied chunked helper for long audio. The FLEURS pilot clips are short.

Model page: https://huggingface.co/bodhan-ai/indic-transcribe-core

## Use the exact frozen 200-clip FLEURS cohort

First extract the existing benchmark result bundle. It contains the 200-row \`manifest.csv\` and audio files. Keep the references and sample IDs unchanged.

Install the model's documented inference dependencies in a dedicated environment:

\`\`\`bash
python -m pip install torch torchaudio transformers sentencepiece soundfile huggingface_hub
\`\`\`

Accept the model terms at the model page, then authenticate with \`hf auth login\`. Keep the token outside the repository.

Make a copy of the predictions file so the original three-model run stays immutable:

\`\`\`bash
cp data/fleurs-200/predictions.csv data/fleurs-200/predictions-plus-core.csv
\`\`\`

Run a zero-model preflight first. It checks all 200 audio SHA-256 values and sends no audio or network request:

\`\`\`bash
python experiments/sovereign_asr_release/indic_transcribe_core_eval.py \\
  --manifest data/fleurs-200/manifest.csv \\
  --predictions data/fleurs-200/predictions-plus-core.csv \\
  --dry-run
\`\`\`

After accepting the model terms, reviewing its model code and making a suitable GPU available, run:

\`\`\`bash
python experiments/sovereign_asr_release/indic_transcribe_core_eval.py \\
  --manifest data/fleurs-200/manifest.csv \\
  --predictions data/fleurs-200/predictions-plus-core.csv \\
  --acknowledge-gated-model-access \\
  --acknowledge-model-code
\`\`\`

For a cached local snapshot, supply \`--model-dir /path/to/snapshot --offline\`. The script records the resolved snapshot revision in \`indic-transcribe-core-decode-config.json\` and appends \`indic-transcribe-core\` rows to the benchmark's existing three-column predictions schema. It checkpoints every utterance and resumes successful rows.

CPU decoding is opt-in with \`--allow-cpu\`; it may be extremely slow and memory-intensive. The model's companion fine-tuning toolkit documents CPU-only data preparation and validation, but requires an NVIDIA GPU for actual training/decoding. No GPU job is started automatically.

## Score with the same evaluator

Once the original Whisper and IndicConformer rows exist, run the same benchmark evaluator against the copied predictions file and add Core to the model list. Example:

\`\`\`bash
python benchmark/sovereign_benchmark.py evaluate \\
  --manifest data/fleurs-200/manifest.csv \\
  --predictions data/fleurs-200/predictions-plus-core.csv \\
  --output artifacts/fleurs-200-plus-core \\
  --models indicconformer,whisper-small,whisper-base,indic-transcribe-core \\
  --reference-model whisper-base \\
  --bootstrap-resamples 10000 \\
  --verify-audio
\`\`\`

Use the actual evaluator CLI shipped with the benchmark source bundle if its command path differs. Report WER and CER separately by language, paired bootstrap intervals, sample counts, latency and failures. FLEURS has no stable speaker IDs in this selected schema, so uncertainty intervals are utterance-bootstrap only.

## Limitations

- The model is not loaded or benchmarked by CI; CI checks only syntax and manifest-validation code.
- A 200-row four-language pilot does not support a claim of general superiority.
- Native-script output is not the same as verbatim code-mixed/romanized output.
- The Core model is released under the Indic Open Model License; its NVIDIA Canary base model has separate terms. Hosting the model as a service for other people has an additional written-sign-off condition in the Core license. Read both licenses before distribution.
