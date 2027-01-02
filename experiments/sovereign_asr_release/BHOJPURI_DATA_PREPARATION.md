# Bhojpuri data preparation for Indic-Transcribe Core

## Why this path

AI4Bharat's \`Rural_Women_ASR_v2\` is the relevant public data source for the first domain-adaptation experiment. Its current dataset card reports 33,616 Bhojpuri examples and 30,827 Hindi examples (64,443 total), with \`speaker_id\`, \`verbatim\`, \`normalized\`, \`text\`, \`audio_chunk_duration\`, \`district\`, \`scenario\`, and a 48 kHz WAV audio feature. The repository lists CC-BY-4.0. The dataset has no prebuilt train/dev/test split.

Dataset card: https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2

The exporter streams the Bhojpuri split, writes local WAVs, preserves speaker IDs, and emits the flat JSONL manifest expected by AI4Bharat's \`itdb\` tool. It does not transcribe or rewrite text. The default transcript field is \`verbatim\`; choose \`normalized\` or \`text\` explicitly only after inspecting examples and confirming the target text follows Core's native-script policy.

## First: bounded pilot, no GPU

\`\`\`bash
python -m pip install "datasets==4.1.1"
python experiments/sovereign_asr_release/prepare_rural_bhojpuri.py \\
  --output-dir data/rural-women-bhojpuri-pilot \\
  --max-samples 500
\`\`\`

Inspect:
- \`inventory.json\`: accepted/rejected rows, speaker count, hours and scenario/district coverage.
- \`rejects.csv\`: records skipped because of missing speakers/text, invalid audio, or exact duplicate bytes.
- \`manifest.jsonl\`: audio paths, text, language code \`bho\`, and \`speaker_id\`.

The dataset has a large total storage footprint (the dataset card currently reports about 127 GB across both languages). The earlier 500-clip pilot exported recording-level `verbatim` transcripts against chunk audio and is invalid for model training; use only the corrected chunk-level `text` export. The exporter uses streaming and a sample cap so the initial 500-clip pilot does not fetch the entire corpus. Remove the cap only after confirming local disk space and licensing requirements.

## Run the official CPU-supported data QA and split pipeline

From the repository root, after installing AI4Bharat's toolkit with its CPU-only setup:

\`\`\`bash
git clone https://github.com/AI4Bharat/indic-transcribe-core-finetune.git
cd indic-transcribe-core-finetune
scripts/setup.sh --no-nemo
source .venv/bin/activate
\`\`\`

Copy the exporter output under \`data/rural-women-bhojpuri-pilot/\` and the recipe \`recipes/rural_women_bhojpuri_core.yaml\` into the toolkit checkout, then run:

\`\`\`bash
itdb validate-recipe recipes/rural_women_bhojpuri_core.yaml
itdb run recipes/rural_women_bhojpuri_core.yaml \\
  --run-dir work/rural-women-bhojpuri --workers 4
\`\`\`

The recipe explicitly sets 80/10/10 splits. The upstream toolkit groups by speaker/recording/document/duplicate cluster and freezes the resulting split registry; verify that no speaker appears in more than one split by reading \`backhalf/split_report.json\`, \`backhalf/leakage.json\` and \`backhalf/gate_attestation.json\`. Review every quarantine row and raw-to-normalized edit trace. Native mode requires numbers written as words; the data builder does not invent text-normalization targets.

The model tokenizer is gated. The toolkit's \`models.tokenizer: core\` fetches the 4.9 GB Core .nemo bundle to extract tokenizer files. Accept the model terms at https://huggingface.co/bodhan-ai/indic-transcribe-core and authenticate before the data pipeline can finish tokenizer QA and issue a fully verified PASS attestation. Do not put the Hugging Face token into the repository or manifest.

## Training gate: not executable on free CPU

The official \`itdb\` package supports CPU data preparation and QA. The \`itf\` trainer supports \`--dry-run\` without a GPU, but actual decoding and training require an NVIDIA GPU. The released toolkit's real GPU smokes were on H100 and RTX 3080 Laptop hardware. We have not obtained or started any GPU session, and no fine-tuned weights exist yet.

Once a free GPU is actually available, use the upstream recipe and guarded adapter route; do not write an ad-hoc training loop:

\`\`\`bash
itf train --regime adapter_linear --preset quickstart_24gb --model core \\
  --set run.name=rural-bhojpuri-adapter \\
  --set run.output_dir=runs \\
  --set data.manifest_filepath=work/rural-women-bhojpuri/backhalf/packed/flat/train.jsonl \\
  --set data.validation_manifest=work/rural-women-bhojpuri/backhalf/packed/flat/dev.jsonl \\
  --set data.gate.attestation_path=work/rural-women-bhojpuri/backhalf/gate_attestation.json \\
  --dry-run
\`\`\`

A real train run must remove \`--dry-run\` only after inspecting the resolved config, fresh PASS data attestation, hardware memory, exact checkpoint/revision and license closure. Keep a held-out speaker-disjoint test set outside training. Evaluate Core base vs adapter and retained languages using the toolkit's paired-bootstrap certification; a tiny smoke sample is not publishable evidence.

## License and publication warning

The data is CC-BY-4.0 and requires attribution. The Core model license is the Indic Open Model License with separate NVIDIA Canary base-model terms. The model card says public hosting as a service for others requires written sign-off except for stated exceptions. Read and satisfy all model and dataset terms before redistributing weights, hosting inference or sharing any dataset audio.
