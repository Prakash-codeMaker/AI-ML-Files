# Bhojpuri data preparation for Indic-Transcribe Core

## Dataset and alignment contract

AI4Bharat Rural_Women_ASR_v2 contains 33,616 Bhojpuri examples in its Bhojpuri split. Its schema has three distinct text fields:
- text: the short transcript associated with the individual audio_path chunk. This is the training target for the chunk audio.
- verbatim: a longer, raw transcription associated with the source recording.
- normalized: a longer normalized transcript associated with the source recording.

Never pair the recording-level verbatim or normalized fields directly with a chunk-level audio_path. The first 500-clip pilot used verbatim against chunk audio and is invalid for training. The exporter was corrected: it defaults to text, refuses recording-level fields, measures the real WAV duration and checks it against audio_chunk_duration before writing the training manifest.

Dataset card: https://huggingface.co/datasets/ai4bharat/Rural_Women_ASR_v2
Dataset licence: CC-BY-4.0. Include the required dataset and paper attribution when publishing results.

## Corrected bounded pilot export

Install the streaming reader and run from the repository root:

\`\`\`bash
python -m pip install "datasets==4.1.1"
python experiments/sovereign_asr_release/prepare_rural_bhojpuri.py \
  --output-dir data/rural-women-bhojpuri-pilot \
  --transcript-field text \
  --max-samples 500 \
  --shuffle-buffer-size 5000 \
  --seed 20270102
\`\`\`

The exporter writes:
- manifest.jsonl: chunk-level text, relative audio path, Bhojpuri language code, speaker ID and measured WAV duration; this is the itdb source manifest.
- metadata.jsonl: district, scenario, source duration metadata and source transcript provenance hash.
- inventory.json: accepted/rejected counts, district/scenario coverage, speaker count and duration distribution.
- rejects.csv: rows skipped for missing text/speaker, duplicate audio, non-WAV data or duration mismatch.
- audio/: the local source WAV files.

Inspect inventory.json and rejects.csv before using the data. The shuffle seed and buffer are fixed for reproducibility. A 500-example sample is a pipeline pilot, not a representative benchmark. The dataset card reports about 127 GB across both languages; do not remove the sample cap without checking disk capacity and licensing.

## Upstream itdb pipeline and split rules

Official toolkit: https://github.com/AI4Bharat/indic-transcribe-core-finetune

Install its CPU-only environment on Linux with Python 3.12:

\`\`\`bash
git clone https://github.com/AI4Bharat/indic-transcribe-core-finetune.git
cd indic-transcribe-core-finetune
scripts/setup.sh --no-nemo
source .venv/bin/activate
\`\`\`

Copy the corrected pilot into data/rural-women-bhojpuri-pilot and copy recipes/rural_women_bhojpuri_core.yaml into the toolkit checkout. Then run:

\`\`\`bash
itdb validate-recipe recipes/rural_women_bhojpuri_core.yaml
itdb run recipes/rural_women_bhojpuri_core.yaml \
  --run-dir work/rural-women-bhojpuri --workers 4
\`\`\`

The recipe requests 80/10/10 train/dev/test splits. The toolkit's BackHalf groups connected rows by speaker, recording, document and duplicate-cluster keys before assignment. It also produces a split registry, leakage report, packed manifests, QA report and a signed-by-evidence gate attestation. Review every quarantine/review row and the speaker_split_leakage findings. Keep the test split completely out of training and model selection.

## Critical tokenizer access gate

The Core normalizer checks text against the locked model tokenizer and requires zero unknown tokens. Its default tokenizer source is extracted from the gated 4.9 GB Core checkpoint. The public model card is gated: accept the model licence at https://huggingface.co/bodhan-ai/indic-transcribe-core and authenticate before executing the complete tokenizer QA and back-half recipe. Do not put a Hugging Face token in this repository, a workflow log or a dataset manifest.

Until that gate is satisfied, we can validate chunk/audio alignment, run CPU-side ingestion/audio checks and build an independent speaker-group split, but we must not call the official tokenizer QA or full itdb attestation PASS. A split created outside the full official pipeline is explicitly provisional.

## Training remains a separate hardware gate

The official toolkit's CPU mode supports data preparation and dry-run/config validation, not actual Core inference or training. Actual decoding/fine-tuning requires an NVIDIA GPU. No GPU job has been started and no fine-tuned weights exist.

After the corrected data passes the official tokenizer QA and fresh PASS attestation, request a free NVIDIA GPU session only if the account actually exposes free quota. First run the upstream adapter dry-run; inspect the resolved config, checkpoint, memory requirement, data hashes and licences before any real training. Keep a held-out speaker-disjoint test set untouched.

## Licence and privacy notes

The data is CC-BY-4.0 and requires attribution. The Core model carries the Indic Open Model License plus separate NVIDIA Canary base-model terms. The model card adds conditions for public hosted services. Read and satisfy both model and data terms before redistribution, hosting inference or publishing a derivative checkpoint.
