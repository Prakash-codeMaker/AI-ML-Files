# SOVEREIGN ASR — local Python and CLI (preview)

This is the first local-use interface for the SOVEREIGN ASR experiments. It wraps the **existing AI4Bharat IndicConformer 600M** checkpoint; it is not a newly trained model and not a claim of Gemini-level accuracy.

The default checkpoint is a Diction Labs mirror of AI4Bharat's model. The mirror says its weights and code files are byte-identical to upstream (as checked by the mirror publisher on 2026-10-11); that claim has not been independently audited by this project. Model authorship and training credit belong to AI4Bharat / IIT Madras. The upstream model card states MIT licensing but requires users to accept Hugging Face repository access conditions before downloading the upstream files.

- Upstream model: https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual
- Default mirror: https://huggingface.co/DictionLabs/indic-conformer-600m-multilingual
- Model implementation and language-code list: https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual

## What runs locally

After the model has been downloaded once, audio decoding and inference run on the local computer. There is no hosted inference endpoint, API key, telemetry or automatic audio upload in this package. The first run needs an internet connection to download the model weights and custom model code from Hugging Face. The default model is approximately 600 million parameters and may require substantial RAM; CPU inference will be slower than a suitable GPU.

Supported language codes in the model card: `as`, `bn`, `brx`, `doi`, `gu`, `hi`, `kn`, `kok`, `ks`, `mai`, `ml`, `mni`, `mr`, `ne`, `or`, `pa`, `sa`, `sat`, `sd`, `ta`, `te`, `ur`.

## Install

Use Python 3.10 or newer. Create an isolated environment:

```bash
python -m venv .venv
```

Activate it:

- macOS/Linux: `source .venv/bin/activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`

Install the package and inference dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[asr]"
```

For GPU acceleration, install the PyTorch and TorchAudio wheels matching your CUDA version using the official selector first: https://pytorch.org/get-started/locally/. Then install the remaining dependencies with `python -m pip install -e ".[asr]"`.

## Transcribe

From this directory:

```bash
sovereign-asr sample.wav --language hi
```

The first run downloads and caches the model. Select CPU explicitly when needed:

```bash
sovereign-asr sample.wav --language bn --device cpu
```

Choose another decoder:

```bash
sovereign-asr sample.wav --language gu --decoder rnnt
```

Save machine-readable output:

```bash
sovereign-asr sample.wav --language as --format json --output transcript.json
```

List language codes:

```bash
sovereign-asr --list-languages
```

After the model is cached, block network access and run with:

```bash
sovereign-asr sample.wav --language hi --offline
```

Equivalent Python:

```python
from sovereign_asr import SovereignASR

asr = SovereignASR(device="auto", decoder="ctc")
result = asr.transcribe("sample.wav", language="hi")
print(result.text)
print(result.to_dict())
```


## Run the localhost HTTP API

Install the API extra:

```bash
python -m pip install -e ".[api,asr]"
```

Start a local-only server (the model loads on the first transcription request):

```bash
sovereign-asr-serve --host 127.0.0.1 --port 8000 --device cpu
```

Check health:

```bash
curl http://127.0.0.1:8000/health
```

Transcribe using the OpenAI-style endpoint:

```bash
curl -X POST http://127.0.0.1:8000/v1/audio/transcriptions \
  -F "file=@recording.wav" \
  -F "language=hi" \
  -F "response_format=json"
```

Use `response_format=text` for plain text. The API currently accepts WAV, FLAC and OGG files up to 25 MiB, requires an explicit language code, and supports the `ctc` and `rnnt` decoder selection. Audio is written to a temporary file during a request and removed afterward; transcripts are returned to the caller and not stored by the server.

### Docker (CPU-first)

Build from this directory:

```bash
docker build -t sovereign-asr:local .
```

Run with model cache persistence, exposing the service only on the local machine:

```bash
docker volume create sovereign-hf-cache
docker run --rm \
  -p 127.0.0.1:8000:8000 \
  -v sovereign-hf-cache:/root/.cache/huggingface \
  sovereign-asr:local
```

The first transcription downloads the model into the named cache volume. Subsequent container runs reuse the cache. The container image installs CPU PyTorch; GPU support requires building a matching image with the correct PyTorch/CUDA runtime.

A ready-to-use Docker Compose file is included as `docker-compose.yml`.

**Security:** keep the host port bound to `127.0.0.1`. The container process listens on all interfaces inside its isolated network namespace, but the published host port is loopback-only. Do not expose it on a LAN or public network without authentication, TLS, rate limits and a privacy review. For a reverse proxy, add authentication before routing any traffic to the service.

## Model-code security

The model loader uses Transformers `trust_remote_code=True` because this checkpoint publishes custom model code. That means Python code from the model repository is executed on your computer when the model is first loaded. The default model revision is pinned to a commit to avoid silently following a moving branch, but a revision pin is not a security audit. Review the model repository and use only a model source you trust. You can override the model ID and revision explicitly with `--model-id` and `--revision`.

## Audio formats and duration

The first version reads formats supported by SoundFile (commonly WAV and FLAC). Convert MP3/AAC/M4A to WAV with ffmpeg before running:

```bash
ffmpeg -i input.mp3 -ac 1 -ar 16000 output.wav
```

The model expects 16 kHz mono; the package converts supported inputs automatically. The model publisher reports possible word drops for continuous audio around/above 18 seconds. This starter CLI warns on audio longer than 15 seconds and does not silently split it. For longer recordings, split at natural pauses and transcribe each segment, or wait for the separately tested VAD/long-form adapter.

## Tests

The utility tests do not download model weights:

```bash
python -m pip install -e ".[test]"
python -m unittest discover -s tests -v
```

## Model and package boundaries

- Package wrapper code: MIT.
- Model weights and custom model code: follow the upstream model's MIT license and attribution.
- Default Diction Labs mirror: publisher claims byte-identical files to upstream; this project has not independently verified every file.
- Do not remove upstream attribution or imply that SOVEREIGN trained the checkpoint.
- This is a preview implementation. Benchmark scores, device compatibility and long-form behavior must be published from tests before production claims.
