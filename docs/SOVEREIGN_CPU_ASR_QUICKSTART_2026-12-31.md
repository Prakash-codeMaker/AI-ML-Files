# SOVEREIGN CPU ASR — Linux x86_64 and Python/HTTP quick start

The pinned CPU bundle exposes seven explicit Scheduled Indian languages: Assamese, Bengali, Gujarati, Hindi, Marathi, Odia and Punjabi.

## Install and use

```bash
sudo apt-get update && sudo apt-get install -y python3 python3-venv ffmpeg
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python run_sov_cpu_asr.py --list-languages
python run_sov_cpu_asr.py --audio sample.wav --language bn
```

The archive includes the Linux x86_64 native library, both pinned compressed model packs, VAD, Python binding, CLI, checksums and license notices. FFmpeg converts input to 16 kHz mono. First run expands model assets locally; inference is offline.

## Python interface

```python
from run_sov_cpu_asr import transcribe_file
text = transcribe_file("sample.wav", language="bn", threads=2, beam=4)
```

## HTTP API

```bash
python -m pip install -r requirements-api.txt
python serve_sov_cpu_asr.py
```

The API binds to localhost by default. It provides `/healthz`, `/v1/languages`, `/v1/transcribe` and docs at `/docs`. Uploads are capped at 25 MiB and temporary files are deleted after inference. Add authentication, TLS and rate limits before exposure beyond a trusted local network.

## Evidence boundary

Only Assamese, Bengali, Hindi and Odia have project-specific real-audio benchmark evidence. Gujarati, Marathi and Punjabi are exposed after native runtime smoke checks but do not yet have language-specific accuracy results. This is 7/22 Scheduled Languages, not all 22. The SOVEREIGN Micro student is not included.
