# SOVEREIGN CPU ASR — offline seven-language runtime

Run local CPU speech recognition without CUDA, a GPU, an API key or hosted inference. This bundle wraps the pinned upstream TinyASR INT4 runtime with a SOVEREIGN CLI, Python function and optional local HTTP API.

## Enabled Scheduled Indian languages

| Code | Language | Model pack | Current evidence |
|---|---|---|---|
| `as` | Assamese | `gu-bn-pa-si-or-as` | Accuracy benchmark available |
| `bn` | Bengali | `gu-bn-pa-si-or-as` | Accuracy benchmark available |
| `gu` | Gujarati | `gu-bn-pa-si-or-as` | Runtime smoke only; accuracy not benchmarked |
| `hi` | Hindi | `hi-mr-ur` | Accuracy benchmark available |
| `mr` | Marathi | `hi-mr-ur` | Runtime smoke only; accuracy not benchmarked |
| `or` | Odia | `gu-bn-pa-si-or-as` | Accuracy benchmark available |
| `pa` | Punjabi | `gu-bn-pa-si-or-as` | Runtime smoke only; accuracy not benchmarked |

This is **7 of India's 22 Scheduled Languages, not all 22**. Language selection is explicit; automatic language identification is not enabled.

## Interfaces

- **CLI:** `python run_sov_cpu_asr.py --audio sample.wav --language bn`
- **Python:** `from run_sov_cpu_asr import transcribe_file` after extracting the bundle.
- **HTTP API:** `python -m pip install -r requirements-api.txt && python serve_sov_cpu_asr.py`. Localhost is the default bind.
- **Docker:** `docker build -f runtime/sovereign_cpu_asr/Dockerfile -t sovereign-asr:preview .` from the repository root.

## Install — Windows x64

1. Download and extract `SOVEREIGN-CPU-ASR-windows-x64.zip`.
2. Install Python 3.10+ and FFmpeg; ensure `python` and `ffmpeg` are on PATH.
3. In PowerShell, run:

```powershell
python -m pip install -r requirements.txt
python .\run_sov_cpu_asr.py --list-languages
python .\run_sov_cpu_asr.py --audio .\sample.wav --language hi
```

## Install — Linux x86_64

1. Download and extract `SOVEREIGN-CPU-ASR-linux-x86_64.zip`.
2. Install Python 3.10+, FFmpeg and native runtime dependencies:

```bash
sudo apt-get update && sudo apt-get install -y python3 python3-venv ffmpeg
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
python run_sov_cpu_asr.py --list-languages
python run_sov_cpu_asr.py --audio sample.wav --language hi
```

Use `--threads 2` on low-power laptops. `--beam 4` is the upstream quality-oriented default; `--beam 1` may reduce CPU work at a possible accuracy cost. The first run expands compressed model/VAD assets locally. Recognition is offline.

## Python interface

```python
from run_sov_cpu_asr import transcribe_file
text = transcribe_file("sample.wav", language="bn", threads=2, beam=4)
```

## Physical-device diagnostic

After extracting the ZIP and installing the runtime dependency (`python -m pip install -r requirements.txt`), run the included local checker:

**Windows:** double-click `VERIFY_INSTALL.bat`, then enter the path to a clear 10–60 second speech recording and its known language code.

**Linux:** run `./VERIFY_INSTALL.sh` from the extracted bundle folder.

The diagnostic verifies required bundle files and all three model/VAD SHA-256 hashes, checks Python/FFmpeg and the native runtime, then performs one real local transcription. It prints hardware/runtime timing and writes `sovereign-device-report.json` in the bundle folder. The report excludes the transcript and full audio path. Audio remains on the device; inference does not call a hosted API.

Use a recording in the language you select (`as`, `bn`, `gu`, `hi`, `mr`, `or` or `pa`). This is an installation/performance diagnostic, not an accuracy score. For meaningful accuracy evaluation, use a manually verified transcript and a representative held-out set.

## Local HTTP API

Install `requirements-api.txt` and run `python serve_sov_cpu_asr.py`. The server defaults to `127.0.0.1:8000`; see `/docs`, `/healthz`, `/v1/languages` and POST multipart audio to `/v1/transcribe`. Uploads are capped at 25 MiB and temporary files are deleted after inference. Requests are serialized conservatively. Do not expose this API publicly without authentication, TLS, rate limits and deployment monitoring.

## Docker

```bash
docker build -f runtime/sovereign_cpu_asr/Dockerfile -t sovereign-asr:preview .
docker run --rm -p 127.0.0.1:8000:8000 sovereign-asr:preview
```

Then open `http://127.0.0.1:8000/docs`. Model assets are pinned and checksummed at image build; inference does not call a hosted model API.

## Model and licenses

The original SOVEREIGN runtime files shipped in this bundle are licensed under Apache-2.0 as scoped in `licenses/SOVEREIGN_CODE_LICENSE.txt`. This is deliberately not a license for the entire mixed `AI-ML-Files` repository. TinyASR runtime and weights retain their separate Apache-2.0 license; the embedded Silero VAD retains its MIT license. Keep all license texts and attribution notices with the bundle.

- Runtime: `dkaraush/tinyasr`, commit `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`.
- Weights: `TelegramMessenger/TinyASR`, revision `0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239`.
- Assamese/Bengali/Gujarati/Odia/Punjabi use `gu-bn-pa-si-or-as`; Hindi/Marathi use the distinct `hi-mr-ur` pack.
- Runtime and weights declare Apache-2.0. The model card attributes training data to YODAS v3 under CC BY 3.0 and identifies Silero VAD as MIT-licensed. Retain `SOVEREIGN_CODE_LICENSE.txt`, all upstream license/attribution files and `THIRD_PARTY_NOTICES.md`.

These are upstream pretrained weights, not a newly trained SOVEREIGN model. The SOVEREIGN Micro student is separate and is not included.

## Accuracy boundary

The matched 120-clip FLEURS comparison (30 each Assamese, Bengali, Hindi and Odia) measured **17.53% macro WER / 5.98% macro CER** and 0.534 s mean CPU latency per clip. It is small read-speech evidence; the paired WER interval versus a competing model crossed zero and Hindi was a relative weakness. Gujarati, Marathi and Punjabi do not yet have project-specific accuracy benchmarks.

A separate 90-clip Assamese/Bengali/Odia native-runtime check measured 18.83% macro WER / 4.64% macro CER; do not combine that result with the 120-clip comparison. Conversation, code-switching, noise, accents, streaming and diarization are not comprehensively validated.

Prebuilt CI bundles target Linux x86_64 and Windows x64. macOS, ARM64, mobile, browser/WASM and a PyPI wheel are not yet first-party SOVEREIGN distributions.
