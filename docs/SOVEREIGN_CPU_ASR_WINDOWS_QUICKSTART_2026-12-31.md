# SOVEREIGN CPU ASR — Windows x64 quick start

This Windows x64 CPU build exposes seven explicit Scheduled Indian languages: Assamese (`as`), Bengali (`bn`), Gujarati (`gu`), Hindi (`hi`), Marathi (`mr`), Odia (`or`) and Punjabi (`pa`).

1. Download and extract `SOVEREIGN-CPU-ASR-windows-x64.zip`.
2. Install Python 3.10+ and FFmpeg; ensure both are on PATH.
3. In PowerShell:

```powershell
python -m pip install -r requirements.txt
python .\run_sov_cpu_asr.py --list-languages
python .\run_sov_cpu_asr.py --audio .\sample.wav --language hi
```

For in-process Python use, import `transcribe_file` from `run_sov_cpu_asr.py`. For HTTP use, install `requirements-api.txt` and run `python serve_sov_cpu_asr.py`; it binds to localhost by default.

Real-audio benchmarks currently cover Assamese, Bengali, Hindi and Odia only. Gujarati, Marathi and Punjabi are native-runtime smoke-tested but not accuracy-benchmarked. This is 7/22 Scheduled Languages, not complete Indian-language coverage.
