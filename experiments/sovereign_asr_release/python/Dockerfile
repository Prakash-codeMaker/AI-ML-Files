# CPU-first local container. Build from this directory:
# docker build -t sovereign-asr:local .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    OMP_NUM_THREADS=3 \
    MKL_NUM_THREADS=3

RUN apt-get update && apt-get install -y --no-install-recommends \
      ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md NOTICE.md LICENSE ./
COPY src ./src

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.6,<2.16" "torchaudio>=2.6,<2.16" \\
    && python -m pip install --no-cache-dir ".[api,asr]"

EXPOSE 8000
CMD ["sovereign-asr-serve", "--host", "0.0.0.0", "--port", "8000", "--device", "cpu"]
