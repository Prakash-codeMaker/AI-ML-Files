# Build from the repository root:
# docker build -f runtime/sovereign_cpu_asr/Dockerfile -t sovereign-asr:preview .
FROM rust:1.101.0-bookworm AS native-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git ca-certificates pkg-config libssl-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/dkaraush/tinyasr.git /src/tinyasr \
    && git -C /src/tinyasr checkout c2e03f26442ab2e4b9e14c3919a85eede2f86d84 \
    && test "$(git -C /src/tinyasr rev-parse HEAD)" = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"

COPY third_party/tinyasr/sovereign_tinyasr_bridge.c /tmp/sovereign_tinyasr_bridge.c
WORKDIR /src/tinyasr
RUN RUSTFLAGS="-C relocation-model=pic" cargo build --release --features c-api \
    && mkdir -p /out \
    && cc -shared -fPIC -I include \
       /tmp/sovereign_tinyasr_bridge.c target/release/libtinyasr.a \
       -ldl -lpthread -lm -o /out/libsovereign_tinyasr.so

FROM python:3.11-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    CUDA_VISIBLE_DEVICES=""

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg curl ca-certificates libgcc-s1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/sovereign-asr
COPY runtime/sovereign_cpu_asr/ ./
COPY LICENSE-SOVEREIGN ./licenses/SOVEREIGN_CODE_LICENSE.txt
COPY third_party/silero-vad/LICENSE ./licenses/SILERO_VAD_LICENSE.txt
COPY third_party/silero-vad/SOURCE.md ./licenses/SILERO_VAD_SOURCE.md
COPY sovereign_fast/tinyasr_capi.py ./sovereign_fast/tinyasr_capi.py
COPY --from=native-builder /out/libsovereign_tinyasr.so ./lib/libsovereign_tinyasr.so

RUN set -eux; \
    mkdir -p models licenses; \
    BASE="https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"; \
    curl --fail --location --retry 4 "$BASE/models/gu-bn-pa-si-or-as.tzf.gz?download=true" -o models/gu-bn-pa-si-or-as.tzf.gz; \
    curl --fail --location --retry 4 "$BASE/models/hi-mr-ur.tzf.gz?download=true" -o models/hi-mr-ur.tzf.gz; \
    curl --fail --location --retry 4 "$BASE/models/silero_vad.onnx.gz?download=true" -o models/silero_vad.onnx.gz; \
    curl --fail --location --retry 4 "$BASE/LICENSE?download=true" -o licenses/TINYASR_WEIGHTS_LICENSE.txt; \
    curl --fail --location --retry 4 "$BASE/README.md?download=true" -o licenses/TINYASR_MODEL_CARD.md; \
    curl --fail --location --retry 4 "https://raw.githubusercontent.com/dkaraush/tinyasr/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/LICENSE" -o licenses/TINYASR_RUNTIME_LICENSE.txt; \
    echo "5199fb8981ed019731d7baa1b078043607814b9c10ee76f0ef741a4583d9c83d  models/gu-bn-pa-si-or-as.tzf.gz" | sha256sum -c -; \
    echo "e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed  models/hi-mr-ur.tzf.gz" | sha256sum -c -; \
    echo "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13  models/silero_vad.onnx.gz" | sha256sum -c -; \
    gzip -t models/gu-bn-pa-si-or-as.tzf.gz; \
    gzip -t models/hi-mr-ur.tzf.gz; \
    gzip -t models/silero_vad.onnx.gz; \
    python -m pip install --no-cache-dir -r requirements-api.txt; \
    python run_sov_cpu_asr.py --list-languages; \
    python serve_sov_cpu_asr.py --help

RUN useradd --create-home --uid 10001 sovereign \
    && chown -R sovereign:sovereign /opt/sovereign-asr
USER sovereign
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)" || exit 1
ENTRYPOINT ["python", "serve_sov_cpu_asr.py", "--host", "0.0.0.0", "--port", "8000"]
