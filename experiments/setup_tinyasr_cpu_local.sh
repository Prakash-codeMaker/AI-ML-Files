#!/usr/bin/env bash
set -euo pipefail

# Build the exact TinyASR C API integration and download its pinned INT4 packs.
# Usage: bash experiments/setup_tinyasr_cpu_local.sh /absolute/output/directory
OUT_DIR="\${1:-$HOME/.cache/sovereign-tinyasr}"
OUT_DIR="$(mkdir -p "$OUT_DIR" && cd "$OUT_DIR" && pwd)"
RUNTIME_COMMIT="c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
WEIGHTS_REVISION="0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUNTIME_DIR="$OUT_DIR/tinyasr-runtime"
MODELS_DIR="$OUT_DIR/models"

for tool in git rustup cargo cc curl gzip python3 ffmpeg; do
  command -v "$tool" >/dev/null 2>&1 || {
    echo "Missing required tool: $tool" >&2
    exit 2
  }
done

rustup toolchain install nightly --profile minimal
mkdir -p "$MODELS_DIR"

if [ ! -d "$RUNTIME_DIR/.git" ]; then
  git clone https://github.com/dkaraush/tinyasr.git "$RUNTIME_DIR"
fi
git -C "$RUNTIME_DIR" fetch --tags --force origin
git -C "$RUNTIME_DIR" checkout --detach "$RUNTIME_COMMIT"
test "$(git -C "$RUNTIME_DIR" rev-parse HEAD)" = "$RUNTIME_COMMIT"
grep -q 'license = "Apache-2.0"' "$RUNTIME_DIR/Cargo.toml"
grep -q 'uint32_t tinyasr_version' "$RUNTIME_DIR/include/tinyasr.h"
grep -q 'tinyasr_file_new' "$RUNTIME_DIR/include/tinyasr.h"

(
  cd "$RUNTIME_DIR"
  RUSTFLAGS="-C relocation-model=pic" cargo +nightly build --release --features c-api
)
test -s "$RUNTIME_DIR/target/release/libtinyasr.a"

cc -shared -fPIC \
  -I "$RUNTIME_DIR/include" \
  "$REPO_ROOT/third_party/tinyasr/sovereign_tinyasr_bridge.c" \
  "$RUNTIME_DIR/target/release/libtinyasr.a" \
  -ldl -lpthread -lm \
  -o "$OUT_DIR/libsovereign_tinyasr.so"
test -s "$OUT_DIR/libsovereign_tinyasr.so"

BASE_URL="https://huggingface.co/TelegramMessenger/TinyASR/resolve/$WEIGHTS_REVISION/models"
for ASSET in gu-bn-pa-si-or-as.tzf.gz hi-mr-ur.tzf.gz silero_vad.onnx.gz; do
  TARGET="$MODELS_DIR/$ASSET"
  curl --fail --location --retry 4 --retry-delay 3 "$BASE_URL/$ASSET?download=true" --output "$TARGET"
  gzip -t "$TARGET"
  gzip -dc "$TARGET" > "$MODELS_DIR/\${ASSET%.gz}"
done

WEIGHTS_REVISION="$WEIGHTS_REVISION" MODELS_DIR="$MODELS_DIR" python3 - <<'PY'
import hashlib
import json
import os
from pathlib import Path

root = Path(os.environ["MODELS_DIR"])
names = [
    "gu-bn-pa-si-or-as.tzf.gz", "gu-bn-pa-si-or-as.tzf",
    "hi-mr-ur.tzf.gz", "hi-mr-ur.tzf",
    "silero_vad.onnx.gz", "silero_vad.onnx",
]
assets = {}
for name in names:
    path = root / name
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"Missing or empty TinyASR asset: {name}")
    assets[name] = {
        "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
(root / "asset_checksums.json").write_text(
    json.dumps({
        "repository": "TelegramMessenger/TinyASR",
        "revision": os.environ["WEIGHTS_REVISION"],
        "assets": assets,
    }, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
print(json.dumps({
    "status": "ready",
    "models_dir": str(root),
    "assets": {name: item["bytes"] for name, item in assets.items()},
}, indent=2))
PY

echo "TinyASR local runtime ready:"
echo "  Library: $OUT_DIR/libsovereign_tinyasr.so"
echo "  Models:  $MODELS_DIR"
echo "Do not commit these binaries or model assets."
