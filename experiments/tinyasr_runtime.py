"""Pinned TinyASR INT4 runtime adapter for SOVEREIGN's CPU benchmark.

The runtime packs are downloaded from one immutable Hugging Face revision,
decompressed locally, and verified against the upstream checkpoint manifest.
No credentials, hosted inference API, or paid compute are used.
"""
from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path

TINYASR_REPO = "TelegramMessenger/TinyASR"
TINYASR_REVISION = "fd84d0d9d53869464859e521b7e783ddae89f056"
TINYASR_LIBRARY_REPOSITORY = "https://github.com/dkaraush/tinyasr"
TINYASR_LIBRARY_REVISION = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
TINYASR_RUNTIME_LICENSE = "Apache-2.0"
TINYASR_MODEL_LICENSE_STATUS = (
    "conflicting upstream declarations: the pinned model README declares GPL-3.0-or-later, "
    "while current Hugging Face Hub metadata declares Apache-2.0; publisher clarification required"
)
TINYASR_MODEL_CARD_LICENSE_REVISION = TINYASR_REVISION
TINYASR_RUNNER_READY = (1 << 64) - 1

# Hugging Face's file page and the manifest's runtime_sha256 field report
# the SHA-256 of each uploaded .tzf.gz archive. Verify that source artifact
# before decompressing it; separately record the actual decompressed hash.
PACKS = {
    "gu-bn-pa-si-or-as.tzf.gz": {
        "archive_sha256": "5199fb8981ed019731d7baa1b078043607814b9c10ee76f0ef741a4583d9c83d",
        "languages": ("as", "gu", "or", "pa", "si", "bn"),
    },
    "bn.tzf.gz": {
        "archive_sha256": "acf676cdf33b97072f83224a5af7af105f1a4d86d7e448b6a4afc5d387cba791",
        "languages": ("bn",),
    },
    "hi-mr-ur.tzf.gz": {
        "archive_sha256": "e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed",
        "languages": ("hi", "mr", "ur"),
    },
}

LANGUAGE_PACKS = {
    "assamese": {"language_code": "as", "pack": "gu-bn-pa-si-or-as.tzf.gz"},
    "bengali": {"language_code": "bn", "pack": "bn.tzf.gz"},
    "hindi": {"language_code": "hi", "pack": "hi-mr-ur.tzf.gz"},
    "odia": {"language_code": "or", "pack": "gu-bn-pa-si-or-as.tzf.gz"},
}

VAD_FILENAME = "silero_vad.onnx.gz"
VAD_ARCHIVE_SHA256 = "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13"


def tinyasr_pack_for_language(language: str) -> dict[str, str]:
    """Return the exact pack and code for one supported FLEURS language."""
    try:
        result = LANGUAGE_PACKS[str(language).strip().lower()]
    except KeyError as exc:
        raise ValueError(f"TinyASR benchmark does not cover {language!r}") from exc
    pack = PACKS[result["pack"]]
    if result["language_code"] not in pack["languages"]:
        raise RuntimeError(
            f"TinyASR pack {result['pack']} does not declare {result['language_code']}"
        )
    return dict(result)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unpack_verified(
    compressed_path: Path,
    output_path: Path,
    expected_archive_sha256: str | None,
) -> dict[str, str]:
    """Verify the pinned gzip archive SHA-256, then decompress it atomically.

    Hugging Face's model manifest `runtime_sha256` and its file page's
    `SHA256` are hashes of the uploaded .gz archive, not of decompressed
    .tzf/.onnx bytes. Verify the archive before using its payload.
    """
    compressed_path = Path(compressed_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    archive_digest = sha256_file(compressed_path)
    if (
        expected_archive_sha256 is not None
        and archive_digest != expected_archive_sha256
    ):
        raise ValueError(
            f"TinyASR archive checksum mismatch for {compressed_path.name}: "
            f"expected {expected_archive_sha256}, got {archive_digest}"
        )

    temporary = output_path.with_name(output_path.name + ".partial")
    temporary.unlink(missing_ok=True)
    try:
        with gzip.open(compressed_path, "rb") as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        runtime_digest = sha256_file(temporary)
        if temporary.stat().st_size == 0:
            raise ValueError(f"TinyASR decompressed asset is empty: {compressed_path.name}")
        os.replace(temporary, output_path)
        return {
            "archive_sha256": archive_digest,
            "runtime_sha256": runtime_digest,
        }
    finally:
        temporary.unlink(missing_ok=True)


def _runtime_cache_dir() -> Path:
    configured = os.environ.get("SOVEREIGN_TINYASR_CACHE")
    if configured:
        return Path(configured).expanduser() / TINYASR_REVISION
    return Path.home() / ".cache" / "sovereign" / "tinyasr" / TINYASR_REVISION


def _download_uncompressed(
    filename: str,
    *,
    expected_archive_sha256: str | None,
    offline: bool,
    cache_dir: Path,
) -> tuple[Path, dict[str, str]]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "TinyASR requires huggingface_hub. Install the CPU benchmark requirements."
        ) from exc

    compressed = Path(hf_hub_download(
        repo_id=TINYASR_REPO,
        filename=f"models/{filename}",
        revision=TINYASR_REVISION,
        repo_type="model",
        local_files_only=offline,
        token=False,
    ))
    output_name = filename[:-3] if filename.endswith(".gz") else filename
    output = cache_dir / output_name
    digests = unpack_verified(compressed, output, expected_archive_sha256)
    return output, digests


def _runner_binary() -> Path:
    configured = os.environ.get("SOVEREIGN_TINYASR_BINARY")
    if configured:
        path = Path(configured).expanduser().resolve()
    else:
        root = Path(__file__).resolve().parents[1]
        path = root / "experiments" / "tinyasr_runner" / "target" / "release" / "tinyasr_runner"
        if os.name == "nt":
            path = path.with_suffix(".exe")
    if not path.is_file():
        raise FileNotFoundError(
            f"TinyASR runner binary is missing: {path}. Build it with: "
            "cargo build --release --manifest-path experiments/tinyasr_runner/Cargo.toml"
        )
    return path


def _read_exact(stream, length: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        part = stream.read(length - len(chunks))
        if not part:
            raise RuntimeError("TinyASR runner closed its output pipe unexpectedly")
        chunks.extend(part)
    return bytes(chunks)


class TinyASRRunner:
    """Persistent native process; one loaded pack can serve several languages."""

    def __init__(
        self,
        model_path: Path,
        vad_path: Path,
        *,
        threads: int = 4,
        beam: int = 4,
        binary_path: Path | None = None,
        asset_hashes: dict[str, str] | None = None,
    ):
        if not 1 <= int(threads) <= 64:
            raise ValueError("threads must be between 1 and 64")
        if not 1 <= int(beam) <= 16:
            raise ValueError("beam must be between 1 and 16")
        binary = binary_path or _runner_binary()
        self.asset_hashes = dict(asset_hashes or {})
        self.process = subprocess.Popen(
            [
                str(binary),
                str(Path(model_path).resolve()),
                str(Path(vad_path).resolve()),
                str(int(threads)),
                str(int(beam)),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
        )
        try:
            marker = struct.unpack("<Q", _read_exact(self.process.stdout, 8))[0]
            if marker != TINYASR_RUNNER_READY:
                raise RuntimeError("TinyASR runner did not send its ready marker")
        except Exception:
            self.close(force=True)
            raise

    def transcribe(self, audio, language: str) -> tuple[str, float]:
        if self.process.poll() is not None:
            raise RuntimeError(
                f"TinyASR runner exited with code {self.process.returncode}"
            )
        language_bytes = str(language).encode("ascii")
        if not 1 <= len(language_bytes) <= 32:
            raise ValueError("TinyASR requires one short ASCII language code")

        try:
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("TinyASR adapter requires numpy") from exc
        pcm = np.asarray(audio, dtype="<f4")
        if pcm.ndim != 1:
            raise ValueError("TinyASR expects mono one-dimensional PCM")
        if pcm.size == 0 or not bool(np.isfinite(pcm).all()):
            raise ValueError("TinyASR audio must be non-empty and finite")

        payload = (
            struct.pack("<H", len(language_bytes))
            + language_bytes
            + struct.pack("<Q", int(pcm.size))
            + pcm.tobytes(order="C")
        )
        started = time.perf_counter()
        try:
            self.process.stdin.write(payload)
            self.process.stdin.flush()
            output_length = struct.unpack("<Q", _read_exact(self.process.stdout, 8))[0]
            if output_length > 1_000_000:
                raise RuntimeError("TinyASR returned an implausibly large transcript")
            hypothesis = _read_exact(self.process.stdout, output_length).decode("utf-8")
        except (BrokenPipeError, OSError, UnicodeDecodeError) as exc:
            raise RuntimeError("TinyASR inference protocol failed") from exc
        return hypothesis, time.perf_counter() - started

    def close(self, *, force: bool = False) -> None:
        process = getattr(self, "process", None)
        if process is None:
            return
        if process.poll() is None:
            if force:
                process.terminate()
            else:
                try:
                    if process.stdin:
                        process.stdin.close()
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=5)
        if process.stdout:
            process.stdout.close()
        self.process = process

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def load_tinyasr_pack(
    pack_filename: str,
    *,
    threads: int = 4,
    beam: int = 4,
    offline: bool = False,
) -> TinyASRRunner:
    """Download and verify one exact runtime pack, then launch its CPU worker."""
    if pack_filename not in PACKS:
        raise ValueError(f"Unsupported TinyASR benchmark pack: {pack_filename}")
    cache_dir = _runtime_cache_dir()
    pack_info = PACKS[pack_filename]
    model_path, model_hashes = _download_uncompressed(
        pack_filename,
        expected_archive_sha256=pack_info["archive_sha256"],
        offline=offline,
        cache_dir=cache_dir,
    )
    vad_path, vad_hashes = _download_uncompressed(
        VAD_FILENAME,
        expected_archive_sha256=VAD_ARCHIVE_SHA256,
        offline=offline,
        cache_dir=cache_dir,
    )
    return TinyASRRunner(
        model_path,
        vad_path,
        threads=threads,
        beam=beam,
        asset_hashes={
            "model_archive_sha256": model_hashes["archive_sha256"],
            "model_runtime_sha256": model_hashes["runtime_sha256"],
            "silero_vad_archive_sha256": vad_hashes["archive_sha256"],
            "silero_vad_runtime_sha256": vad_hashes["runtime_sha256"],
            "hub_revision": TINYASR_REVISION,
            "library_revision": TINYASR_LIBRARY_REVISION,
        },
    )
