#!/usr/bin/env python3
"""Bounded, privacy-safe preflight for official IndicVoices v1 VALID archives.

Downloads only the four publisher-linked v1 VALID archives. It never requests
TRAIN or TEST objects, never extracts an archive wholesale, rejects unsafe tar
members, and reports aggregate schema/audio integrity only.

Example:
  python preflight_indicvoices_raw_archives.py --download \
    --output-dir ./indicvoices-v1-valid --sample-audio-per-archive 8

Default mode checks only remote metadata. Use --download to retrieve the fixed
allow-listed objects after reviewing the publisher's current conditions.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import math
import os
from pathlib import PurePosixPath
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
import wave
from typing import Any

BASE_URL = "https://iv-release.objectstore.e2enetworks.net/dmu_release/"
ARCHIVES: dict[str, dict[str, Any]] = {
    "assamese": {
        "filename": "v1_Assamese_valid.tgz",
        "size_bytes": 284_367_413,
        "etag": "cce110f3855ac3e07996e9101c3de460-17",
        "last_modified": "2025-07-10T15:13:22.751Z",
    },
    "bengali": {
        "filename": "v1_Bengali_valid.tgz",
        "size_bytes": 191_076_850,
        "etag": "403c961cf7229089019156df1faa44c2-12",
        "last_modified": "2025-07-10T15:13:07.875Z",
    },
    "hindi": {
        "filename": "v1_Hindi_valid.tgz",
        "size_bytes": 207_161_909,
        "etag": "d8a1ad1b95dbc802ba8e74b7fae70c57-13",
        "last_modified": "2025-07-10T15:13:03.935Z",
    },
    "odia": {
        "filename": "v1_Odia_valid.tgz",
        "size_bytes": 245_810_708,
        "etag": "a2fe8cc528c36fd2a177989294353500-15",
        "last_modified": "2025-07-10T15:13:12.087Z",
    },
}
TOTAL_BYTES = sum(int(x["size_bytes"]) for x in ARCHIVES.values())
MAX_ANNOTATION_BYTES = 8 * 1024 * 1024
MAX_SAMPLE_WAV_BYTES = 256 * 1024 * 1024


class PreflightError(RuntimeError):
    """Raised when a source archive fails a safety or integrity check."""


def _normalize_etag(value: str | None) -> str | None:
    return value.strip().strip('"') if value else None


def check_remote_metadata(language: str, timeout: int = 30) -> dict[str, Any]:
    spec = ARCHIVES[language]
    request = urllib.request.Request(
        BASE_URL + str(spec["filename"]),
        method="HEAD",
        headers={"User-Agent": "SOVEREIGN-IndicVoices-preflight/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", None)
            length = response.headers.get("Content-Length")
            etag = _normalize_etag(response.headers.get("ETag"))
            modified = response.headers.get("Last-Modified")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PreflightError(f"{language}: HEAD request failed: {type(exc).__name__}: {exc}") from exc

    if status != 200:
        raise PreflightError(f"{language}: unexpected HEAD status {status}")
    if length is None or int(length) != int(spec["size_bytes"]):
        raise PreflightError(f"{language}: Content-Length differs from pinned object listing")
    if etag != spec["etag"]:
        raise PreflightError(f"{language}: ETag changed; refresh the official listing before download")
    if not modified:
        raise PreflightError(f"{language}: Last-Modified header missing")
    try:
        actual = parsedate_to_datetime(modified).astimezone(timezone.utc).replace(microsecond=0)
        expected = datetime.fromisoformat(str(spec["last_modified"]).replace("Z", "+00:00"))
        expected = expected.astimezone(timezone.utc).replace(microsecond=0)
    except (TypeError, ValueError) as exc:
        raise PreflightError(f"{language}: Last-Modified header could not be parsed") from exc
    if actual != expected:
        raise PreflightError(f"{language}: Last-Modified changed; review source metadata")
    return {
        "language": language,
        "filename": spec["filename"],
        "http_status": status,
        "content_length_bytes": int(length),
        "etag": etag,
        "last_modified": modified,
        "metadata_matches_pinned_listing": True,
    }


def download_archive(language: str, output_dir: str, timeout: int = 60) -> str:
    spec = ARCHIVES[language]
    os.makedirs(output_dir, exist_ok=True)
    destination = os.path.join(output_dir, str(spec["filename"]))
    partial = destination + ".part"
    if os.path.isfile(destination):
        if os.path.getsize(destination) == int(spec["size_bytes"]):
            return destination
        raise PreflightError(f"{language}: existing archive has the wrong size; remove it explicitly")
    request = urllib.request.Request(
        BASE_URL + str(spec["filename"]),
        headers={"User-Agent": "SOVEREIGN-IndicVoices-preflight/1.0"},
    )
    written = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, open(partial, "wb") as target:
            if response.status != 200:
                raise PreflightError(f"{language}: unexpected GET status {response.status}")
            if int(response.headers.get("Content-Length", "-1")) != int(spec["size_bytes"]):
                raise PreflightError(f"{language}: response size differs from pinned listing")
            if _normalize_etag(response.headers.get("ETag")) != spec["etag"]:
                raise PreflightError(f"{language}: ETag changed during download")
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                written += len(block)
                if written > int(spec["size_bytes"]):
                    raise PreflightError(f"{language}: download exceeded expected size")
                target.write(block)
            target.flush()
            os.fsync(target.fileno())
        if written != int(spec["size_bytes"]):
            raise PreflightError(f"{language}: incomplete download ({written} bytes)")
        os.replace(partial, destination)
    except Exception:
        try:
            os.remove(partial)
        except FileNotFoundError:
            pass
        raise
    return destination


def _safe_member_name(name: str) -> str:
    if "\\" in name:
        raise PreflightError("archive contains a path with backslash separators")
    path = PurePosixPath(name)
    parts = tuple(p for p in path.parts if p not in ("", "."))
    if path.is_absolute() or not parts or any(p == ".." for p in parts):
        raise PreflightError("archive contains an absolute or parent-traversal path")
    return "/".join(parts)


def _segment_stats(annotation: dict[str, Any], language: str, json_name: str) -> dict[str, Any]:
    if not isinstance(annotation, dict):
        raise PreflightError(f"{language}: annotation JSON root is not an object")
    if not str(annotation.get("speaker_id", "")).strip():
        raise PreflightError(f"{language}: annotation missing recording speaker_id")
    verbatim, normalized = annotation.get("verbatim"), annotation.get("normalized")
    if not isinstance(verbatim, list) or not isinstance(normalized, list) or not verbatim:
        raise PreflightError(f"{language}: missing non-empty verbatim/normalized arrays")
    if len(verbatim) != len(normalized):
        raise PreflightError(f"{language}: verbatim and normalized segment counts differ")
    durations = []
    usable = 0
    for index, (vrow, nrow) in enumerate(zip(verbatim, normalized)):
        if not isinstance(vrow, dict) or not isinstance(nrow, dict):
            raise PreflightError(f"{language}: malformed segment at index {index}")
        try:
            start, end = float(vrow["start"]), float(vrow["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PreflightError(f"{language}: missing/non-numeric segment timing at index {index}") from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise PreflightError(f"{language}: invalid segment time range at index {index}")
        vtext, ntext = vrow.get("text"), nrow.get("text")
        if not isinstance(vtext, str) or not isinstance(ntext, str):
            raise PreflightError(f"{language}: missing transcript text at index {index}")
        durations.append(end - start)
        usable += int(bool(vtext.strip()) and bool(ntext.strip()))
    return {
        "speaker_id_present": True,
        "segment_count": len(verbatim),
        "usable_gold_segment_count": usable,
        "max_segment_end_seconds": max(float(row["end"]) for row in verbatim),
        "min_segment_duration_seconds": min(durations),
        "max_segment_duration_seconds": max(durations),
    }


def _inspect_wave(path: str, soundfile_module: Any | None) -> dict[str, Any]:
    if soundfile_module is not None:
        try:
            import numpy as np  # type: ignore
            info = soundfile_module.info(path)
            if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
                raise PreflightError("sample audio has invalid frame/rate/channel metadata")
            frames_to_read = min(int(info.samplerate), int(info.frames))
            data, rate = soundfile_module.read(
                path, frames=frames_to_read, dtype="float32", always_2d=True
            )
            if len(data) == 0 or rate != info.samplerate:
                raise PreflightError("sample decode returned no frames or a mismatched rate")
            return {
                "sample_rate": int(info.samplerate),
                "channels": int(info.channels),
                "frames": int(info.frames),
                "duration_seconds": info.frames / info.samplerate,
                "sample_decode_ok": bool(np.isfinite(data).all()),
            }
        except Exception as exc:
            raise PreflightError(f"sample audio decode failed: {type(exc).__name__}: {exc}") from exc
    try:
        with wave.open(path, "rb") as handle:
            rate, frames = handle.getframerate(), handle.getnframes()
            channels, width = handle.getnchannels(), handle.getsampwidth()
            if rate <= 0 or frames <= 0 or channels <= 0:
                raise PreflightError("sample WAV has invalid frame/rate/channel metadata")
            if not handle.readframes(min(rate, frames)):
                raise PreflightError("sample WAV frame decode returned no data")
            return {
                "sample_rate": rate, "channels": channels, "sample_width_bytes": width,
                "frames": frames, "duration_seconds": frames / rate, "sample_decode_ok": True,
            }
    except (wave.Error, EOFError, OSError) as exc:
        raise PreflightError(f"sample WAV decode failed: {type(exc).__name__}: {exc}") from exc


def inspect_archive(path: str, language: str, sample_audio_count: int = 8) -> dict[str, Any]:
    try:
        import soundfile as sf  # type: ignore
    except ImportError:
        sf = None

    json_records: dict[str, dict[str, Any]] = {}
    speaker_fingerprints: set[str] = set()
    wav_names: set[str] = set()
    file_count = total_member_bytes = 0
    extensions: Counter[str] = Counter()
    sample_files: dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="indicvoices-audio-samples-") as sample_dir:
        try:
            archive = tarfile.open(path, mode="r|gz")
        except (tarfile.TarError, OSError) as exc:
            raise PreflightError(f"{language}: not a readable gzip tar: {exc}") from exc
        with archive:
            for member in archive:
                safe_name = _safe_member_name(member.name)
                if member.isdir():
                    continue
                if not member.isfile():
                    raise PreflightError(f"{language}: non-regular tar member rejected")
                file_count += 1
                total_member_bytes += max(0, member.size)
                if total_member_bytes > 100 * 1024**3:
                    raise PreflightError(f"{language}: uncompressed archive exceeds 100 GiB cap")
                suffix = PurePosixPath(safe_name).suffix.lower()
                extensions[suffix or "<none>"] += 1
                if suffix == ".json":
                    if member.size > MAX_ANNOTATION_BYTES:
                        raise PreflightError(f"{language}: oversized annotation JSON rejected")
                    stream = archive.extractfile(member)
                    if stream is None:
                        raise PreflightError(f"{language}: annotation member could not be read")
                    raw = stream.read(MAX_ANNOTATION_BYTES + 1)
                    if len(raw) > MAX_ANNOTATION_BYTES:
                        raise PreflightError(f"{language}: annotation JSON exceeds size cap")
                    try:
                        annotation = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise PreflightError(f"{language}: invalid UTF-8 annotation JSON") from exc
                    stem = safe_name[:-5]
                    if stem in json_records:
                        raise PreflightError(f"{language}: duplicate annotation member")
                    json_records[stem] = _segment_stats(annotation, language, safe_name)
                    speaker_fingerprints.add(
                        hashlib.sha256(str(annotation["speaker_id"]).strip().encode("utf-8")).hexdigest()
                    )
                elif suffix == ".wav":
                    stem = safe_name[:-4]
                    if stem in wav_names:
                        raise PreflightError(f"{language}: duplicate WAV member")
                    wav_names.add(stem)
                    if len(sample_files) < sample_audio_count:
                        if member.size > MAX_SAMPLE_WAV_BYTES:
                            raise PreflightError(f"{language}: sample WAV exceeds safety cap")
                        stream = archive.extractfile(member)
                        if stream is None:
                            raise PreflightError(f"{language}: sample WAV member could not be read")
                        sample_path = os.path.join(
                            sample_dir, hashlib.sha256(stem.encode()).hexdigest() + ".wav"
                        )
                        with open(sample_path, "wb") as target:
                            shutil.copyfileobj(stream, target, length=1024 * 1024)
                        if os.path.getsize(sample_path) != member.size:
                            raise PreflightError(f"{language}: sample WAV byte count mismatch")
                        sample_files[stem] = sample_path
                else:
                    raise PreflightError(f"{language}: unexpected archive member extension {suffix!r}")

        annotation_names, audio_names = set(json_records), wav_names
        missing_wav, missing_json = annotation_names - audio_names, audio_names - annotation_names
        if missing_wav or missing_json:
            raise PreflightError(
                f"{language}: annotation/audio pairing mismatch "
                f"(JSON without WAV: {len(missing_wav)}, WAV without JSON: {len(missing_json)})"
            )
        if not annotation_names and not audio_names:
            raise PreflightError(f"{language}: archive contains no recording pairs")

        decoded = []
        for stem, sample_path in sample_files.items():
            audio = _inspect_wave(sample_path, sf)
            max_end = json_records[stem]["max_segment_end_seconds"]
            if max_end > audio["duration_seconds"] + max(0.05, 0.01 * audio["duration_seconds"]):
                raise PreflightError(f"{language}: annotation segment exceeds paired recording duration")
            decoded.append(audio)

    if not decoded:
        raise PreflightError(f"{language}: no paired sample WAV could be decoded")
    return {
        "language": language,
        "archive_file_count": file_count,
        "recordings_with_annotations": len(annotation_names),
        "recordings_with_audio": len(audio_names),
        "paired_recordings": len(annotation_names & audio_names),
        "segment_count": sum(x["segment_count"] for x in json_records.values()),
        "nonempty_verbatim_and_normalized_segment_count": sum(
            x["usable_gold_segment_count"] for x in json_records.values()
        ),
        "speaker_id_field_present_for_all_recordings": all(
            x["speaker_id_present"] for x in json_records.values()
        ),
        "distinct_speaker_count_aggregate": len(speaker_fingerprints),
        "audio_sample_count_decoded": len(decoded),
        "decoded_sample_audio": {
            "sample_rates_hz": sorted({x["sample_rate"] for x in decoded}),
            "channel_counts": sorted({x["channels"] for x in decoded}),
            "decode_ok_count": sum(bool(x["sample_decode_ok"]) for x in decoded),
            "segments_within_recording_bounds_for_decoded_samples": True,
        },
        "archive_member_extensions": dict(sorted(extensions.items())),
        "uncompressed_member_bytes": total_member_bytes,
        "raw_identifiers_or_transcript_values_emitted": False,
    }


def run_preflight(output_dir: str, download: bool, sample_audio_count: int, max_total_bytes: int) -> dict[str, Any]:
    if max_total_bytes < TOTAL_BYTES:
        raise PreflightError(
            f"--max-total-bytes must be at least {TOTAL_BYTES} for the four v1 VALID archives"
        )
    report: dict[str, Any] = {
        "dataset": "ai4bharat/IndicVoices",
        "source_route": "publisher-linked E2E Networks object store",
        "scope": "v1 VALID only; no TRAIN or TEST objects requested",
        "planned_archive_count": len(ARCHIVES),
        "planned_compressed_bytes": TOTAL_BYTES,
        "planned_compressed_gib": round(TOTAL_BYTES / 1024**3, 4),
        "download_requested": download,
        "languages": {},
        "test_split_accessed": False,
        "raw_identifiers_or_transcript_values_emitted": False,
    }
    os.makedirs(output_dir, exist_ok=True)
    for language in ARCHIVES:
        entry: dict[str, Any] = {"remote_metadata": check_remote_metadata(language)}
        if download:
            archive_path = download_archive(language, output_dir)
            entry["downloaded_archive_bytes"] = os.path.getsize(archive_path)
            entry["archive_integrity"] = inspect_archive(archive_path, language, sample_audio_count)
            digest = hashlib.sha256()
            with open(archive_path, "rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(block)
            entry["archive_sha256"] = digest.hexdigest()
        report["languages"][language] = entry
    report["status"] = "passed" if download else "metadata_only"
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="./indicvoices-v1-valid", help="Private local output directory")
    parser.add_argument("--download", action="store_true", help="Download and inspect only the fixed v1 VALID objects")
    parser.add_argument("--sample-audio-per-archive", type=int, default=8, help="Sample WAVs per archive (1-32)")
    parser.add_argument("--max-total-bytes", type=int, default=1_000_000_000, help="Maximum compressed bytes allowed")
    parser.add_argument("--report", default="indicvoices_v1_valid_preflight.json", help="Aggregate report path")
    args = parser.parse_args()
    if not 1 <= args.sample_audio_per_archive <= 32:
        parser.error("--sample-audio-per-archive must be between 1 and 32")
    try:
        report = run_preflight(
            args.output_dir, args.download, args.sample_audio_per_archive, args.max_total_bytes
        )
        report_path = os.path.abspath(args.report)
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        print(f"Aggregate report written to: {report_path}")
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "failed",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "test_split_accessed": False,
        }, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
