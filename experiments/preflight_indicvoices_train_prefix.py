#!/usr/bin/env python3
"""Bounded IndicVoices v1 TRAIN-prefix preflight with v1 VALID leakage checks.

Reads at most a fixed HTTP byte range from each official v1 TRAIN archive,
checks the complete matching v1 VALID archive, and emits aggregate results only.
Raw audio, transcripts, recording names, speaker IDs and HMAC values stay local
to the ephemeral process and are never written to the report.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import hmac
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
import urllib.error
import urllib.request
from typing import Any

BASE_URL = "https://iv-release.objectstore.e2enetworks.net/dmu_release/"
LANGUAGES = {
    "assamese": {
        "train": {"filename": "v1_Assamese_train.tgz", "size_bytes": 27289113135,
                  "etag": "f78527efd8a927026d0b72214f34305f-1627", "last_modified": "2025-07-10T15:51:05.670Z"},
        "valid": {"filename": "v1_Assamese_valid.tgz", "size_bytes": 284367413,
                  "etag": "cce110f3855ac3e07996e9101c3de460-17", "last_modified": "2025-07-10T15:13:22.751Z"},
    },
    "bengali": {
        "train": {"filename": "v1_Bengali_train.tgz", "size_bytes": 21758924392,
                  "etag": "74adb1f6b191a332f3aea144c385ba6d-1297", "last_modified": "2025-07-10T15:44:52.277Z"},
        "valid": {"filename": "v1_Bengali_valid.tgz", "size_bytes": 191076850,
                  "etag": "403c961cf7229089019156df1faa44c2-12", "last_modified": "2025-07-10T15:13:07.875Z"},
    },
    "hindi": {
        "train": {"filename": "v1_Hindi_train.tgz", "size_bytes": 14322746939,
                  "etag": "59a22bd11d8361717e1d879bf29eaecb-854", "last_modified": "2025-07-10T15:39:47.724Z"},
        "valid": {"filename": "v1_Hindi_valid.tgz", "size_bytes": 207161909,
                  "etag": "d8a1ad1b95dbc802ba8e74b7fae70c57-13", "last_modified": "2025-07-10T15:13:03.935Z"},
    },
    "odia": {
        "train": {"filename": "v1_Odia_train.tgz", "size_bytes": 20351920609,
                  "etag": "9f6f58074b45d3ae5fbd3a3e12ade3c2-1214", "last_modified": "2025-07-10T15:49:15.645Z"},
        "valid": {"filename": "v1_Odia_valid.tgz", "size_bytes": 245810708,
                  "etag": "a2fe8cc528c36fd2a177989294353500-15", "last_modified": "2025-07-10T15:13:12.087Z"},
    },
}
MAX_ANNOTATION_BYTES = 8 * 1024 * 1024
MAX_WAV_SAMPLE_BYTES = 256 * 1024 * 1024
USER_AGENT = "SOVEREIGN-IndicVoices-train-prefix-preflight/1.0"


class PreflightError(RuntimeError):
    pass


def normalize_etag(value: str | None) -> str | None:
    return value.strip().strip('"') if value else None


def safe_member_name(name: str) -> str:
    if "\\" in name:
        raise PreflightError("archive path uses backslash separators")
    path = PurePosixPath(name)
    parts = tuple(part for part in path.parts if part not in ("", "."))
    if path.is_absolute() or not parts or any(part == ".." for part in parts):
        raise PreflightError("archive contains absolute or parent-traversal path")
    return "/".join(parts)


def verify_headers(headers: Any, status: int, spec: dict[str, Any], *, range_end: int | None = None) -> dict[str, Any]:
    if status not in (200, 206):
        raise PreflightError(f"unexpected HTTP status {status}")
    if normalize_etag(headers.get("ETag")) != spec["etag"]:
        raise PreflightError("ETag differs from pinned official listing")
    modified = headers.get("Last-Modified")
    if not modified:
        raise PreflightError("Last-Modified header missing")
    actual = parsedate_to_datetime(modified).astimezone(timezone.utc).replace(microsecond=0)
    expected = datetime.fromisoformat(spec["last_modified"].replace("Z", "+00:00")).astimezone(timezone.utc).replace(microsecond=0)
    if actual != expected:
        raise PreflightError("Last-Modified differs from pinned official listing")
    if range_end is None:
        if int(headers.get("Content-Length", "-1")) != int(spec["size_bytes"]):
            raise PreflightError("Content-Length differs from pinned official listing")
    elif status == 206:
        expected_range = f"bytes 0-{range_end}/{spec['size_bytes']}"
        if headers.get("Content-Range") != expected_range:
            raise PreflightError("Content-Range differs from requested bounded prefix")
        if int(headers.get("Content-Length", "-1")) != range_end + 1:
            raise PreflightError("range Content-Length differs from requested prefix")
    else:
        # Some compatible object stores ignore Range. We still cap reads locally.
        if int(headers.get("Content-Length", "-1")) != int(spec["size_bytes"]):
            raise PreflightError("full-response Content-Length differs from pinned listing")
    return {
        "http_status": status,
        "content_length_header": int(headers.get("Content-Length", "-1")),
        "etag": spec["etag"],
        "last_modified": modified,
        "metadata_matches_pinned_listing": True,
        "range_supported": status == 206,
    }


def check_head(language: str, split: str) -> dict[str, Any]:
    spec = LANGUAGES[language][split]
    request = urllib.request.Request(
        BASE_URL + spec["filename"], method="HEAD", headers={"User-Agent": USER_AGENT}
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return verify_headers(response.headers, response.status, spec)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise PreflightError(f"{language} {split} HEAD failed: {type(exc).__name__}") from exc


class BoundedReader:
    """Read no more than max_bytes from an HTTP response and hash received bytes."""
    def __init__(self, response: Any, max_bytes: int):
        self.response = response
        self.remaining = max_bytes
        self.bytes_read = 0
        self.digest = hashlib.sha256()

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self.remaining <= 0:
            return b""
        if size is None or size < 0 or size > self.remaining:
            size = self.remaining
        block = self.response.read(size)
        self.remaining -= len(block)
        self.bytes_read += len(block)
        self.digest.update(block)
        return block


def parse_annotation(raw: bytes, language: str) -> dict[str, Any]:
    if len(raw) > MAX_ANNOTATION_BYTES:
        raise PreflightError("oversized annotation JSON")
    try:
        annotation = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreflightError("invalid annotation JSON") from exc
    if not isinstance(annotation, dict):
        raise PreflightError("annotation root is not an object")
    speaker = str(annotation.get("speaker_id", "")).strip()
    if not speaker:
        raise PreflightError("annotation speaker_id missing")
    verbatim, normalized = annotation.get("verbatim"), annotation.get("normalized")
    if not isinstance(verbatim, list) or not isinstance(normalized, list) or not verbatim or len(verbatim) != len(normalized):
        raise PreflightError("annotation verbatim/normalized arrays missing or mismatched")
    max_end = 0.0
    usable = 0
    for index, (vrow, nrow) in enumerate(zip(verbatim, normalized)):
        if not isinstance(vrow, dict) or not isinstance(nrow, dict):
            raise PreflightError(f"annotation segment structure invalid at {index}")
        try:
            start, end = float(vrow["start"]), float(vrow["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PreflightError("annotation segment timing invalid") from exc
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise PreflightError("annotation segment timing invalid")
        if not isinstance(vrow.get("text"), str) or not isinstance(nrow.get("text"), str):
            raise PreflightError("annotation text field missing")
        usable += int(bool(vrow["text"].strip()) and bool(nrow["text"].strip()))
        max_end = max(max_end, end)
    return {
        "speaker_id": speaker,
        "segment_count": len(verbatim),
        "usable_segments": usable,
        "max_segment_end_seconds": max_end,
    }


def inspect_valid_archive(path: str, language: str, hmac_key: bytes) -> tuple[dict[str, Any], set[str], set[str]]:
    json_records: dict[str, dict[str, Any]] = {}
    wav_hashes: set[str] = set()
    wav_stems: set[str] = set()
    speakers: set[str] = set()
    segments = usable = members = 0
    with tarfile.open(path, mode="r|gz") as archive:
        for member in archive:
            name = safe_member_name(member.name)
            if member.isdir():
                continue
            if not member.isfile():
                raise PreflightError(f"{language} VALID non-regular tar member")
            members += 1
            suffix = PurePosixPath(name).suffix.lower()
            stream = archive.extractfile(member)
            if stream is None:
                raise PreflightError(f"{language} VALID member unreadable")
            if suffix == ".json":
                raw = stream.read(MAX_ANNOTATION_BYTES + 1)
                if len(raw) != member.size:
                    raise PreflightError(f"{language} VALID annotation byte count mismatch")
                row = parse_annotation(raw, language)
                stem = name[:-5]
                if stem in json_records:
                    raise PreflightError(f"{language} VALID duplicate annotation path")
                json_records[stem] = row
                speakers.add(hmac.new(hmac_key, row["speaker_id"].encode(), hashlib.sha256).hexdigest())
                segments += row["segment_count"]
                usable += row["usable_segments"]
            elif suffix == ".wav":
                stem = name[:-4]
                if stem in wav_stems:
                    raise PreflightError(f"{language} VALID duplicate WAV path")
                wav_stems.add(stem)
                digest = hashlib.sha256()
                read = 0
                while True:
                    block = stream.read(1024 * 1024)
                    if not block:
                        break
                    read += len(block)
                    digest.update(block)
                if read != member.size:
                    raise PreflightError(f"{language} VALID WAV byte count mismatch")
                wav_hashes.add(digest.hexdigest())
            else:
                raise PreflightError(f"{language} VALID unexpected archive member extension")
    missing_wav = set(json_records) - wav_stems
    missing_json = wav_stems - set(json_records)
    if missing_wav or missing_json:
        raise PreflightError(f"{language} VALID WAV/JSON pairing mismatch")
    report = {
        "valid_recording_count": len(json_records),
        "valid_unique_speaker_count": len(speakers),
        "valid_segment_count": segments,
        "valid_nonempty_transcript_segment_count": usable,
        "valid_wav_hash_count": len(wav_hashes),
        "valid_archive_member_count": members,
    }
    return report, speakers, wav_hashes


def inspect_train_prefix(language: str, prefix_bytes: int, target_speakers: int,
                         sample_wavs: int, hmac_key: bytes) -> tuple[dict[str, Any], set[str], set[str]]:
    spec = LANGUAGES[language]["train"]
    check_head(language, "train")
    range_end = prefix_bytes - 1
    request = urllib.request.Request(
        BASE_URL + spec["filename"],
        headers={"User-Agent": USER_AGENT, "Range": f"bytes=0-{range_end}"},
    )
    json_records: dict[str, dict[str, Any]] = {}
    wav_records: dict[str, dict[str, Any]] = {}
    seen_speakers: set[str] = set()
    selected_speakers: set[str] = set()
    selected_hashes: set[str] = set()
    sample_paths: list[tuple[str, float]] = []
    prefix_reader = None
    prefix_complete = False
    prefix_truncated = False
    member_count = 0
    wav_seen_count = 0
    max_recordings_scanned = target_speakers * 32 + 128
    scanned_pair_count = 0
    segment_count = usable_count = 0

    with tempfile.TemporaryDirectory(prefix=f"indicvoices-{language}-train-") as sample_dir:
        try:
            response = urllib.request.urlopen(request, timeout=60)
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise PreflightError(f"{language} TRAIN range GET failed: {type(exc).__name__}") from exc
        with response:
            response_meta = verify_headers(response.headers, response.status, spec, range_end=range_end)
            prefix_reader = BoundedReader(response, prefix_bytes)
            try:
                with tarfile.open(fileobj=prefix_reader, mode="r|gz", bufsize=1024 * 1024) as archive:
                    for member in archive:
                        name = safe_member_name(member.name)
                        if member.isdir():
                            continue
                        if not member.isfile():
                            raise PreflightError(f"{language} TRAIN non-regular tar member")
                        member_count += 1
                        suffix = PurePosixPath(name).suffix.lower()
                        stream = archive.extractfile(member)
                        if stream is None:
                            raise PreflightError(f"{language} TRAIN member unreadable")
                        if suffix == ".json":
                            raw = stream.read(MAX_ANNOTATION_BYTES + 1)
                            if len(raw) != member.size:
                                prefix_truncated = True
                                break
                            row = parse_annotation(raw, language)
                            stem = name[:-5]
                            json_records[stem] = row
                        elif suffix == ".wav":
                            wav_seen_count += 1
                            stem = name[:-4]
                            digest = hashlib.sha256()
                            sample_path = None
                            should_sample_audio = wav_seen_count <= sample_wavs + 16
                            if should_sample_audio and member.size <= MAX_WAV_SAMPLE_BYTES:
                                sample_path = os.path.join(sample_dir, f"sample-{member_count:06d}.wav")
                            opened = open(sample_path, "wb") if sample_path else None
                            read = 0
                            try:
                                while True:
                                    block = stream.read(1024 * 1024)
                                    if not block:
                                        break
                                    read += len(block)
                                    digest.update(block)
                                    if opened:
                                        opened.write(block)
                            except (tarfile.ReadError, EOFError, OSError):
                                prefix_truncated = True
                                break
                            finally:
                                if opened:
                                    opened.close()
                            if read != member.size:
                                if sample_path and os.path.exists(sample_path):
                                    os.remove(sample_path)
                                prefix_truncated = True
                                break
                            wav_records[stem] = {"sha256": digest.hexdigest(), "sample_path": sample_path}
                        else:
                            raise PreflightError(f"{language} TRAIN unexpected archive member extension")

                        for stem in tuple(set(json_records) & set(wav_records)):
                            row = json_records[stem]
                            speaker_hmac = hmac.new(hmac_key, row["speaker_id"].encode(), hashlib.sha256).hexdigest()
                            scanned_pair_count += 1
                            segment_count += row["segment_count"]
                            usable_count += row["usable_segments"]
                            seen_speakers.add(speaker_hmac)
                            wav = wav_records[stem]
                            if speaker_hmac not in selected_speakers:
                                selected_speakers.add(speaker_hmac)
                                selected_hashes.add(wav["sha256"])
                                if wav["sample_path"] and len(sample_paths) < sample_wavs:
                                    sample_paths.append((wav["sample_path"], row["max_segment_end_seconds"]))
                            # Release paired row and audio metadata once consumed.
                            del json_records[stem]
                            del wav_records[stem]
                            if len(selected_speakers) >= target_speakers or scanned_pair_count >= max_recordings_scanned:
                                prefix_complete = len(selected_speakers) >= target_speakers
                                raise StopIteration
            except StopIteration:
                pass
            except (tarfile.ReadError, EOFError, OSError):
                prefix_truncated = True

            bytes_read = prefix_reader.bytes_read
            prefix_hash = prefix_reader.digest.hexdigest()

        # Decode no more than the selected speaker sample count; only aggregate values leave process.
        decode_ok = 0
        decode_fail = 0
        alignment_overruns = 0
        try:
            import soundfile as sf
            import numpy as np
        except ImportError as exc:
            raise PreflightError("soundfile and numpy are required") from exc
        for wav_path, max_segment_end in sample_paths:
            try:
                info = sf.info(wav_path)
                frames = min(int(info.samplerate), int(info.frames))
                data, rate = sf.read(wav_path, frames=frames, dtype="float32", always_2d=True)
                if len(data) == 0 or rate != info.samplerate or not np.isfinite(data).all():
                    raise PreflightError("sample WAV decode invalid")
                decode_ok += 1
                duration = info.frames / info.samplerate
                if max_segment_end > duration + max(0.05, 0.01 * duration):
                    alignment_overruns += 1
            except Exception:
                decode_fail += 1

    summary = {
        "train_prefix_compressed_bytes_read": bytes_read,
        "train_prefix_limit_bytes": prefix_bytes,
        "train_prefix_sha256": prefix_hash,
        "train_prefix_range_supported": response_meta["range_supported"],
        "train_prefix_http_status": response_meta["http_status"],
        "train_archive_compressed_bytes_total": int(spec["size_bytes"]),
        "train_archive_member_count_scanned": member_count,
        "train_complete_wav_json_pairs_scanned": scanned_pair_count,
        "train_unique_speaker_count_in_pairs_scanned": len(seen_speakers),
        "train_speaker_balanced_sample_count": len(selected_speakers),
        "train_annotation_segment_count_in_pairs_scanned": segment_count,
        "train_nonempty_transcript_segment_count_in_pairs_scanned": usable_count,
        "train_sample_wav_decode_ok": decode_ok,
        "train_sample_wav_decode_fail": decode_fail,
        "train_sample_annotation_alignment_overrun_count": alignment_overruns,
        "train_prefix_limit_reached_before_target": not prefix_complete,
        "train_target_unique_speakers": target_speakers,
        "train_prefix_truncated_at_boundary": prefix_truncated,
    }
    return summary, selected_speakers, selected_hashes


def run(prefix_mib: int, target_speakers: int, sample_wavs: int) -> dict[str, Any]:
    if not 8 <= prefix_mib <= 256:
        raise PreflightError("prefix_mib must be between 8 and 256")
    if not 4 <= target_speakers <= 256:
        raise PreflightError("target_speakers must be between 4 and 256")
    if not 0 <= sample_wavs <= 16:
        raise PreflightError("sample_wavs must be between 0 and 16")
    hmac_key = os.urandom(32)
    result: dict[str, Any] = {
        "dataset": "ai4bharat/IndicVoices",
        "source_route": "official publisher-linked E2E Networks object store",
        "scope": "v1 TRAIN bounded byte-prefix sample compared against complete v1 VALID metadata/audio inventory",
        "prefix_limit_bytes_per_language": prefix_mib * 1024 * 1024,
        "max_total_train_prefix_bytes": 4 * prefix_mib * 1024 * 1024,
        "train_split_accessed": True,
        "valid_split_accessed": True,
        "publisher_test_split_accessed": False,
        "raw_identifiers_transcripts_recording_names_or_audio_emitted": False,
        "languages": {},
    }
    with tempfile.TemporaryDirectory(prefix="sovereign-indicvoices-train-valid-") as work:
        import importlib.util
        script = Path(__file__).with_name("preflight_indicvoices_raw_archives.py")
        spec = importlib.util.spec_from_file_location("valid_archive_module", script)
        module = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(module)
        for language in LANGUAGES:
            entry: dict[str, Any] = {}
            # Re-download only the four v1 VALID archives, never publisher TEST.
            try:
                valid_meta = check_head(language, "valid")
                valid_path = module.download_archive(language, work)
                valid_summary, valid_speakers, valid_hashes = inspect_valid_archive(valid_path, language, hmac_key)
                os.remove(valid_path)
                train_summary, train_speakers, train_hashes = inspect_train_prefix(
                    language, prefix_mib * 1024 * 1024, target_speakers, sample_wavs, hmac_key
                )
                entry["valid"] = {**valid_meta, **valid_summary}
                entry["train"] = train_summary
                entry["speaker_hmac_overlap_count"] = len(valid_speakers & train_speakers)
                entry["exact_wav_hash_overlap_count"] = len(valid_hashes & train_hashes)
                entry["sample_disjointness_status"] = (
                    "no_overlap_in_bounded_sample"
                    if entry["speaker_hmac_overlap_count"] == 0 and entry["exact_wav_hash_overlap_count"] == 0
                    else "overlap_detected_in_bounded_sample"
                )
                entry["status"] = "passed"
            except Exception as exc:
                entry["status"] = "failed"
                entry["error_type"] = type(exc).__name__
                entry["failure_category"] = str(exc).split(":")[0][:100]
            result["languages"][language] = entry
    result["status"] = (
        "passed" if all(x.get("status") == "passed" for x in result["languages"].values())
        else "partial_failure"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix-mib", type=int, default=64)
    parser.add_argument("--target-speakers", type=int, default=32)
    parser.add_argument("--sample-wavs", type=int, default=8)
    parser.add_argument("--report", default="indicvoices_v1_train_prefix_preflight.json")
    args = parser.parse_args()
    try:
        report = run(args.prefix_mib, args.target_speakers, args.sample_wavs)
        path = os.path.abspath(args.report)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
        public_summary = {
            "status": report["status"],
            "languages": {
                language: {
                    "status": values.get("status"),
                    "train_speaker_sample_count": values.get("train", {}).get("train_speaker_balanced_sample_count"),
                    "speaker_overlap_count": values.get("speaker_hmac_overlap_count"),
                    "exact_wav_hash_overlap_count": values.get("exact_wav_hash_overlap_count"),
                }
                for language, values in report["languages"].items()
            },
            "publisher_test_split_accessed": False,
            "raw_identifiers_transcripts_recording_names_or_audio_emitted": False,
        }
        print(json.dumps(public_summary, sort_keys=True))
        print(f"Aggregate report written to: {path}")
        return 0 if report["status"] == "passed" else 1
    except Exception as exc:
        print(json.dumps({
            "status": "failed",
            "error_type": type(exc).__name__,
            "failure_category": str(exc).split(":")[0][:100],
            "publisher_test_split_accessed": False,
            "raw_identifiers_transcripts_recording_names_or_audio_emitted": False,
        }, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
