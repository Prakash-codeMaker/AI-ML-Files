#!/usr/bin/env python3
"""Create a bounded, private clip-level sample from official IndicVoices v1 TRAIN.

The tool uses HTTP byte ranges and never requests publisher VALID or TEST. It
keeps only a keyed sample of whole speakers from each scanned TRAIN prefix,
extracts normalized human-gold segments into individual PCM WAV clips, and
writes a local-only JSONL source manifest plus an aggregate-only report.

Raw speaker IDs, transcripts and local audio paths are written to the private
sample directory. Do not upload that directory, the HMAC key or row-level data
to GitHub, CI artifacts or public storage.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import math
import os
from email.utils import parsedate_to_datetime
from pathlib import Path, PurePosixPath
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
import wave
from datetime import datetime, timezone
from typing import Any, BinaryIO

try:
    from audit_indic_speech_manifest import LANGUAGES as TARGET_LANGUAGES
    from audit_indic_speech_manifest import load_hmac_key, speaker_token
except ImportError:  # pragma: no cover - supports package-style invocation
    from experiments.audit_indic_speech_manifest import LANGUAGES as TARGET_LANGUAGES
    from experiments.audit_indic_speech_manifest import load_hmac_key, speaker_token

BASE_URL = "https://iv-release.objectstore.e2enetworks.net/dmu_release/"
DATASET_ID = "ai4bharat_indicvoices_v1"
DATASET_CARD = "https://huggingface.co/datasets/ai4bharat/IndicVoices"
PUBLISHER = "AI4Bharat"
LICENSE_ID = "CC-BY-4.0"
LICENSE_SOURCE = DATASET_CARD
REVISION_SCHEME = "source-object-manifest-sha1"
USER_AGENT = "SOVEREIGN-IndicVoices-private-train-sample/1.0"
MAX_ANNOTATION_BYTES = 8 * 1024 * 1024
MAX_SOURCE_WAV_BYTES = 256 * 1024 * 1024
MAX_PENDING_MEMBERS = 256
MAX_TAR_MEMBERS = 200_000
MAX_UNCOMPRESSED_BYTES_PER_LANGUAGE = 8 * 1024**3
MAX_SEGMENT_SECONDS = 3600.0
MAX_CLIP_SECONDS = 60.0
MAX_SEGMENTS_PER_LANGUAGE = 10_000

# Pinned official v1 TRAIN object metadata already checked by the 30 Dec 2026
# bounded-prefix run. A metadata change is a hard stop requiring review.
ARCHIVES: dict[str, dict[str, Any]] = {
    "assamese": {
        "filename": "v1_Assamese_train.tgz", "size_bytes": 27289113135,
        "etag": "f78527efd8a927026d0b72214f34305f-1627", "last_modified": "2025-07-10T15:51:05.670Z",
    },
    "bengali": {
        "filename": "v1_Bengali_train.tgz", "size_bytes": 21758924392,
        "etag": "74adb1f6b191a332f3aea144c385ba6d-1297", "last_modified": "2025-07-10T15:44:52.277Z",
    },
    "hindi": {
        "filename": "v1_Hindi_train.tgz", "size_bytes": 14322746939,
        "etag": "59a22bd11d8361717e1d879bf29eaecb-854", "last_modified": "2025-07-10T15:39:47.724Z",
    },
    "odia": {
        "filename": "v1_Odia_train.tgz", "size_bytes": 20351920609,
        "etag": "9f6f58074b45d3ae5fbd3a3e12ade3c2-1214", "last_modified": "2025-07-10T15:49:15.645Z",
    },
}


class SampleError(RuntimeError):
    """Raised when a source, archive, annotation or local write is unsafe."""


class PrefixBoundary(RuntimeError):
    """An individual tar member was cut by the configured byte-prefix limit."""


class BoundedReader:
    """A streaming reader that never consumes more than max_bytes from response."""
    def __init__(self, response: BinaryIO, max_bytes: int):
        self.response = response
        self.remaining = max_bytes
        self.limit = max_bytes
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


def normalize_etag(value: str | None) -> str | None:
    return value.strip().strip('"') if value else None


def verify_headers(headers: Any, status: int, spec: dict[str, Any], prefix_bytes: int | None = None) -> None:
    if status not in (200, 206):
        raise SampleError(f"unexpected HTTP status {status}")
    if normalize_etag(headers.get("ETag")) != spec["etag"]:
        raise SampleError("source ETag changed from the pinned official object listing")
    modified = headers.get("Last-Modified")
    if not modified:
        raise SampleError("source Last-Modified header missing")
    try:
        actual = parsedate_to_datetime(modified).astimezone(timezone.utc).replace(microsecond=0)
        expected = datetime.fromisoformat(spec["last_modified"].replace("Z", "+00:00")).astimezone(timezone.utc).replace(microsecond=0)
    except (TypeError, ValueError) as exc:
        raise SampleError("source Last-Modified header is invalid") from exc
    if actual != expected:
        raise SampleError("source Last-Modified changed from the pinned official object listing")
    if status == 206:
        if prefix_bytes is None or prefix_bytes <= 0:
            raise SampleError("a positive byte cap is required for a partial response")
        expected_range = f"bytes 0-{prefix_bytes - 1}/{spec['size_bytes']}"
        if headers.get("Content-Range") != expected_range:
            raise SampleError("server returned an unexpected Content-Range for the bounded prefix")
        if int(headers.get("Content-Length", "-1")) != prefix_bytes:
            raise SampleError("range Content-Length differs from the requested byte cap")
    elif int(headers.get("Content-Length", "-1")) != int(spec["size_bytes"]):
        raise SampleError("server ignored Range but full object Content-Length did not match the pinned listing")


def check_head(language: str, timeout: int = 30) -> dict[str, Any]:
    spec = ARCHIVES[language]
    request = urllib.request.Request(BASE_URL + spec["filename"], method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise SampleError(f"{language}: unexpected HEAD status {response.status}")
            verify_headers(response.headers, response.status, spec)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        if isinstance(exc, SampleError):
            raise
        raise SampleError(f"{language}: official TRAIN metadata check failed ({type(exc).__name__})") from exc
    return {"filename": spec["filename"], "size_bytes": spec["size_bytes"], "etag": spec["etag"], "last_modified": spec["last_modified"]}


def safe_member_name(name: str) -> str:
    if "\\" in name:
        raise SampleError("archive member uses backslash path separators")
    path = PurePosixPath(name)
    parts = tuple(part for part in path.parts if part not in ("", "."))
    if path.is_absolute() or not parts or any(part == ".." for part in parts):
        raise SampleError("archive member path is absolute or contains parent traversal")
    return "/".join(parts)


def parse_annotation(raw: bytes) -> dict[str, Any]:
    if len(raw) > MAX_ANNOTATION_BYTES:
        raise SampleError("annotation JSON exceeds the size safety cap")
    try:
        annotation = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SampleError("annotation JSON is not valid UTF-8 JSON") from exc
    if not isinstance(annotation, dict):
        raise SampleError("annotation root must be an object")
    speaker_id = str(annotation.get("speaker_id", "")).strip()
    verbatim, normalized = annotation.get("verbatim"), annotation.get("normalized")
    if not speaker_id or not isinstance(verbatim, list) or not isinstance(normalized, list):
        raise SampleError("annotation requires speaker_id and verbatim/normalized arrays")
    if not verbatim or len(verbatim) != len(normalized):
        raise SampleError("annotation segment arrays must be non-empty and have identical lengths")
    segments: list[dict[str, Any]] = []
    skipped_invalid_timing = 0
    skipped_invalid_transcript = 0
    for index, (vrow, nrow) in enumerate(zip(verbatim, normalized)):
        if not isinstance(vrow, dict) or not isinstance(nrow, dict):
            raise SampleError(f"annotation segment {index} must be an object")
        try:
            start, end = float(vrow["start"]), float(vrow["end"])
        except (KeyError, TypeError, ValueError, OverflowError):
            skipped_invalid_timing += 1
            continue
        if (not math.isfinite(start) or not math.isfinite(end) or start < 0
                or end - start < 0.05 or end - start > MAX_SEGMENT_SECONDS):
            skipped_invalid_timing += 1
            continue
        text = nrow.get("text")
        if not isinstance(text, str) or not text.strip():
            skipped_invalid_transcript += 1
            continue
        segments.append({"start": start, "end": end, "text": text.strip()})
    return {
        "speaker_id": speaker_id,
        "segments": segments,
        "skipped_invalid_timing_segments": skipped_invalid_timing,
        "skipped_invalid_transcript_segments": skipped_invalid_transcript,
    }


def source_revision() -> str:
    material = {
        "dataset_id": DATASET_ID,
        "release": "v1",
        "publisher": PUBLISHER,
        "archives": {lang: ARCHIVES[lang] for lang in sorted(ARCHIVES)},
    }
    payload = json.dumps(material, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()


def candidate_score(key: bytes, language: str, token: str) -> str:
    message = f"SOVEREIGN-INDICVOICES-PREFIX-SAMPLE-v1\0{language}\0{token}".encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def copy_member_to_temp(stream: BinaryIO, member_size: int, scratch: Path) -> Path:
    if member_size <= 0 or member_size > MAX_SOURCE_WAV_BYTES:
        raise SampleError("source WAV member size is outside the accepted safety range")
    fd, name = tempfile.mkstemp(prefix="pending-", suffix=".wav", dir=scratch)
    path = Path(name)
    try:
        with os.fdopen(fd, "wb") as out:
            remaining = member_size
            while remaining:
                block = stream.read(min(1024 * 1024, remaining))
                if not block:
                    raise PrefixBoundary("bounded prefix ended inside a WAV member")
                out.write(block)
                remaining -= len(block)
        return path
    except Exception:
        path.unlink(missing_ok=True)
        raise


def crop_pcm_wav(source_path: Path, destination_path: Path, start: float, end: float) -> tuple[float, int]:
    """Write exact PCM frame crop; never auto-trim a segment that overruns its WAV."""
    try:
        with wave.open(str(source_path), "rb") as source:
            if source.getcomptype() != "NONE":
                raise SampleError("only uncompressed PCM WAV recordings are accepted for clip extraction")
            params = source.getparams()
            rate, frames = params.framerate, params.nframes
            if rate <= 0 or frames <= 0 or params.nchannels <= 0 or params.sampwidth not in (1, 2, 3, 4):
                raise SampleError("source WAV has unsupported or invalid PCM metadata")
            start_frame = int(math.floor(start * rate))
            end_frame = int(math.ceil(end * rate))
            if start_frame < 0 or end_frame <= start_frame or end_frame > frames:
                raise SampleError("segment boundary exceeds source WAV; no silent trimming was applied")
            source.setpos(start_frame)
            payload = source.readframes(end_frame - start_frame)
            expected_bytes = (end_frame - start_frame) * params.nchannels * params.sampwidth
            if len(payload) != expected_bytes:
                raise SampleError("source WAV returned an incomplete PCM frame crop")
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(destination_path), "wb") as target:
            target.setparams(params._replace(nframes=0, comptype="NONE", compname="not compressed"))
            target.writeframes(payload)
        actual_duration = (end_frame - start_frame) / rate
        return actual_duration, rate
    except (wave.Error, EOFError, OSError) as exc:
        raise SampleError(f"source WAV could not be decoded as PCM: {type(exc).__name__}") from exc


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stream_archive(language: str, response: BinaryIO, status: int, headers: Any,
                   prefix_bytes: int, *, key: bytes, stage_root: Path,
                   target_speakers: int, max_recordings_per_speaker: int,
                   max_segments_per_language: int, output_budget: dict[str, int]) -> dict[str, Any]:
    spec = ARCHIVES[language]
    verify_headers(headers, status, spec, prefix_bytes)
    reader = BoundedReader(response, prefix_bytes)
    scratch = stage_root / ".scratch" / language
    scratch.mkdir(parents=True, exist_ok=True)

    pending_json: dict[str, dict[str, Any]] = {}
    pending_wav: dict[str, Path] = {}
    candidates: dict[str, tuple[str, str]] = {}  # speaker token -> (score, private speaker ID)
    speaker_rows: dict[str, list[dict[str, Any]]] = {}
    speaker_recordings: dict[str, set[str]] = {}
    member_names: set[tuple[str, str]] = set()
    segment_count = 0
    skipped_alignment = 0
    skipped_segment_cap = 0
    skipped_output_budget = 0
    skipped_too_long = 0
    skipped_invalid_timing = 0
    skipped_invalid_transcript = 0
    wav_decode_count = 0
    evicted_speakers = 0
    member_count = 0
    uncompressed_bytes = 0
    prefix_error = False
    unpaired_at_end = 0

    def process_pair(stem: str, annotation: dict[str, Any], wav_path: Path) -> None:
        nonlocal segment_count, skipped_alignment, skipped_segment_cap, skipped_output_budget, skipped_too_long, wav_decode_count, evicted_speakers
        speaker_id = annotation["speaker_id"]
        token = speaker_token(key, DATASET_ID, language, speaker_id, DATASET_ID)
        score = candidate_score(key, language, token)
        if token not in candidates:
            if len(candidates) >= target_speakers:
                worst_token = max(candidates, key=lambda item: candidates[item][0])
                if score >= candidates[worst_token][0]:
                    return
                # A better keyed rank replaces the current worst candidate.
                removed_rows = speaker_rows.pop(worst_token, [])
                for row in removed_rows:
                    (stage_root / row["audio_path"]).unlink(missing_ok=True)
                segment_count -= len(removed_rows)
                candidates.pop(worst_token, None)
                speaker_recordings.pop(worst_token, None)
                evicted_speakers += 1
            candidates[token] = (score, speaker_id)
            speaker_rows[token] = []
            speaker_recordings[token] = set()

        if stem in speaker_recordings[token] or len(speaker_recordings[token]) >= max_recordings_per_speaker:
            return
        speaker_recordings[token].add(stem)
        try:
            with wave.open(str(wav_path), "rb") as audio:
                frames, rate = audio.getnframes(), audio.getframerate()
                if rate <= 0 or frames <= 0:
                    raise SampleError("invalid WAV frame/rate metadata")
                duration = frames / rate
        except (wave.Error, EOFError, OSError) as exc:
            raise SampleError(f"{language}: selected source WAV failed metadata decode ({type(exc).__name__})") from exc
        wav_decode_count += 1
        recording_id = f"{language}/{stem}"
        for index, segment in enumerate(annotation["segments"]):
            if segment_count >= max_segments_per_language:
                skipped_segment_cap += 1
                continue
            if segment["end"] - segment["start"] > MAX_CLIP_SECONDS:
                skipped_too_long += 1
                continue
            if segment["end"] > duration:
                skipped_alignment += 1
                continue
            temp_clip = scratch / f"crop-{hashlib.sha256((stem + str(index)).encode()).hexdigest()}.wav"
            actual_duration, _ = crop_pcm_wav(wav_path, temp_clip, segment["start"], segment["end"])
            clip_bytes = temp_clip.stat().st_size
            if output_budget["used"] + clip_bytes > output_budget["limit"]:
                temp_clip.unlink(missing_ok=True)
                skipped_output_budget += 1
                continue
            digest = hash_file(temp_clip)
            relative = Path("audio") / language / f"{digest}.wav"
            target = stage_root / relative
            if target.exists():
                raise SampleError("duplicate clip audio hash encountered in the bounded sample")
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(temp_clip, target)
            output_budget["used"] += clip_bytes
            speaker_rows[token].append({
                "dataset_id": DATASET_ID,
                "dataset_revision": source_revision(),
                "dataset_revision_scheme": REVISION_SCHEME,
                "license": LICENSE_ID,
                "license_source": LICENSE_SOURCE,
                "language": language,
                "split": "train",
                "audio_path": relative.as_posix(),
                "audio_sha256": digest,
                "duration_seconds": round(actual_duration, 6),
                "transcript": segment["text"],
                "transcript_source": "gold",
                "speaker_id": speaker_id,
                "speaker_namespace": DATASET_ID,
                "recording_id": recording_id,
                "recording_namespace": DATASET_ID,
                "source_recording_path": stem,
            })
            segment_count += 1
        if not speaker_rows[token]:
            # Keep the recording candidate only if at least one usable segment survived.
            speaker_recordings[token].discard(stem)
            candidates.pop(token, None)
            speaker_rows.pop(token, None)
            speaker_recordings.pop(token, None)

    try:
        with tarfile.open(fileobj=reader, mode="r|gz", bufsize=1024 * 1024) as archive:
            for member in archive:
                member_count += 1
                if member_count > MAX_TAR_MEMBERS:
                    raise SampleError("archive member count exceeded the safety cap")
                name = safe_member_name(member.name)
                if member.isdir():
                    continue
                if not member.isfile():
                    raise SampleError("archive contains a non-regular file member")
                uncompressed_bytes += int(member.size)
                if uncompressed_bytes > MAX_UNCOMPRESSED_BYTES_PER_LANGUAGE:
                    raise SampleError("uncompressed archive prefix exceeded the 8 GiB safety cap")
                suffix = PurePosixPath(name).suffix.lower()
                if suffix not in {".wav", ".json"}:
                    raise SampleError(f"unexpected archive member extension: {suffix or '<none>'}")
                if suffix == ".wav" and (member.size <= 0 or member.size > MAX_SOURCE_WAV_BYTES):
                    raise SampleError("source WAV member size is outside the accepted 1-byte–256-MiB safety range")
                stem = name[:-len(suffix)]
                identity = (suffix, stem)
                if identity in member_names:
                    raise SampleError("duplicate archive member path")
                member_names.add(identity)
                stream = archive.extractfile(member)
                if stream is None:
                    raise SampleError("archive member could not be read")
                if suffix == ".json":
                    raw = stream.read(MAX_ANNOTATION_BYTES + 1)
                    if len(raw) != member.size:
                        if reader.bytes_read >= prefix_bytes:
                            prefix_error = True
                            break
                        raise SampleError("annotation member byte count mismatch")
                    annotation = parse_annotation(raw)
                    skipped_invalid_timing += annotation.pop("skipped_invalid_timing_segments", 0)
                    skipped_invalid_transcript += annotation.pop("skipped_invalid_transcript_segments", 0)
                    if stem in pending_json:
                        raise SampleError("duplicate annotation stem")
                    if stem in pending_wav:
                        wav_path = pending_wav.pop(stem)
                        process_pair(stem, annotation, wav_path)
                        wav_path.unlink(missing_ok=True)
                    else:
                        pending_json[stem] = annotation
                else:
                    known = pending_json.get(stem)
                    if known is None:
                        try:
                            wav_path = copy_member_to_temp(stream, member.size, scratch)
                        except PrefixBoundary:
                            if reader.bytes_read >= prefix_bytes:
                                prefix_error = True
                                break
                            raise SampleError("source WAV member ended before the configured prefix limit")
                        pending_wav[stem] = wav_path
                    else:
                        # We know the speaker before writing the recording to disk.
                        speaker_id = known["speaker_id"]
                        token = speaker_token(key, DATASET_ID, language, speaker_id, DATASET_ID)
                        score = candidate_score(key, language, token)
                        should_keep = token in candidates or len(candidates) < target_speakers
                        if not should_keep:
                            worst = max(candidates, key=lambda item: candidates[item][0])
                            should_keep = score < candidates[worst][0]
                        if should_keep:
                            try:
                                wav_path = copy_member_to_temp(stream, member.size, scratch)
                            except PrefixBoundary:
                                if reader.bytes_read >= prefix_bytes:
                                    prefix_error = True
                                    break
                                raise SampleError("source WAV member ended before the configured prefix limit")
                            process_pair(stem, pending_json.pop(stem), wav_path)
                            wav_path.unlink(missing_ok=True)
                        else:
                            # Drain but never persist an unselected source WAV.
                            remaining = member.size
                            while remaining:
                                block = stream.read(min(1024 * 1024, remaining))
                                if not block:
                                    if reader.bytes_read >= prefix_bytes:
                                        prefix_error = True
                                        break
                                    raise SampleError("truncated unselected WAV member")
                                remaining -= len(block)
                            if prefix_error:
                                break
                if len(pending_json) + len(pending_wav) > MAX_PENDING_MEMBERS:
                    raise SampleError("too many unmatched WAV/JSON members in the bounded archive prefix")
    except (tarfile.ReadError, EOFError, OSError) as exc:
        if reader.bytes_read >= prefix_bytes:
            prefix_error = True
        else:
            raise SampleError(f"{language}: archive stream failed before the byte cap ({type(exc).__name__})") from exc
    finally:
        # Any unpaired member at the byte boundary is not trusted or emitted.
        unpaired_at_end = len(pending_json) + len(pending_wav)
        for path in pending_wav.values():
            path.unlink(missing_ok=True)
        pending_wav.clear()
        pending_json.clear()

    if reader.bytes_read < prefix_bytes and unpaired_at_end:
        raise SampleError(f"{language}: complete archive ended with {unpaired_at_end} unpaired WAV/JSON members")

    rows: list[dict[str, Any]] = []
    for token in sorted(candidates, key=lambda item: candidates[item][0]):
        rows.extend(speaker_rows.get(token, []))
    selected_speaker_count = sum(1 for token in candidates if speaker_rows.get(token))
    return {
        "compressed_bytes_read": reader.bytes_read,
        "prefix_limit_bytes": prefix_bytes,
        "prefix_sha256": reader.digest.hexdigest(),
        "range_status": status,
        "range_supported": status == 206,
        "archive_compressed_bytes_total": int(spec["size_bytes"]),
        "archive_members_scanned": member_count,
        "uncompressed_member_bytes_scanned": uncompressed_bytes,
        "speaker_candidates_selected": len(candidates),
        "speakers_with_usable_clips": selected_speaker_count,
        "recordings_with_usable_clips": len({row["recording_id"] for row in rows}),
        "gold_segments_emitted": len(rows),
        "segments_skipped_alignment_overrun": skipped_alignment,
        "segments_skipped_invalid_timing": skipped_invalid_timing,
        "segments_skipped_invalid_transcript": skipped_invalid_transcript,
        "segments_skipped_language_cap": skipped_segment_cap,
        "segments_skipped_output_budget": skipped_output_budget,
        "segments_skipped_over_60_seconds": skipped_too_long,
        "selected_source_wavs_decoded": wav_decode_count,
        "keyed_speaker_candidates_evicted": evicted_speakers,
        "prefix_limit_reached": reader.bytes_read >= prefix_bytes,
        "prefix_truncated_at_boundary": bool(prefix_error),
        "unpaired_members_at_boundary": unpaired_at_end,
        "sampled_audio_output_bytes": sum((stage_root / row["audio_path"]).stat().st_size for rows in speaker_rows.values() for row in rows if (stage_root / row["audio_path"]).exists()),
        "target_speakers_per_language": target_speakers,
        "rows": rows,
    }


def parse_prefix_budget_overrides(raw: str | None) -> dict[str, int] | None:
    """Parse comma-separated language=MiB overrides without silently ignoring errors."""
    if raw is None or not raw.strip():
        return None
    result: dict[str, int] = {}
    for item in raw.split(","):
        if "=" not in item:
            raise SampleError("prefix budgets must use language=MiB entries")
        language_raw, value_raw = item.split("=", 1)
        language = language_raw.strip().lower()
        if language not in TARGET_LANGUAGES:
            raise SampleError(f"unsupported prefix-budget language: {language or '<empty>'}")
        if language in result:
            raise SampleError(f"duplicate prefix budget for {language}")
        try:
            value = int(value_raw.strip())
        except ValueError as exc:
            raise SampleError(f"prefix budget for {language} must be an integer MiB value") from exc
        result[language] = value
    if not result:
        raise SampleError("prefix budget override cannot be empty")
    return result


def resolve_prefix_budgets(languages: list[str], prefix_mib: int, max_total_mib: int,
                           overrides: dict[str, int] | None = None) -> tuple[dict[str, int], int]:
    """Resolve per-language caps and enforce the aggregate compressed-byte ceiling."""
    if not 8 <= prefix_mib <= 256:
        raise SampleError("prefix_mib must be between 8 and 256")
    if not 8 <= max_total_mib <= 6144:
        raise SampleError("max_total_mib must be between 8 and 6144 MiB")
    overrides = overrides or {}
    unknown = set(overrides) - set(languages)
    if unknown:
        raise SampleError("prefix overrides include languages not selected: " + ", ".join(sorted(unknown)))
    budgets = {language: int(overrides.get(language, prefix_mib)) for language in languages}
    invalid = {language: value for language, value in budgets.items() if not 8 <= value <= 6144}
    if invalid:
        raise SampleError("each language prefix must be between 8 and 6144 MiB")
    total = sum(budgets.values())
    if total > max_total_mib:
        raise SampleError(
            f"per-language prefixes request {total} MiB, exceeding max_total_mib={max_total_mib}"
        )
    return budgets, total


def prepare_sample(output_dir: Path, *, languages: list[str], prefix_mib: int,
                   max_total_mib: int, target_speakers: int,
                   max_recordings_per_speaker: int, max_segments_per_language: int,
                   max_output_mib: int, key: bytes, timeout: int = 60,
                   prefix_mib_by_language: dict[str, int] | None = None) -> dict[str, Any]:
    if not languages or len(set(languages)) != len(languages):
        raise SampleError("languages must be a non-empty unique list")
    if any(language not in TARGET_LANGUAGES for language in languages):
        raise SampleError("only Assamese, Bengali, Hindi and Odia are supported")
    prefix_budgets, total_requested = resolve_prefix_budgets(
        languages, prefix_mib, max_total_mib, prefix_mib_by_language
    )
    if not 2 <= target_speakers <= 256:
        raise SampleError("target_speakers must be between 2 and 256")
    if not 1 <= max_recordings_per_speaker <= 10:
        raise SampleError("max_recordings_per_speaker must be between 1 and 10")
    if not 1 <= max_segments_per_language <= MAX_SEGMENTS_PER_LANGUAGE:
        raise SampleError(
            f"max_segments_per_language must be between 1 and {MAX_SEGMENTS_PER_LANGUAGE}"
        )
    if not 64 <= max_output_mib <= 8192:
        raise SampleError("max_output_mib must be between 64 and 8192")
    output_dir = output_dir.expanduser()
    if output_dir.is_symlink() or output_dir.exists():
        raise SampleError("output directory already exists or is a symbolic link; choose a new private destination")
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    stage_root = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent))
    aggregate: dict[str, Any] = {
        "status": "running",
        "dataset": DATASET_ID,
        "publisher": PUBLISHER,
        "license": LICENSE_ID,
        "license_source": LICENSE_SOURCE,
        "dataset_revision": source_revision(),
        "dataset_revision_scheme": REVISION_SCHEME,
        "method": "HMAC-ranked whole-speaker sample from bounded official v1 TRAIN archive prefixes",
        "publisher_valid_accessed": False,
        "publisher_test_accessed": False,
        "training_started": False,
        "raw_speaker_ids_or_transcripts_in_aggregate_report": False,
        "hmac_key_written": False,
        "max_compressed_bytes_requested": total_requested * 1024 * 1024,
        "compressed_prefix_budget_mib_by_language": prefix_budgets,
        "max_clipped_audio_output_bytes": max_output_mib * 1024 * 1024,
        "languages": {},
    }
    try:
        all_rows: list[dict[str, Any]] = []
        output_budget = {"used": 0, "limit": max_output_mib * 1024 * 1024}
        for language in languages:
            spec = ARCHIVES[language]
            check_head(language, timeout=timeout)
            cap = prefix_budgets[language] * 1024 * 1024
            request = urllib.request.Request(
                BASE_URL + spec["filename"],
                headers={"User-Agent": USER_AGENT, "Range": f"bytes=0-{cap - 1}"},
            )
            try:
                response = urllib.request.urlopen(request, timeout=timeout)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise SampleError(f"{language}: bounded TRAIN range GET failed ({type(exc).__name__})") from exc
            with response:
                summary = stream_archive(
                    language, response, response.status, response.headers, cap,
                    key=key, stage_root=stage_root, target_speakers=target_speakers,
                    max_recordings_per_speaker=max_recordings_per_speaker,
                    max_segments_per_language=max_segments_per_language,
                    output_budget=output_budget,
                )
            rows = summary.pop("rows")
            all_rows.extend(rows)
            aggregate["languages"][language] = summary

        if not all_rows:
            raise SampleError("bounded sample produced no usable human-gold segments")
        # Verify the four-language manifest can be split: each language must have
        # at least two distinct speakers with at least one emitted gold clip.
        for language in languages:
            speakers = {row["speaker_id"] for row in all_rows if row["language"] == language}
            if len(speakers) < 2:
                raise SampleError(f"{language}: fewer than two usable speakers; cannot create TRAIN/DEV")
        manifest = stage_root / "source_train_manifest.jsonl"
        with manifest.open("w", encoding="utf-8") as handle:
            for row in all_rows:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        aggregate["status"] = "passed"
        aggregate["total_clip_rows"] = len(all_rows)
        aggregate["actual_clipped_audio_output_bytes"] = sum((stage_root / row["audio_path"]).stat().st_size for row in all_rows)
        aggregate["total_selected_speakers"] = len({(row["language"], row["speaker_id"]) for row in all_rows})
        aggregate["notice"] = "The manifest contains raw speaker IDs, transcripts and local paths. Keep the complete output directory private."
        shutil.rmtree(stage_root / ".scratch", ignore_errors=True)
        (stage_root / "sample_report.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(stage_root, output_dir)
        return aggregate
    except Exception:
        shutil.rmtree(stage_root, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New private local directory; must not already exist")
    parser.add_argument("--languages", default=",".join(TARGET_LANGUAGES), help="Comma-separated target languages")
    parser.add_argument("--prefix-mib-per-language", type=int, default=128,
                        help="Default compressed prefix cap per language when no override is given (8–256 MiB)")
    parser.add_argument("--prefix-mib-by-language", default=None,
                        help="Optional overrides, e.g. assamese=256,bengali=256,hindi=256,odia=5120 (8–6144 MiB each)")
    parser.add_argument("--max-total-mib", type=int, default=6144)
    parser.add_argument("--target-speakers-per-language", type=int, default=32)
    parser.add_argument("--max-recordings-per-speaker", type=int, default=2)
    parser.add_argument("--max-segments-per-language", type=int, default=1500)
    parser.add_argument("--max-output-mib", type=int, default=1024)
    parser.add_argument("--key-env", default="SOVEREIGN_SPEAKER_HMAC_KEY")
    parser.add_argument("--timeout", type=int, default=60)
    args = parser.parse_args()
    try:
        languages = [item.strip().lower() for item in args.languages.split(",") if item.strip()]
        prefix_overrides = parse_prefix_budget_overrides(args.prefix_mib_by_language)
        result = prepare_sample(
            args.output_dir, languages=languages,
            prefix_mib=args.prefix_mib_per_language,
            prefix_mib_by_language=prefix_overrides,
            max_total_mib=args.max_total_mib,
            target_speakers=args.target_speakers_per_language,
            max_recordings_per_speaker=args.max_recordings_per_speaker,
            max_segments_per_language=args.max_segments_per_language,
            max_output_mib=args.max_output_mib,
            key=load_hmac_key(args.key_env), timeout=args.timeout,
        )
    except (OSError, SampleError, ValueError) as exc:
        print(f"SAMPLE PREPARATION FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
