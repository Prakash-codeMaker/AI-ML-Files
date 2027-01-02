#!/usr/bin/env python3
"""Matched SOVEREIGN Edge vs Saaras V4 on public Vistaar Kathbath.

The multi-GB ZIP is read through bounded HTTP byte ranges and is never
downloaded in full. Only a deterministic balanced sample is materialized.
The report contains aggregate metrics and audio hashes only.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import math
import os
import re
import string
import tempfile
import time
import zipfile
from collections import OrderedDict
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly

from benchmark_indic_competitors import native_sovereign, edit_distance

ARCHIVE_URL = "https://indicwhisper.objectstore.e2enetworks.net/vistaar_benchmarks/kathbath.zip"
EXPECTED_ETAG = '"bab49044464c3d44b500ec4258894da7-207"'
ARCHIVE_MAX_BYTES = 5_000_000_000
# 256 KiB blocks avoid fetching ~1 MiB for every short selected WAV.
REMOTE_RANGE_BLOCK_BYTES = 256 * 1024
REMOTE_RANGE_CACHE_BLOCKS = 64
MAX_RANGE_FETCH_BYTES = 750_000_000
REMOTE_RANGE_METADATA_HEADROOM_BYTES = 16 * 1024 * 1024

LANGUAGES = {
    "bn": ("bengali", "bn", "bn-IN"),
    "gu": ("gujarati", "gu", "gu-IN"),
    "hi": ("hindi", "hi", "hi-IN"),
    "mr": ("marathi", "mr", "mr-IN"),
    "or": ("odia", "or", "od-IN"),
    "pa": ("punjabi", "pa", "pa-IN"),
}
SAMPLE_RATE = 16_000
SAARAS_PRICE_INR_PER_MINUTE_EX_GST = 0.49


class HttpRangeFile:
    """Seekable ZIP reader backed only by pinned HTTP Range requests."""

    def __init__(
        self,
        url: str,
        *,
        expected_etag: str,
        max_archive_bytes: int = ARCHIVE_MAX_BYTES,
        block_bytes: int = REMOTE_RANGE_BLOCK_BYTES,
        cache_blocks: int = REMOTE_RANGE_CACHE_BLOCKS,
    ) -> None:
        self.url = url
        self.block_bytes = int(block_bytes)
        self.max_cache = int(cache_blocks)
        self.cache: OrderedDict[int, bytes] = OrderedDict()
        self.position = 0
        self.closed = False
        self.requests = 0
        self.requested_bytes = 0
        self.session = requests.Session()
        self.session.headers.update({
            "Accept-Encoding": "identity",
            "User-Agent": "SOVEREIGN-Vistaar-Kathbath-Benchmark/1.0",
        })
        head = self.session.head(url, allow_redirects=True, timeout=(30, 60))
        head.raise_for_status()
        self.size = int(head.headers.get("Content-Length", "0"))
        self.etag = head.headers.get("ETag", "")
        ranges = head.headers.get("Accept-Ranges", "").lower()
        if self.size <= 0 or self.size > max_archive_bytes:
            raise RuntimeError(
                f"Vistaar archive size {self.size} is invalid or exceeds {max_archive_bytes} bytes"
            )
        if ranges != "bytes":
            raise RuntimeError("Vistaar object store no longer advertises byte-range support")
        if self.etag != expected_etag:
            raise RuntimeError(
                f"Vistaar archive ETag changed: expected {expected_etag}, received {self.etag}"
            )

    def readable(self) -> bool:
        return not self.closed

    def seekable(self) -> bool:
        return not self.closed

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = 0) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed range file")
        if whence == 0:
            new_position = offset
        elif whence == 1:
            new_position = self.position + offset
        elif whence == 2:
            new_position = self.size + offset
        else:
            raise ValueError("invalid whence")
        if new_position < 0:
            raise ValueError("negative seek position")
        self.position = min(int(new_position), self.size)
        return self.position

    def _get_block(self, block_index: int) -> bytes:
        if block_index in self.cache:
            self.cache.move_to_end(block_index)
            return self.cache[block_index]
        start = block_index * self.block_bytes
        end = min(self.size - 1, start + self.block_bytes - 1)
        response = self.session.get(
            self.url,
            headers={
                "Range": f"bytes={start}-{end}",
                "If-Match": self.etag,
                "Accept-Encoding": "identity",
            },
            allow_redirects=True,
            timeout=(30, 120),
            stream=False,
        )
        if response.status_code != 206:
            raise RuntimeError(
                f"Range request returned HTTP {response.status_code}; full-download fallback is forbidden"
            )
        content_range = response.headers.get("Content-Range", "")
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
        if not match or tuple(map(int, match.groups())) != (start, end, self.size):
            raise RuntimeError(f"unexpected Content-Range header: {content_range!r}")
        data = response.content
        if len(data) != end - start + 1:
            raise RuntimeError("short or malformed HTTP range response")
        self.requests += 1
        self.requested_bytes += len(data)
        if self.requested_bytes > MAX_RANGE_FETCH_BYTES:
            raise RuntimeError(
                "range inspection exceeded the bounded "
                f"{MAX_RANGE_FETCH_BYTES}-byte safety budget; stopping safely"
            )
        self.cache[block_index] = data
        self.cache.move_to_end(block_index)
        while len(self.cache) > self.max_cache:
            self.cache.popitem(last=False)
        return data

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed range file")
        if size is None or size < 0:
            size = self.size - self.position
        size = min(int(size), self.size - self.position)
        chunks: list[bytes] = []
        remaining = size
        while remaining > 0:
            block_index = self.position // self.block_bytes
            block = self._get_block(block_index)
            block_start = block_index * self.block_bytes
            offset = self.position - block_start
            take = min(remaining, len(block) - offset)
            if take <= 0:
                break
            chunks.append(block[offset:offset + take])
            self.position += take
            remaining -= take
        return b"".join(chunks)

    def readinto(self, buffer: bytearray) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.cache.clear()
            self.session.close()


def parse_manifest(raw: bytes, archive_path: str) -> list[dict[str, Any]]:
    text = raw.decode("utf-8-sig")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            rows = parsed
        elif isinstance(parsed, dict):
            nested = parsed.get("data", parsed.get("manifest", parsed.get("records")))
            rows = nested if isinstance(nested, list) else [parsed]
        else:
            raise ValueError(f"{archive_path}: unexpected JSON manifest root type")
    except json.JSONDecodeError:
        rows = []
        for line_number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{archive_path}: invalid JSONL at line {line_number}"
                ) from exc
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{archive_path}: manifest contains no records")
    records = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{archive_path}: row {index} is not an object")
        audio_path = row.get("audio_filepath")
        transcript = row.get("text")
        duration = row.get("duration")
        if not isinstance(audio_path, str) or not audio_path.strip():
            raise ValueError(f"{archive_path}: row {index} has no audio_filepath")
        if not isinstance(transcript, str) or not transcript.strip():
            raise ValueError(f"{archive_path}: row {index} has an empty transcript")
        try:
            duration_value = float(duration)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{archive_path}: row {index} has invalid duration") from exc
        if not math.isfinite(duration_value) or duration_value <= 0:
            raise ValueError(f"{archive_path}: row {index} has non-positive duration")
        records.append({
            "audio_filepath": audio_path,
            "text": transcript,
            "manifest_duration": duration_value,
        })
    return records


def resolve_archive_audio_path(audio_filepath: str, language_name: str) -> str:
    normalized = audio_filepath.replace("\\", "/")
    marker = "kathbath/"
    location = normalized.lower().rfind(marker)
    if location >= 0:
        candidate = normalized[location:]
        parts = PurePosixPath(candidate).parts
        if len(parts) >= 3 and parts[0].lower() == "kathbath":
            return "/".join(parts)
    basename = PurePosixPath(normalized).name
    if not basename:
        raise ValueError("manifest audio_filepath has no filename")
    return f"kathbath/{language_name}/{basename}"


def select_manifest_rows(
    records: list[dict[str, Any]],
    *,
    language: str,
    language_name: str,
    archive_names: set[str],
    archive_etag: str,
    clips_per_language: int,
) -> list[dict[str, Any]]:
    eligible: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for row in records:
        duration = row["manifest_duration"]
        if duration > 30.0 or duration < 0.5:
            continue
        archive_path = resolve_archive_audio_path(row["audio_filepath"], language_name)
        if archive_path not in archive_names:
            raise ValueError(f"{language}: manifest audio path did not resolve to a ZIP entry")
        if archive_path in seen_paths:
            raise ValueError(f"{language}: duplicate audio path in manifest")
        seen_paths.add(archive_path)
        key = hashlib.sha256(
            f"{archive_etag}|{language}|{row['audio_filepath']}".encode("utf-8")
        ).digest()
        eligible.append({
            "archive_path": archive_path,
            "reference": row["text"],
            "manifest_duration": duration,
            "selection_key": key,
        })
    if len(eligible) < clips_per_language:
        raise ValueError(
            f"{language}: only {len(eligible)} eligible clips for requested {clips_per_language}"
        )
    selected = sorted(eligible, key=lambda row: row["selection_key"])[:clips_per_language]
    for row in selected:
        del row["selection_key"]
    return selected


def read_audio_to_16khz(raw_audio: bytes) -> np.ndarray:
    waveform, sample_rate = sf.read(
        io.BytesIO(raw_audio), dtype="float32", always_2d=True
    )
    if waveform.size == 0 or sample_rate <= 0:
        raise ValueError("Vistaar audio entry is empty or has invalid sample rate")
    mono = np.asarray(waveform.mean(axis=1), dtype=np.float32)
    if sample_rate != SAMPLE_RATE:
        divisor = int(np.gcd(int(sample_rate), SAMPLE_RATE))
        mono = resample_poly(
            mono,
            SAMPLE_RATE // divisor,
            int(sample_rate) // divisor,
        ).astype(np.float32)
    if mono.size < SAMPLE_RATE // 2 or not np.isfinite(mono).all():
        raise ValueError("Vistaar audio is shorter than 0.5 seconds or non-finite")
    return np.ascontiguousarray(np.clip(mono, -1.0, 1.0), dtype=np.float32)


def estimate_selected_member_range_bytes(
    infos: list[zipfile.ZipInfo],
    *,
    block_bytes: int = REMOTE_RANGE_BLOCK_BYTES,
) -> int:
    """Estimate distinct range blocks needed for selected ZIP local headers and payloads.

    Entries are read in ascending local-header order. This estimate includes each
    local header, filename, central-directory extra-field length, and compressed
    payload; materialization separately reserves metadata headroom.
    """
    if block_bytes <= 0:
        raise ValueError("block_bytes must be positive")
    needed_blocks: set[int] = set()
    for info in infos:
        if info.header_offset < 0 or info.compress_size < 0:
            raise ValueError("ZIP member has a negative offset or compressed size")
        encoding = "utf-8" if (info.flag_bits & 0x800) else "cp437"
        filename_bytes = info.filename.encode(encoding)
        member_end = (
            info.header_offset
            + 30
            + len(filename_bytes)
            + len(info.extra)
            + info.compress_size
        )
        first_block = info.header_offset // block_bytes
        if member_end > info.header_offset:
            last_block = (member_end - 1) // block_bytes
            needed_blocks.update(range(first_block, last_block + 1))
        else:
            needed_blocks.add(first_block)
    return len(needed_blocks) * block_bytes


def materialize_samples(
    archive: zipfile.ZipFile,
    remote: HttpRangeFile,
    *,
    clips_per_language: int,
    audio_root: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, int]]:
    infos = archive.infolist()
    info_by_name = {info.filename.replace("\\", "/"): info for info in infos}
    archive_names = set(info_by_name)
    samples: dict[str, list[dict[str, Any]]] = {}
    manifest_counts: dict[str, int] = {}
    selected_all: list[tuple[str, dict[str, Any], zipfile.ZipInfo]] = []

    for language, (language_name, _normalizer_code, _sarvam_code) in LANGUAGES.items():
        manifest_path = f"kathbath/{language_name}/manifest.json"
        manifest_info = info_by_name.get(manifest_path)
        if manifest_info is None:
            raise FileNotFoundError(f"Vistaar ZIP lacks {manifest_path}")
        with archive.open(manifest_info, "r") as handle:
            records = parse_manifest(handle.read(), manifest_path)
        manifest_counts[language] = len(records)
        selected = select_manifest_rows(
            records,
            language=language,
            language_name=language_name,
            archive_names=archive_names,
            archive_etag=remote.etag,
            clips_per_language=clips_per_language,
        )
        for row in selected:
            audio_info = info_by_name[row["archive_path"]]
            if audio_info.is_dir():
                raise ValueError(f"manifest points to a directory: {row['archive_path']}")
            selected_all.append((language, row, audio_info))

    # Read selected WAVs in physical ZIP order to reduce network range churn.
    selected_all.sort(key=lambda item: item[2].header_offset)
    selected_infos = [item[2] for item in selected_all]
    estimated_member_bytes = estimate_selected_member_range_bytes(
        selected_infos,
        block_bytes=remote.block_bytes,
    )
    estimated_range_bytes = estimated_member_bytes + REMOTE_RANGE_METADATA_HEADROOM_BYTES
    compressed_audio_bytes = sum(info.compress_size for info in selected_infos)
    print(
        "Vistaar range preflight: "
        f"{len(selected_infos)} members, "
        f"{compressed_audio_bytes / 1_000_000:.1f} MB compressed audio, "
        f"{estimated_range_bytes / 1_000_000:.1f} MB estimated range fetch "
        f"against {MAX_RANGE_FETCH_BYTES / 1_000_000:.0f} MB cap "
        f"using {remote.block_bytes // 1024} KiB blocks.",
        flush=True,
    )
    if estimated_range_bytes > MAX_RANGE_FETCH_BYTES:
        raise RuntimeError(
            "selected Vistaar sample exceeds the bounded remote-range budget before "
            f"audio materialization: estimate={estimated_range_bytes}, "
            f"cap={MAX_RANGE_FETCH_BYTES}; reduce block size or sample count"
        )
    audio_root.mkdir(parents=True, exist_ok=True)
    rows_by_language: dict[str, list[dict[str, Any]]] = {
        language: [] for language in LANGUAGES
    }
    for language, metadata, info in selected_all:
        with archive.open(info, "r") as handle:
            raw = handle.read()
        waveform = read_audio_to_16khz(raw)
        duration = len(waveform) / SAMPLE_RATE
        if duration > 30.0:
            raise ValueError(
                f"{language}: actual audio duration {duration:.3f}s exceeds Saaras 30s limit"
            )
        audio_hash = hashlib.sha256(waveform.tobytes()).hexdigest()
        audio_path = audio_root / language / f"{audio_hash[:20]}.wav"
        audio_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(audio_path, waveform, SAMPLE_RATE, subtype="PCM_16")
        rows_by_language[language].append({
            "audio_path": audio_path,
            "text": metadata["reference"],
            "duration": duration,
            "audio_sha256": audio_hash,
            "manifest_duration": metadata["manifest_duration"],
        })

    for language in LANGUAGES:
        rows_by_language[language].sort(key=lambda row: row["audio_sha256"])
        if len(rows_by_language[language]) != clips_per_language:
            raise RuntimeError(f"{language}: failed to materialize exact clip count")
    return rows_by_language, manifest_counts


def build_normalizers():
    from indicnlp.normalize.indic_normalize import IndicNormalizerFactory

    factory = IndicNormalizerFactory()
    normalizers = {}
    for language, (_name, normalizer_code, _sarvam_code) in LANGUAGES.items():
        normalizers[language] = factory.get_normalizer(normalizer_code)
        if normalizers[language] is None:
            raise RuntimeError(f"Vistaar normalizer unavailable for {language}")
    return normalizers


def normalize_vistaar(text: str, language: str, normalizers: dict[str, Any]) -> str:
    # Matches AI4Bharat/vistaar evaluation.py punctuation and Indic normalization.
    value = str(text or "").translate(
        str.maketrans("", "", string.punctuation + "।۔'-॥")
    )
    value = normalizers[language].normalize(value)
    value = re.sub(" +", " ", value)
    return value if value else "<empty>"


def score_rows(
    rows: list[dict[str, Any]],
    normalizers: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    by_language: dict[str, dict[str, float]] = {}
    scored = []
    total_word_errors = total_words = total_char_errors = total_chars = 0
    total_latency = total_audio = 0.0
    for row in rows:
        ref = normalize_vistaar(row["reference"], row["language"], normalizers)
        hyp = normalize_vistaar(row["hypothesis"], row["language"], normalizers)
        ref_words, hyp_words = ref.split(), hyp.split()
        word_errors = edit_distance(ref_words, hyp_words)
        char_errors = edit_distance(ref, hyp)
        item = {
            "language": row["language"],
            "audio_sha256": row["audio_sha256"],
            "word_errors": word_errors,
            "reference_words": len(ref_words),
            "char_errors": char_errors,
            "reference_characters": len(ref),
        }
        scored.append(item)
        cell = by_language.setdefault(row["language"], {
            "examples": 0,
            "word_errors": 0,
            "reference_words": 0,
            "char_errors": 0,
            "reference_characters": 0,
            "latency_seconds": 0.0,
            "audio_seconds": 0.0,
        })
        cell["examples"] += 1
        cell["word_errors"] += word_errors
        cell["reference_words"] += len(ref_words)
        cell["char_errors"] += char_errors
        cell["reference_characters"] += len(ref)
        cell["latency_seconds"] += float(row["latency_seconds"])
        cell["audio_seconds"] += float(row["duration"])
        total_word_errors += word_errors
        total_words += len(ref_words)
        total_char_errors += char_errors
        total_chars += len(ref)
        total_latency += float(row["latency_seconds"])
        total_audio += float(row["duration"])

    for cell in by_language.values():
        cell["wer"] = cell["word_errors"] / max(1, cell["reference_words"])
        cell["cer"] = cell["char_errors"] / max(1, cell["reference_characters"])
        cell["mean_latency_seconds"] = cell["latency_seconds"] / max(1, cell["examples"])
        cell["real_time_factor"] = cell["latency_seconds"] / max(1e-9, cell["audio_seconds"])
        del cell["latency_seconds"]
        del cell["audio_seconds"]
    summary = {
        "examples": len(rows),
        "macro_wer": float(np.mean([cell["wer"] for cell in by_language.values()])),
        "macro_cer": float(np.mean([cell["cer"] for cell in by_language.values()])),
        "micro_wer": total_word_errors / max(1, total_words),
        "micro_cer": total_char_errors / max(1, total_chars),
        "mean_latency_seconds": total_latency / max(1, len(rows)),
        "real_time_factor": total_latency / max(1e-9, total_audio),
        "total_audio_seconds": total_audio,
        "total_inference_seconds": total_latency,
        "languages": by_language,
    }
    return summary, scored


def paired_bootstrap(
    baseline: list[dict[str, Any]],
    candidate: list[dict[str, Any]],
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    base_map = {row["audio_sha256"]: row for row in baseline}
    candidate_map = {row["audio_sha256"]: row for row in candidate}
    if base_map.keys() != candidate_map.keys():
        raise ValueError("Vistaar providers were not scored on identical audio")
    by_language: dict[str, list[str]] = {}
    for audio_hash, row in base_map.items():
        by_language.setdefault(row["language"], []).append(audio_hash)
    if set(by_language) != set(LANGUAGES) or any(
        len(by_language[language]) < 30 for language in LANGUAGES
    ):
        raise ValueError("paired bootstrap requires at least 30 clips in every language")

    rng = np.random.default_rng(seed)
    wer_delta: list[float] = []
    cer_delta: list[float] = []
    for _ in range(iterations):
        baseline_wer, candidate_wer, baseline_cer, candidate_cer = [], [], [], []
        for language in LANGUAGES:
            keys = by_language[language]
            chosen = rng.choice(keys, size=len(keys), replace=True)
            b_items = [base_map[key] for key in chosen]
            c_items = [candidate_map[key] for key in chosen]
            bwer = sum(x["word_errors"] for x in b_items) / max(1, sum(x["reference_words"] for x in b_items))
            cwer = sum(x["word_errors"] for x in c_items) / max(1, sum(x["reference_words"] for x in c_items))
            bcer = sum(x["char_errors"] for x in b_items) / max(1, sum(x["reference_characters"] for x in b_items))
            ccer = sum(x["char_errors"] for x in c_items) / max(1, sum(x["reference_characters"] for x in c_items))
            baseline_wer.append(bwer)
            candidate_wer.append(cwer)
            baseline_cer.append(bcer)
            candidate_cer.append(ccer)
        wer_delta.append(100.0 * (float(np.mean(candidate_wer)) - float(np.mean(baseline_wer))))
        cer_delta.append(100.0 * (float(np.mean(candidate_cer)) - float(np.mean(baseline_cer))))

    def interval(values: list[float]) -> dict[str, float]:
        return {
            "mean": float(np.mean(values)),
            "lower_95": float(np.quantile(values, 0.025)),
            "upper_95": float(np.quantile(values, 0.975)),
        }
    return {
        "delta_definition": "Saaras minus SOVEREIGN; negative favours Saaras",
        "bootstrap_unit": "utterance; paired by audio SHA-256; stratified by language; no speaker IDs in Kathbath manifest",
        "iterations": iterations,
        "seed": seed,
        "macro_wer_delta_pp": interval(wer_delta),
        "macro_cer_delta_pp": interval(cer_delta),
    }


def enforce_cost_cap(audio_minutes: float, max_cost_inr: float) -> float:
    if not math.isfinite(audio_minutes) or audio_minutes <= 0:
        raise ValueError("sample has no valid audio duration")
    if not math.isfinite(max_cost_inr) or max_cost_inr <= 0:
        raise ValueError("max-cost-inr must be a positive finite value")
    estimate = audio_minutes * SAARAS_PRICE_INR_PER_MINUTE_EX_GST
    guarded_estimate = estimate * 1.15
    if guarded_estimate > max_cost_inr:
        raise RuntimeError(
            f"Saaras guarded estimate Rs {guarded_estimate:.2f} exceeds cap Rs {max_cost_inr:.2f}; no API calls made"
        )
    return estimate


def run_saaras(
    samples: dict[str, list[dict[str, Any]]],
    api_key: str,
    *,
    max_cost_inr: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not api_key.strip():
        raise ValueError("SARVAM_API_KEY is required")
    total_minutes = sum(
        row["duration"] for language in samples for row in samples[language]
    ) / 60.0
    estimate = enforce_cost_cap(total_minutes, max_cost_inr)
    session = requests.Session()
    rows: list[dict[str, Any]] = []
    attempts = 0
    failure: dict[str, Any] | None = None
    started_all = time.perf_counter()
    for language in LANGUAGES:
        _name, _normalizer, sarvam_code = LANGUAGES[language]
        for item in samples[language]:
            attempts += 1
            started = time.perf_counter()
            try:
                with item["audio_path"].open("rb") as audio:
                    response = session.post(
                        "https://api.sarvam.ai/speech-to-text",
                        headers={"api-subscription-key": api_key},
                        data={
                            "model": "saaras:v4",
                            "mode": "transcribe",
                            "language_code": sarvam_code,
                        },
                        files={
                            "file": (item["audio_path"].name, audio, "audio/wav")
                        },
                        timeout=(30, 120),
                    )
                if response.status_code < 200 or response.status_code >= 300:
                    failure = {"type": "http_status", "status_code": int(response.status_code)}
                    break
                payload = response.json()
                hypothesis = payload.get("transcript")
                if not isinstance(hypothesis, str) or not hypothesis.strip():
                    failure = {"type": "missing_transcript"}
                    break
                rows.append({
                    "language": language,
                    "reference": item["text"],
                    "hypothesis": hypothesis,
                    "duration": item["duration"],
                    "latency_seconds": time.perf_counter() - started,
                    "audio_sha256": item["audio_sha256"],
                })
            except requests.RequestException as exc:
                failure = {"type": type(exc).__name__}
                break
            except (ValueError, KeyError, TypeError) as exc:
                failure = {"type": type(exc).__name__}
                break
        if failure:
            break
    session.close()
    return rows, {
        "model_id": "saaras:v4",
        "decode": "REST transcribe mode; explicit language hint; no custom keyterms",
        "completed_requests": len(rows),
        "attempted_requests": attempts,
        "request_failure": failure,
        "total_provider_wall_seconds": time.perf_counter() - started_all,
        "estimated_usage_cost_inr_ex_gst": estimate,
        "price_inr_per_audio_minute_ex_gst": SAARAS_PRICE_INR_PER_MINUTE_EX_GST,
        "configured_estimate_cap_inr_ex_gst": max_cost_inr,
        "cost_guard_headroom_fraction": 0.15,
        "actual_invoice_not_available": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips-per-language", type=int, default=150)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--max-cost-inr", type=float, default=500.0)
    parser.add_argument("--allow-paid-apis", action="store_true")
    parser.add_argument("--expected-etag", default=EXPECTED_ETAG)
    parser.add_argument("--archive-url", default=ARCHIVE_URL)
    args = parser.parse_args()

    if not args.allow_paid_apis:
        raise SystemExit("Paid Saaras requires explicit --allow-paid-apis opt-in")
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output file: {args.output}")
    if args.clips_per_language < 30 or args.clips_per_language > 500:
        raise SystemExit("clips-per-language must be between 30 and 500")

    normalizers = build_normalizers()
    remote = HttpRangeFile(args.archive_url, expected_etag=args.expected_etag)
    archive_started = time.perf_counter()
    audio_root = args.output.parent / "vistaar-private-audio"
    with zipfile.ZipFile(remote, "r") as archive:
        samples, manifest_counts = materialize_samples(
            archive,
            remote,
            clips_per_language=args.clips_per_language,
            audio_root=audio_root,
        )
    archive_seconds = time.perf_counter() - archive_started
    range_requests = remote.requests
    range_bytes = remote.requested_bytes
    archive_etag = remote.etag
    archive_size = remote.size
    remote.close()
    print(
        f"Vistaar remote ZIP read complete: {range_requests} range requests, "
        f"{range_bytes / 1_000_000:.1f} MB fetched in {archive_seconds:.1f}s; "
        "full archive was not downloaded.",
        flush=True,
    )

    total_clips = sum(len(rows) for rows in samples.values())
    audio_minutes = sum(
        row["duration"] for language in samples for row in samples[language]
    ) / 60.0
    estimated_cost = enforce_cost_cap(audio_minutes, args.max_cost_inr)

    native_rows, native_meta = native_sovereign(samples, args.native_root)
    if len(native_rows) != total_clips:
        raise RuntimeError("SOVEREIGN did not produce a transcript for every selected clip")
    _, sovereign_all_scored = score_rows(native_rows, normalizers)

    sarvam_key = os.environ.get("SARVAM_API_KEY", "")
    if not sarvam_key:
        raise SystemExit("SARVAM_API_KEY secret is missing; no provider request made")
    saaras_rows, saaras_meta = run_saaras(
        samples, sarvam_key, max_cost_inr=args.max_cost_inr
    )

    saaras_metrics = None
    paired = None
    matched_hashes = set(row["audio_sha256"] for row in saaras_rows)
    if saaras_rows:
        _, saaras_scored = score_rows(saaras_rows, normalizers)
        base_by_hash = {row["audio_sha256"]: row for row in sovereign_all_scored}
        saaras_by_hash = {row["audio_sha256"]: row for row in saaras_scored}
        matched = sorted(matched_hashes)
        matched_base = [base_by_hash[key] for key in matched]
        matched_saaras = [saaras_by_hash[key] for key in matched]
        sovereign_matched_rows = [
            row for row in native_rows if row["audio_sha256"] in matched_hashes
        ]
        sovereign_metrics, _ = score_rows(sovereign_matched_rows, normalizers)
        saaras_metrics, _ = score_rows(saaras_rows, normalizers)
        if len(matched) == total_clips:
            paired = paired_bootstrap(
                matched_base,
                matched_saaras,
                iterations=args.bootstrap_iterations,
                seed=20270102,
            )
    else:
        sovereign_metrics, _ = score_rows(native_rows, normalizers)

    status = "completed" if len(saaras_rows) == total_clips else "partial_provider_failure"
    report = {
        "status": status,
        "benchmark": "AI4Bharat Vistaar Kathbath public benchmark",
        "source_repo": "AI4Bharat/vistaar",
        "source_repo_commit": "21dce3406fddf0e18984165e735d23db38760dd3",
        "official_evaluation_blob_sha256": "03c2736b5ea74a2891844f22a87318ffd6778398",
        "archive": {
            "url": args.archive_url,
            "etag": archive_etag,
            "content_length_bytes": archive_size,
            "full_archive_downloaded": False,
            "range_request_count": range_requests,
            "range_bytes_fetched": range_bytes,
            "archive_inspection_seconds": round(archive_seconds, 3),
        },
        "protocol": {
            "split": "Vistaar Kathbath public benchmark ZIP",
            "languages": list(LANGUAGES),
            "clips_per_language_requested": args.clips_per_language,
            "total_clips_requested": total_clips,
            "clips_matched_and_scored": len(matched_hashes),
            "manifest_record_counts": manifest_counts,
            "audio_minutes": round(audio_minutes, 3),
            "sample": "deterministic SHA-256 ranking of language and manifest audio_filepath, pinned by archive ETag",
            "audio": "mono float32 resampled to 16 kHz; both systems receive the same PCM16 WAV",
            "normalization": "AI4Bharat Vistaar evaluation.py: remove string.punctuation + '।۔'-॥', apply IndicNormalizerFactory, collapse repeated spaces; WER/CER by edit distance",
            "speaker_id_available": False,
            "uncertainty": "paired utterance bootstrap, stratified by language and paired by audio SHA-256; not speaker-clustered",
            "audio_exported": False,
            "references_exported": False,
            "hypotheses_exported": False,
            "manifest_paths_exported": False,
        },
        "metrics": {
            "sovereign_on_matched_subset": sovereign_metrics,
            "saaras_on_matched_subset": saaras_metrics,
        },
        "paired_utterance_bootstrap": paired,
        "models": {
            "sovereign": native_meta,
            "saaras": saaras_meta,
        },
        "cost": {
            "sarvam_rate_inr_per_minute_ex_gst": SAARAS_PRICE_INR_PER_MINUTE_EX_GST,
            "estimated_usage_cost_inr_ex_gst": estimated_cost,
            "configured_cap_inr_ex_gst": args.max_cost_inr,
            "headroom_fraction": 0.15,
            "actual_provider_invoice_available": False,
        },
        "interpretation_limits": [
            "Only six languages currently covered by SOVEREIGN: Bengali, Gujarati, Hindi, Marathi, Odia and Punjabi.",
            "Kathbath benchmark manifests do not contain speaker IDs; the paired interval is utterance-level and does not establish speaker-disjoint generalization.",
            "The same audio was resampled to mono 16 kHz for both systems; this is a matched comparison, not an exact reproduction of the original Vistaar Whisper preprocessing.",
            "Only a deterministic subset is used, not every Vistaar Kathbath benchmark clip.",
            "No audio, reference, hypothesis, per-utterance metric, path or source ID is exported.",
            "The Vistaar repository MIT license does not replace the source dataset license review; this benchmark result does not authorize training use.",
            "No model promotion or public best-in-India claim is authorized by this result.",
        ],
        "promotion_eligible": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({
        "status": status,
        "clips_requested": total_clips,
        "clips_matched": len(matched_hashes),
        "macro_wer": {
            "sovereign": sovereign_metrics.get("macro_wer"),
            "saaras": saaras_metrics.get("macro_wer") if saaras_metrics else None,
        },
        "paired_macro_wer_delta_pp": paired["macro_wer_delta_pp"] if paired else None,
        "saaras_completed_requests": saaras_meta["completed_requests"],
        "estimated_cost_inr_ex_gst": estimated_cost,
        "report": str(args.output),
        "promotion_eligible": False,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
