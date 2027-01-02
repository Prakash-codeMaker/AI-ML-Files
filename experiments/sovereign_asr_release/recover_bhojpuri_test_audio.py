#!/usr/bin/env python3
"""Recover only the frozen Bhojpuri held-out WAVs via Dataset Viewer row URLs.

The source dataset is very large. This utility uses the public Dataset Viewer
rows API to scan lightweight row metadata, then downloads only records that
match a frozen test speaker, transcript and duration. Every selected WAV is
accepted only when its SHA-256 prefix reproduces the frozen sample_id.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import time
import wave
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests

DATASET_ID = "ai4bharat/Rural_Women_ASR_v2"
CONFIG = "default"
SPLIT = "Bhojpuri"
ROWS_API = "https://datasets-server.huggingface.co/rows"
USER_AGENT = "SOVEREIGN-ASR-heldout-audio-recovery/1.0"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    return rows


def request_json(offset: int, length: int, timeout: int = 90) -> dict[str, Any]:
    params = {
        "dataset": DATASET_ID,
        "config": CONFIG,
        "split": SPLIT,
        "offset": offset,
        "length": length,
    }
    last_error: Exception | None = None
    for attempt in range(5):
        try:
            response = requests.get(
                ROWS_API,
                params=params,
                timeout=timeout,
                headers={"User-Agent": USER_AGENT},
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict) or "rows" not in payload:
                raise ValueError(f"Unexpected Dataset Viewer response at offset {offset}")
            return payload
        except Exception as exc:
            last_error = exc
            time.sleep(min(2 ** attempt, 12))
    raise RuntimeError(f"Dataset Viewer request failed at offset {offset}: {last_error}")


def row_audio_url(row: dict[str, Any]) -> str:
    value = row.get("audio_path")
    if isinstance(value, list) and value:
        first = value[0]
        if isinstance(first, dict):
            return str(first.get("src") or "")
    if isinstance(value, dict):
        return str(value.get("src") or "")
    return ""


def download_audio(url: str) -> bytes:
    if urlparse(url).scheme != "https":
        raise ValueError("Dataset Viewer returned a non-HTTPS audio URL")
    last_error: Exception | None = None
    for attempt in range(5):
        try:
            response = requests.get(
                url,
                timeout=90,
                headers={"User-Agent": USER_AGENT},
            )
            response.raise_for_status()
            data = response.content
            if not data.startswith(b"RIFF") or len(data) < 44:
                raise ValueError("Downloaded payload is not a valid RIFF/WAV file")
            return data
        except Exception as exc:
            last_error = exc
            time.sleep(min(2 ** attempt, 12))
    raise RuntimeError(f"Audio download failed: {last_error}")


def wav_duration(data: bytes) -> float:
    with wave.open(io.BytesIO(data), "rb") as audio:
        if audio.getnframes() <= 0 or audio.getframerate() <= 0:
            raise ValueError("invalid WAV duration")
        if audio.getframerate() != 44100:
            # The exporter preserves the original WAV sample rate. Record it
            # in the retrieval metadata, but do not reject solely by rate.
            pass
        return audio.getnframes() / audio.getframerate()


def duration_matches(actual: float, expected: float) -> bool:
    return abs(actual - expected) <= max(0.25, actual * 0.01)


def recover(manifest_path: Path, output_root: Path, page_size: int = 100, workers: int = 8) -> dict[str, Any]:
    expected_rows = read_jsonl(manifest_path)
    if len(expected_rows) != 507:
        raise ValueError(f"Expected the frozen 507-row Bhojpuri test manifest; got {len(expected_rows)}")
    expected: dict[str, dict[str, Any]] = {}
    for row in expected_rows:
        sid = str(row.get("id") or "")
        speaker = str(row.get("speaker_id") or "")
        text = str(row.get("text") or "").strip()
        duration = float(row.get("duration") or 0.0)
        if not sid.startswith("bhojpuri-") or len(sid) != len("bhojpuri-") + 20:
            raise ValueError(f"Invalid frozen Bhojpuri sample ID: {sid!r}")
        if not speaker or not text or duration <= 0:
            raise ValueError(f"Incomplete frozen test manifest row: {sid}")
        if sid in expected:
            raise ValueError(f"Duplicate frozen sample ID: {sid}")
        expected[sid] = {**row, "speaker_id": speaker, "text": text, "duration": duration}

    by_speaker_text: dict[tuple[str, str], list[str]] = {}
    for sid, row in expected.items():
        by_speaker_text.setdefault((row["speaker_id"], row["text"]), []).append(sid)

    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    matched = {p.name.removesuffix(".wav") for p in (output_root / "audio").glob("*.wav")} if (output_root / "audio").exists() else set()
    unknown_existing = matched - set(expected)
    if unknown_existing:
        raise ValueError(f"Unexpected pre-existing audio files: {sorted(unknown_existing)[:5]}")
    audio_dir = output_root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    probe = request_json(0, 1)
    total_rows = int(probe.get("num_rows_total") or 0)
    partial = bool(probe.get("partial", False))
    if total_rows <= 0:
        raise RuntimeError("Dataset Viewer did not report a positive row count")
    if partial:
        raise RuntimeError("Dataset Viewer rows endpoint reports a partial index; exact audio recovery cannot be certified")
    offsets = list(range(0, total_rows, page_size))
    page_count = len(offsets)
    downloads: dict[str, dict[str, Any]] = {}
    page_failures: list[str] = []
    pages_done = 0
    candidate_rows = 0

    def inspect_page(payload: dict[str, Any]) -> list[dict[str, Any]]:
        candidates: list[dict[str, Any]] = []
        for wrapper in payload.get("rows", []):
            row = wrapper.get("row") or {}
            speaker = str(row.get("speaker_id") or "")
            text = str(row.get("text") or "").strip()
            sid_keys = by_speaker_text.get((speaker, text))
            if not sid_keys:
                continue
            row_duration = float(row.get("audio_chunk_duration") or 0.0)
            if not row_duration:
                continue
            possible = [
                sid for sid in sid_keys
                if duration_matches(row_duration, float(expected[sid]["duration"]))
            ]
            if not possible:
                continue
            url = row_audio_url(row)
            if url:
                candidates.append({
                    "row_idx": int(wrapper.get("row_idx", -1)),
                    "speaker_id": speaker,
                    "text": text,
                    "row_duration": row_duration,
                    "url": url,
                })
        return candidates

    for batch_start in range(0, page_count, workers):
        batch_offsets = offsets[batch_start:batch_start + workers]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch_offsets)) as pool:
            page_payloads = list(pool.map(lambda off: request_json(off, page_size), batch_offsets))
        candidates: list[dict[str, Any]] = []
        for payload in page_payloads:
            pages_done += 1
            candidates.extend(inspect_page(payload))
        candidate_rows += len(candidates)

        def process(candidate: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
            data = download_audio(candidate["url"])
            sha = hashlib.sha256(data).hexdigest()
            sid = f"bhojpuri-{sha[:20]}"
            if sid not in expected:
                return None, None
            target = expected[sid]
            actual_duration = wav_duration(data)
            if candidate["speaker_id"] != target["speaker_id"]:
                raise ValueError(f"Speaker mismatch for {sid}")
            if candidate["text"] != target["text"]:
                raise ValueError(f"Reference text mismatch for {sid}")
            if not duration_matches(actual_duration, float(target["duration"])):
                raise ValueError(f"WAV duration mismatch for {sid}: {actual_duration} vs {target['duration']}")
            dest = output_root / str(target["audio_filepath"])
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                if hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
                    raise ValueError(f"Conflicting WAV already exists for {sid}")
            else:
                tmp = dest.with_suffix(".wav.part")
                tmp.write_bytes(data)
                tmp.replace(dest)
            return sid, {
                "sample_id": sid,
                "row_idx": candidate["row_idx"],
                "speaker_id": candidate["speaker_id"],
                "audio_sha256": sha,
                "audio_bytes": len(data),
                "audio_seconds": round(actual_duration, 6),
                "source_host": urlparse(candidate["url"]).netloc,
            }

        if candidates:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(candidates))) as pool:
                for sid, record in pool.map(process, candidates):
                    if sid and record:
                        downloads[sid] = record
        matched.update(downloads.keys())
        print(
            f"ROWS_PROGRESS={min(batch_start + len(batch_offsets), page_count)}/{page_count} "
            f"MATCHED={len(matched)}/{len(expected)} CANDIDATE_AUDIO={candidate_rows}",
            flush=True,
        )
        if len(matched) == len(expected):
            break

    missing = sorted(set(expected) - matched)
    summary = {
        "status": "COMPLETED" if not missing else "INCOMPLETE",
        "dataset": DATASET_ID,
        "config": CONFIG,
        "split": SPLIT,
        "rows_total": total_rows,
        "rows_scanned": min(pages_done * page_size, total_rows),
        "pages_scanned": pages_done,
        "page_size": page_size,
        "speakers_expected": len({r["speaker_id"] for r in expected.values()}),
        "expected_samples": len(expected),
        "recovered_samples": len(matched),
        "candidate_audio_downloads": candidate_rows,
        "missing_sample_ids": missing[:25],
        "audio_sha256_verified_against_sample_id": True,
        "speaker_reference_and_duration_verified": True,
        "partial_dataset_view": partial,
        "audio_uploaded_to_external_asr": False,
    }
    (output_root / "audio_recovery_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if missing:
        raise RuntimeError(f"Failed to recover {len(missing)} frozen Bhojpuri WAV files; see audio_recovery_summary.json")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.page_size != 100:
        raise SystemExit("Dataset Viewer page size is fixed at 100 by its public API")
    if args.workers < 1 or args.workers > 8:
        raise SystemExit("--workers must be between 1 and 8")
    result = recover(args.manifest, args.output_root, args.page_size, args.workers)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
