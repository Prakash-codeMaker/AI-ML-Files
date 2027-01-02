#!/usr/bin/env python3
"""Fetch only the exact frozen Bhojpuri test WAVs from the public HF dataset viewer.

The frozen baseline artifact already stores the exact held-out IDs, references,
durations and speaker split. This avoids rebuilding/downloading the full 5k
corpus. A source row is accepted only when its speaker, reference, WAV duration
and SHA-derived sample ID all match the frozen manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import subprocess
import time
import wave
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import requests

DATASET = "ai4bharat/Rural_Women_ASR_v2"
CONFIG = "default"
SPLIT = "Bhojpuri"
ROWS_URL = "https://datasets-server.huggingface.co/rows"
FILTER_URL = "https://datasets-server.huggingface.co/filter"
IS_VALID_URL = "https://datasets-server.huggingface.co/is-valid"
PAGE_SIZE = 100
FILTER_SPEAKER_GROUP_SIZE = 20
MAX_RETRIES = 12


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    return rows


def retry_delay(exc: Exception, attempt: int) -> float:
    """Respect Retry-After and back off long enough for HF viewer rate limits."""
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if response is not None:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return min(max(float(retry_after), 30.0), 900.0)
            except ValueError:
                pass
    if status == 429:
        return min(60.0 * (2 ** attempt), 900.0)
    return min(2.0 ** attempt, 60.0)


def fetch_json(
    session: requests.Session,
    params: dict[str, Any],
    *,
    endpoint: str = ROWS_URL,
    require_rows: bool = True,
) -> dict[str, Any]:
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            response = session.get(endpoint, params=params, timeout=(20, 120))
            if response.status_code in {429, 500, 502, 503, 504}:
                raise requests.HTTPError(
                    f"transient dataset-viewer status {response.status_code}",
                    response=response,
                )
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("dataset viewer returned an unexpected JSON shape")
            if require_rows and not isinstance(data.get("rows"), list):
                raise ValueError("dataset viewer returned no row list")
            return data
        except Exception as exc:
            last_error = exc
            if attempt + 1 >= MAX_RETRIES:
                break
            delay = retry_delay(exc, attempt)
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status == 429:
                print(
                    f"dataset viewer returned HTTP 429; retry {attempt + 2}/{MAX_RETRIES} "
                    f"after {delay:.0f}s (offset={params.get('offset')})",
                    flush=True,
                )
            time.sleep(delay)
    raise RuntimeError(f"dataset viewer request failed at {endpoint}: {last_error}") from last_error


def build_speaker_filter_clause(speakers: list[str]) -> str:
    """Build a bounded Dataset Viewer SQL predicate for exact speaker IDs."""
    unique = sorted({str(value) for value in speakers if str(value)})
    if not unique:
        raise ValueError("speaker filter cannot be empty")
    escaped = [value.replace("'", "''") for value in unique]
    return " OR ".join(f'"speaker_id"={chr(39)}{value}{chr(39)}' for value in escaped)


def chunks(values: list[str], size: int) -> list[list[str]]:
    if size <= 0:
        raise ValueError("chunk size must be positive")
    return [values[index:index + size] for index in range(0, len(values), size)]


def iter_dataset_pages(
    session: requests.Session,
    test_speakers: set[str],
):
    """Prefer server-side speaker filtering; fall back to the original rows scan."""
    base_params = {"dataset": DATASET, "config": CONFIG, "split": SPLIT}
    try:
        capabilities = fetch_json(
            session, base_params, endpoint=IS_VALID_URL, require_rows=False
        )
    except Exception as exc:
        print(
            f"dataset viewer capability check failed ({exc}); falling back to /rows",
            flush=True,
        )
        capabilities = {}

    if capabilities.get("filter") is True:
        speaker_groups = chunks(sorted(test_speakers), FILTER_SPEAKER_GROUP_SIZE)
        grouped_pages: list[list[dict[str, Any]]] = []
        filtered_total = 0
        for group_number, speaker_group in enumerate(speaker_groups, 1):
            where = build_speaker_filter_clause(speaker_group)
            group_offset = 0
            group_total: int | None = None
            while group_total is None or group_offset < group_total:
                data = fetch_json(
                    session,
                    {
                        **base_params,
                        "where": where,
                        "offset": group_offset,
                        "length": PAGE_SIZE,
                    },
                    endpoint=FILTER_URL,
                )
                if bool(data.get("partial", False)):
                    raise RuntimeError(
                        "dataset viewer marks filtered speaker rows partial; refusing incomplete audio lookup"
                    )
                if group_total is None:
                    group_total = int(data.get("num_rows_total") or 0)
                    filtered_total += group_total
                batch = data["rows"]
                if not batch:
                    break
                grouped_pages.append(batch)
                group_offset += len(batch)
                print(
                    f"filtered speaker group {group_number}/{len(speaker_groups)} "
                    f"rows={group_offset}/{group_total}",
                    flush=True,
                )
        if filtered_total <= 0:
            raise RuntimeError("speaker-filter endpoint returned no target-speaker rows")
        print(
            f"dataset viewer filter selected {filtered_total} rows for "
            f"{len(test_speakers)} held-out speakers",
            flush=True,
        )
        for batch in grouped_pages:
            yield {
                "rows": batch,
                "num_rows_total": filtered_total,
                "partial": False,
                "access_method": "filter",
            }
        return

    print(
        "dataset viewer server-side filter unavailable; using bounded 100-row /rows pagination",
        flush=True,
    )
    offset = 0
    total_rows: int | None = None
    while total_rows is None or offset < total_rows:
        data = fetch_json(
            session,
            {**base_params, "offset": offset, "length": PAGE_SIZE},
            endpoint=ROWS_URL,
        )
        if total_rows is None:
            total_rows = int(data.get("num_rows_total") or 0)
            if total_rows <= 0:
                raise ValueError("dataset viewer reported no rows")
            if bool(data.get("partial", False)):
                raise ValueError("dataset viewer marks this split partial; refusing incomplete audio lookup")
        batch = data["rows"]
        yield {
            **data,
            "access_method": "rows",
        }
        if not batch:
            break
        offset += len(batch)


def audio_src(value: Any) -> str:
    if isinstance(value, list):
        value = value[0] if value else None
    if isinstance(value, dict):
        src = value.get("src")
        if isinstance(src, str) and src.startswith("https://"):
            return src
    raise ValueError("audio_path does not contain a signed HTTPS audio URL")


def download_bytes(session: requests.Session, url: str) -> bytes:
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            response = session.get(url, timeout=(20, 180))
            if response.status_code in {429, 500, 502, 503, 504}:
                raise requests.HTTPError(
                    f"transient audio status {response.status_code}",
                    response=response,
                )
            response.raise_for_status()
            data = response.content
            if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
                raise ValueError("downloaded audio is not a RIFF/WAVE file")
            return data
        except Exception as exc:
            last_error = exc
            if attempt + 1 >= MAX_RETRIES:
                break
            time.sleep(retry_delay(exc, attempt))
    raise RuntimeError(f"audio download failed: {last_error}") from last_error


def wav_duration_and_rate(data: bytes) -> tuple[float, int]:
    with wave.open(io.BytesIO(data), "rb") as wav:
        if wav.getnframes() <= 0:
            raise ValueError("empty WAV")
        rate = wav.getframerate()
        if rate <= 0:
            raise ValueError("invalid WAV sample rate")
        return wav.getnframes() / rate, rate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--pilot-metadata", type=Path, required=True)
    parser.add_argument("--speaker-split", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, default=507)
    args = parser.parse_args()

    targets = read_jsonl(args.test_manifest.resolve())
    if len(targets) != args.expected_count:
        raise ValueError(f"expected {args.expected_count} frozen test rows, got {len(targets)}")

    target_by_id: dict[str, dict[str, Any]] = {}
    targets_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in targets:
        sid = str(row.get("id") or "")
        speaker = str(row.get("speaker_id") or "")
        text = str(row.get("text") or "")
        duration = float(row.get("duration") or 0)
        if not sid.startswith("bhojpuri-") or len(sid) != len("bhojpuri-") + 20:
            raise ValueError(f"unexpected frozen sample ID: {sid!r}")
        if sid in target_by_id or not speaker or not text.strip() or duration <= 0:
            raise ValueError(f"invalid or duplicate frozen test row: {sid}")
        target_by_id[sid] = row
        targets_by_key.setdefault((speaker, text), []).append(row)

    pilot = read_jsonl(args.pilot_metadata.resolve())
    pilot_speakers = {str(row.get("speaker_id") or "").strip() for row in pilot}
    pilot_speakers.discard("")
    test_speakers = {str(row["speaker_id"]) for row in targets}
    overlap = pilot_speakers & test_speakers
    if overlap:
        raise ValueError(f"held-out speaker leakage with pilot: {sorted(overlap)[:5]}")

    split_data = json.loads(args.speaker_split.resolve().read_text(encoding="utf-8"))
    speaker_map = split_data.get("speaker_to_split")
    if not isinstance(speaker_map, dict):
        raise ValueError("speaker_split.json has no speaker_to_split map")
    wrong_split = sorted(s for s in test_speakers if speaker_map.get(s) != "test")
    if wrong_split:
        raise ValueError(f"held-out speakers do not match frozen test registry: {wrong_split[:5]}")

    out = args.output_dir.resolve()
    audio_dir = out / "audio"
    source_audio_dir = out / "source_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    source_audio_dir.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to create the 16 kHz mono inference copy")
    for row in targets:
        rel = Path(str(row.get("audio_filepath") or ""))
        if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 2 or rel.parts[0] != "audio":
            raise ValueError(f"unsafe frozen audio path for {row['id']}: {rel}")
        expected_path = out / rel
        expected_path.parent.mkdir(parents=True, exist_ok=True)

    unresolved = set(target_by_id)
    completed = set()
    candidate_downloads = 0
    source_sample_rates: dict[str, int] = {}
    rows_scanned = 0
    pages_scanned = 0
    total_rows: int | None = None
    partial = False

    viewer_access_method = "unknown"
    with requests.Session() as session:
        for data in iter_dataset_pages(session, test_speakers):
            if total_rows is None:
                total_rows = int(data.get("num_rows_total") or 0)
                partial = bool(data.get("partial", False))
                viewer_access_method = str(data.get("access_method") or "unknown")
                if total_rows <= 0:
                    raise ValueError("dataset viewer reported no matching rows")
                if partial:
                    raise ValueError("dataset viewer marks this split partial; refusing incomplete audio lookup")
            batch = data["rows"]
            pages_scanned += 1
            rows_scanned += len(batch)
            for entry in batch:
                row = entry.get("row") or {}
                speaker = str(row.get("speaker_id") or "")
                if speaker not in test_speakers:
                    continue
                transcript = row.get("text")
                if not isinstance(transcript, str):
                    continue
                candidates = targets_by_key.get((speaker, transcript), [])
                if not candidates:
                    continue
                raw_declared = row.get("audio_chunk_duration")
                try:
                    declared_duration = float(raw_declared)
                except (TypeError, ValueError):
                    declared_duration = None

                plausible = [
                    target for target in candidates
                    if target["id"] in unresolved
                    and (
                        declared_duration is None
                        or abs(float(target["duration"]) - declared_duration)
                           <= max(0.25, float(target["duration"]) * 0.01)
                    )
                ]
                if not plausible:
                    continue

                src = audio_src(row.get("audio_path"))
                audio = download_bytes(session, src)
                candidate_downloads += 1
                digest = hashlib.sha256(audio).hexdigest()
                sample_id = f"bhojpuri-{digest[:20]}"
                if sample_id not in unresolved:
                    continue
                target = target_by_id[sample_id]
                if target["speaker_id"] != speaker or target["text"] != transcript:
                    raise ValueError(f"sample ID matched but speaker/reference differed for {sample_id}")
                wav_duration, sample_rate = wav_duration_and_rate(audio)
                expected_duration = float(target["duration"])
                if abs(wav_duration - expected_duration) > max(0.25, expected_duration * 0.01):
                    raise ValueError(
                        f"WAV duration mismatch for {sample_id}: "
                        f"{wav_duration:.4f}s vs {expected_duration:.4f}s"
                    )
                # Preserve the original bytes exactly: the frozen sample ID is
                # content-addressed from this WAV. Create a separate model-input
                # copy because transcribe.cpp requires 16 kHz mono PCM.
                rel = Path(str(target["audio_filepath"]))
                dest = out / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                source_rel = Path("source_audio") / f"{sample_id}.wav"
                source_dest = out / source_rel
                source_dest.parent.mkdir(parents=True, exist_ok=True)
                source_dest.write_bytes(audio)

                proc = subprocess.run(
                    [
                        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(source_dest),
                        "-map_metadata", "-1",
                        "-ac", "1", "-ar", "16000",
                        "-c:a", "pcm_s16le",
                        str(dest),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"ffmpeg resampling failed for {sample_id}: {proc.stderr[-2000:]}"
                    )
                with wave.open(str(dest), "rb") as converted:
                    if converted.getnframes() <= 0 or converted.getframerate() != 16000 or converted.getnchannels() != 1:
                        raise ValueError(f"converted WAV is not 16 kHz mono PCM for {sample_id}")
                    converted_duration = converted.getnframes() / converted.getframerate()
                if abs(converted_duration - expected_duration) > max(0.25, expected_duration * 0.01):
                    raise ValueError(
                        f"resampled WAV duration mismatch for {sample_id}: "
                        f"{converted_duration:.4f}s vs {expected_duration:.4f}s"
                    )

                target["source_audio_filepath"] = source_rel.as_posix()
                target["audio_sha256"] = digest
                target["source_sample_rate"] = sample_rate
                target["audio_preprocessing"] = "ffmpeg PCM S16LE, mono, 16000 Hz; original source bytes preserved separately"
                source_sample_rates[str(sample_rate)] = source_sample_rates.get(str(sample_rate), 0) + 1
                unresolved.remove(sample_id)
                completed.add(sample_id)

            offset += len(batch)
            if pages_scanned % 20 == 0 or not unresolved:
                print(
                    f"pages={pages_scanned} rows_scanned={rows_scanned}/{total_rows} "
                    f"matched={len(completed)}/{len(targets)} candidate_audio_downloads={candidate_downloads}",
                    flush=True,
                )
            if not batch:
                break
            if not unresolved:
                break

    if unresolved:
        missing = sorted(unresolved)
        raise RuntimeError(
            f"could not retrieve {len(missing)} frozen test WAVs from the public dataset viewer; "
            f"first IDs: {missing[:10]}. Scanned {rows_scanned}/{total_rows} rows."
        )

    manifest_out = out / "test_manifest.jsonl"
    with manifest_out.open("w", encoding="utf-8") as handle:
        for row in targets:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    metadata = {
        "status": "FROZEN_TEST_AUDIO_RETRIEVED",
        "dataset": DATASET,
        "config": CONFIG,
        "split": SPLIT,
        "dataset_viewer_rows_scanned": rows_scanned,
        "dataset_viewer_total_rows": total_rows,
        "dataset_viewer_partial": partial,
        "dataset_viewer_access_method": viewer_access_method,
        "dataset_viewer_total_rows_scope": "target speakers only" if viewer_access_method == "filter" else "full dataset split",
        "target_speaker_count": len(test_speakers),
        "pages_scanned": pages_scanned,
        "frozen_test_samples": len(targets),
        "original_audio_files_sha_verified": len(completed),
        "resampled_inference_files_verified": len(completed),
        "original_sample_rate_distribution_hz": source_sample_rates,
        "candidate_audio_downloads": candidate_downloads,
        "test_speakers": len(test_speakers),
        "pilot_speakers": len(pilot_speakers),
        "pilot_test_speaker_overlap": 0,
        "id_verification": "SHA256(WAV bytes) prefix must equal frozen bhojpuri-<first20hex> ID",
        "reference_and_speaker_verification": "exact text and speaker_id equality against frozen test manifest",
        "inference_audio_format": "PCM S16LE, mono, 16000 Hz",
        "preprocessing": "ffmpeg resampling/downmix; original WAV bytes retained and SHA-256 checked before conversion",
        "audio_included_in_final_artifact": False,
    }
    (out / "audio_fetch_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
