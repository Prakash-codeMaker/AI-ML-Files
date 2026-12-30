#!/usr/bin/env python3
"""Prepare a small, speaker-balanced IndicVoices archive sample for TinyASR.

Reads only official TRAIN recording sidecars and their paired source audio.
It writes private local JSONL manifests and transcoded mono 16 kHz WAV clips.
It never reads VALID/TEST folders, stores raw speaker IDs, or overwrites output.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import hmac
import json
import math
import os
import shutil
import subprocess
import tempfile
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

LANGUAGES = {
    "assamese": "Assamese",
    "bengali": "Bengali",
    "hindi": "Hindi",
    "odia": "Odia",
}
LANG_CODES = {"assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or"}
ARCHIVE_VERSIONS = {"v1", "v2", "v3", "v4", "v5"}
SAMPLE_RATE = 16000


@dataclass(frozen=True)
class Segment:
    language: str
    source_audio: Path
    source_relative: str
    segment_index: int
    start: float
    duration: float
    text: str
    source_text: str
    eou_marker_added: bool
    speaker_hmac: str
    scenario: str
    task_name: str
    archive_revision: str
    cut_id: str
    speaker_rank: int
    clip_rank: int


def _hmac_int(secret: str, namespace: str, value: str) -> int:
    payload = f"{namespace}|{value}".encode("utf-8")
    digest = hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()
    return int.from_bytes(digest, "big")


def _speaker_digest(language: str, speaker_id: Any, secret: str) -> str:
    source_id = str(speaker_id or "").strip()
    if not source_id:
        raise ValueError("recording sidecar has no speaker_id")
    payload = f"IndicVoices|{language}|{source_id}".encode("utf-8")
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def _safe_category(value: Any) -> str:
    value = str(value or "").strip()
    return value[:120] if value else "<missing>"


def format_v5_training_target(value: Any) -> tuple[str, str, bool]:
    """Keep the normalized source text and append v5's EOU marker exactly once."""
    source_text = " ".join(str(value or "").replace("\\r", " ").replace("\\n", " ").split())
    if not source_text:
        raise ValueError("normalized transcript is empty")
    marker_added = not source_text.endswith('"')
    target_text = source_text if not marker_added else source_text + '"'
    return source_text, target_text, marker_added


def _find_train_sidecars(root: Path, language: str) -> Iterator[Path]:
    """Enumerate only <Language>/v1..v5/train; never list valid/test trees."""
    expected = LANGUAGES[language].casefold()
    language_dirs = [
        item for item in root.iterdir()
        if item.is_dir() and item.name.casefold() == expected
    ]
    for language_dir in sorted(language_dirs):
        if language_dir.is_symlink():
            raise ValueError(f"symlinked language directory is not allowed: {language_dir.name}")
        for version in sorted(ARCHIVE_VERSIONS):
            version_dir = language_dir / version
            if version_dir.is_symlink():
                raise ValueError(f"symlinked archive-version directory is not allowed: {version_dir}")
            train_dir = version_dir / "train"
            if not train_dir.exists():
                continue
            if train_dir.is_symlink():
                raise ValueError(f"symlinked TRAIN directory is not allowed: {train_dir}")
            for path in sorted(train_dir.rglob("*.json")):
                yield path


def scan_and_select(
    root: Path,
    *,
    language: str,
    secret: str,
    speakers_per_language: int,
    clips_per_speaker: int,
    min_duration: float,
    max_duration: float,
) -> tuple[list[Segment], dict[str, int]]:
    if language not in LANGUAGES:
        raise ValueError(f"unsupported language: {language}")
    if len(secret.encode("utf-8")) < 32:
        raise ValueError("speaker HMAC key must contain at least 32 UTF-8 bytes")
    if speakers_per_language < 1 or clips_per_speaker < 1:
        raise ValueError("speaker and clip caps must be positive")
    if (
        not math.isfinite(min_duration)
        or not math.isfinite(max_duration)
        or min_duration <= 0
        or max_duration < min_duration
    ):
        raise ValueError("invalid duration bounds")

    root = root.resolve(strict=True)
    stats: Counter[str] = Counter()
    # Keep only the best K segment candidates for every encountered speaker.
    per_speaker: dict[str, list[tuple[int, str, Segment]]] = {}
    speaker_ranks: dict[str, int] = {}
    versions_seen: set[str] = set()

    for sidecar in _find_train_sidecars(root, language):
        stats["sidecars_scanned"] += 1
        relative_json = sidecar.relative_to(root)
        versions_seen.update(
            part.casefold() for part in relative_json.parts if part.casefold() in ARCHIVE_VERSIONS
        )
        if sidecar.is_symlink():
            raise ValueError(f"symlinked sidecar is not allowed: {relative_json}")
        try:
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"invalid JSON sidecar under TRAIN: {relative_json}") from exc
        if not isinstance(metadata, dict):
            raise ValueError(f"sidecar root is not an object: {relative_json}")

        verbatim = metadata.get("verbatim")
        normalized = metadata.get("normalized")
        if not isinstance(verbatim, list) or not isinstance(normalized, list):
            raise ValueError(f"missing verbatim/normalized segment lists: {relative_json}")
        if len(verbatim) != len(normalized):
            raise ValueError(f"verbatim/normalized segment count mismatch: {relative_json}")

        audio_candidates = [sidecar.with_suffix(".wav"), sidecar.with_suffix(".flac")]
        audio_path = next((p for p in audio_candidates if p.is_file()), None)
        if audio_path is None:
            stats["sidecars_without_audio"] += 1
            continue
        if audio_path.is_symlink():
            raise ValueError(f"symlinked audio is not allowed: {audio_path.relative_to(root)}")
        source_relative = audio_path.relative_to(root).as_posix()

        speaker_id = metadata.get("speaker_id")
        if not str(speaker_id or "").strip():
            stats["recordings_without_speaker"] += 1
            continue
        speaker_hmac = _speaker_digest(language, speaker_id, secret)
        scenario = _safe_category(metadata.get("scenario"))
        task_name = _safe_category(metadata.get("task_name"))

        for index, (verbatim_segment, normalized_segment) in enumerate(zip(verbatim, normalized)):
            stats["segments_scanned"] += 1
            if not isinstance(verbatim_segment, dict) or not isinstance(normalized_segment, dict):
                stats["invalid_segments"] += 1
                continue
            # Match the publisher-side preprocessing exclusion for this marker.
            if verbatim_segment.get("speaker_id") == 1:
                stats["publisher_excluded_speaker_marker"] += 1
                continue
            try:
                start = float(verbatim_segment.get("start"))
                end = float(verbatim_segment.get("end"))
            except (TypeError, ValueError):
                stats["invalid_time_bounds"] += 1
                continue
            duration = end - start
            if not math.isfinite(start) or not math.isfinite(end) or start < 0 or duration <= 0:
                stats["invalid_time_bounds"] += 1
                continue
            if duration < min_duration or duration > max_duration:
                stats["duration_filtered"] += 1
                continue
            try:
                source_text, text, eou_marker_added = format_v5_training_target(
                    normalized_segment.get("text")
                )
            except ValueError:
                stats["empty_transcript"] += 1
                continue

            identity = f"{source_relative}|{index}"
            cut_id = f"iv-{LANG_CODES[language]}-{hashlib.sha256(identity.encode()).hexdigest()[:24]}"
            speaker_rank = _hmac_int(
                secret, "indicvoices-speaker-v1", f"{language}|{speaker_hmac}"
            )
            clip_rank = _hmac_int(
                secret, "indicvoices-clip-v1", f"{language}|{speaker_hmac}|{identity}"
            )
            candidate = Segment(
                language=language,
                source_audio=audio_path,
                source_relative=source_relative,
                segment_index=index,
                start=start,
                duration=duration,
                text=text,
                source_text=source_text,
                eou_marker_added=eou_marker_added,
                speaker_hmac=speaker_hmac,
                scenario=scenario,
                task_name=task_name,
                archive_revision="archive-" + next(
                    part.casefold() for part in relative_json.parts
                    if part.casefold() in ARCHIVE_VERSIONS
                ),
                cut_id=cut_id,
                speaker_rank=speaker_rank,
                clip_rank=clip_rank,
            )
            stats["eligible_segments"] += 1
            if speaker_hmac not in per_speaker:
                per_speaker[speaker_hmac] = []
                speaker_ranks[speaker_hmac] = speaker_rank
            # Heap root is the largest rank (stored as negative); retain smallest.
            entry = (-clip_rank, cut_id, candidate)
            heap = per_speaker[speaker_hmac]
            if len(heap) < clips_per_speaker:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)

    chosen_speakers = sorted(
        per_speaker,
        key=lambda digest: (speaker_ranks[digest], digest),
    )[:speakers_per_language]
    selected: list[Segment] = []
    for digest in chosen_speakers:
        selected.extend(entry[2] for entry in per_speaker[digest])
    selected.sort(key=lambda item: (item.speaker_hmac, item.cut_id))

    stats["eligible_speakers"] = len(per_speaker)
    stats["selected_speakers"] = len(chosen_speakers)
    stats["selected_segments"] = len(selected)
    stats["archive_versions_seen"] = sorted(versions_seen)
    return selected, dict(stats)


def _assert_private_output(output_dir: Path, source_root: Path) -> None:
    output = output_dir.resolve()
    source = source_root.resolve()
    if output == source or source in output.parents:
        raise ValueError("output directory must not be inside the source archive tree")
    repository_root = Path(__file__).resolve().parents[1]
    if output == repository_root or repository_root in output.parents:
        raise ValueError("refusing to write transcripts/audio inside the Git repository")


def _transcode_segment(
    ffmpeg: str,
    segment: Segment,
    destination: Path,
) -> tuple[str, float]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(segment.source_audio),
        "-ss", f"{segment.start:.6f}",
        "-t", f"{segment.duration:.6f}",
        "-map", "0:a:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
        "-c:a", "pcm_s16le", "-f", "wav", str(destination),
    ]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=600)
    with wave.open(str(destination), "rb") as wav:
        channels = wav.getnchannels()
        sample_rate = wav.getframerate()
        sample_width = wav.getsampwidth()
        frames = wav.getnframes()
    actual_duration = frames / sample_rate if sample_rate else 0.0
    if channels != 1 or sample_rate != SAMPLE_RATE or sample_width != 2:
        raise ValueError(f"converted audio failed mono/16kHz/PCM16 check: {segment.cut_id}")
    if abs(actual_duration - segment.duration) > 0.15:
        raise ValueError(f"converted segment duration differs from sidecar bounds: {segment.cut_id}")
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    return digest, actual_duration


def prepare_archive_sample(
    root: Path,
    output_dir: Path,
    *,
    secret: str,
    languages: list[str],
    speakers_per_language: int,
    clips_per_speaker: int,
    min_duration: float,
    max_duration: float,
    ffmpeg: str = "ffmpeg",
    require_all_archive_versions: bool = False,
) -> dict[str, Any]:
    root = root.resolve(strict=True)
    _assert_private_output(output_dir, root)
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists: {output_dir}")
    ffmpeg_path = shutil.which(ffmpeg)
    if not ffmpeg_path:
        raise RuntimeError("ffmpeg executable not found; install FFmpeg and retry")
    if len(set(languages)) != len(languages) or not languages:
        raise ValueError("languages must be a non-empty unique list")
    for language in languages:
        if language not in LANGUAGES:
            raise ValueError(f"unsupported language: {language}")

    plans: dict[str, list[Segment]] = {}
    summaries: dict[str, Any] = {}
    for language in languages:
        selected, stats = scan_and_select(
            root,
            language=language,
            secret=secret,
            speakers_per_language=speakers_per_language,
            clips_per_speaker=clips_per_speaker,
            min_duration=min_duration,
            max_duration=max_duration,
        )
        plans[language] = selected
        summaries[language] = stats
        if require_all_archive_versions:
            missing_versions = ARCHIVE_VERSIONS - set(stats["archive_versions_seen"])
            if missing_versions:
                raise ValueError(
                    f"{language} is missing archive versions: {', '.join(sorted(missing_versions))}"
                )
        if not selected:
            raise ValueError(f"no eligible TRAIN segments selected for {language}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent) as temp_name:
        staging = Path(temp_name)
        for language, segments in plans.items():
            manifest_path = staging / f"train_{language}.jsonl"
            with manifest_path.open("x", encoding="utf-8", newline="\n") as manifest:
                for segment in segments:
                    wav_path = staging / "audio" / language / f"{segment.cut_id}.wav"
                    audio_sha256, actual_duration = _transcode_segment(
                        ffmpeg_path, segment, wav_path
                    )
                    relative_audio = wav_path.relative_to(staging).as_posix()
                    final_audio_path = str((output_dir.resolve() / relative_audio).resolve())
                    samples = int(round(actual_duration * SAMPLE_RATE))

                    # Official TinyASR prepare_cuts.py consumes the publisher-style
                    # audio_filepath/text/duration/lang JSONL contract.
                    tinyasr_row = {
                        "audio": final_audio_path,
                        "text": segment.text,
                        "duration": round(actual_duration, 6),
                        "lang": LANG_CODES[language],
                        "samples": samples,
                        "speaker_id": segment.speaker_hmac,
                        "scenario": segment.scenario,
                        "task_name": segment.task_name,
                        "id": segment.cut_id,
                    }
                    manifest.write(json.dumps(tinyasr_row, ensure_ascii=False) + "\n")

                    # Separate privacy-preserving gold manifest for SOVEREIGN's
                    # TRAIN-only data contract and future speaker-aware audits.
                    gold_row = {
                        "audio_path": relative_audio,
                        "audio_sha256": audio_sha256,
                        "language": language,
                        "speaker_hmac": segment.speaker_hmac,
                        "split": "train",
                        "dataset_id": "ai4bharat/IndicVoices",
                        "dataset_revision": segment.archive_revision,
                        "license": "CC-BY-4.0",
                        "license_source": "https://ai4bharat.iitm.ac.in/datasets/indicvoices",
                        "duration_seconds": round(actual_duration, 6),
                        "scenario": segment.scenario,
                        "task_name": segment.task_name,
                        "text": segment.text,
                        "source_text": segment.source_text,
                        "eou_marker_added": segment.eou_marker_added,
                        "cut_id": segment.cut_id,
                    }
                    with (staging / f"gold_train_{language}.jsonl").open(
                        "a", encoding="utf-8", newline="\n"
                    ) as gold_manifest:
                        gold_manifest.write(json.dumps(gold_row, ensure_ascii=False) + "\n")

                    summaries[language].setdefault("materialized_audio_sha256", {})[segment.cut_id] = audio_sha256
                    summaries[language].setdefault("materialized_duration_seconds", {})[segment.cut_id] = round(actual_duration, 6)

        summary = {
            "status": "archive_sample_materialized",
            "source": "AI4Bharat IndicVoices full-length recording archives",
            "archive_version_note": "Per-language versions actually scanned are recorded in languages.<name>.archive_versions_seen; full archive coverage requires v1-v5.",
            "license": "CC-BY-4.0",
            "selection": {
                "source_split": "train_only",
                "languages": languages,
                "speakers_per_language_cap": speakers_per_language,
                "clips_per_speaker_cap": clips_per_speaker,
                "min_duration_seconds": min_duration,
                "max_duration_seconds": max_duration,
                "sample_rate_hz": SAMPLE_RATE,
                "channels": 1,
                "encoding": "PCM_S16LE_WAV",
                "speaker_identifiers": "HMAC only",
                "target_text_convention": "append v5 EOU double-quote marker exactly once (shared token ID 12); retain source_text separately",
            },
            "privacy": {
                "raw_speaker_ids_written": False,
                "transcripts_written_to_local_manifests": True,
                "demographics_written": False,
                "source_audio_paths_written": False,
                "valid_or_test_directories_scanned": False,
            },
            "languages": summaries,
        }
        (staging / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        staging.rename(output_dir)
    # Remove output-only hashes from console output: the local summary remains the audit record.
    return {
        "status": "archive_sample_materialized",
        "output_dir": str(output_dir.resolve()),
        "languages": {
            language: {
                key: value for key, value in summary.items()
                if key not in {"materialized_audio_sha256", "materialized_duration_seconds"}
            }
            for language, summary in summaries.items()
        },
        "publisher_valid_test_accessed": False,
        "audio_output": "mono 16 kHz PCM16 WAV",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--speaker-hmac-env", default="SOVEREIGN_SPEAKER_HMAC_KEY")
    parser.add_argument("--languages", default="assamese,bengali,hindi,odia")
    parser.add_argument("--speakers-per-language", type=int, default=64)
    parser.add_argument("--clips-per-speaker", type=int, default=8)
    parser.add_argument("--min-duration", type=float, default=1.0)
    parser.add_argument("--max-duration", type=float, default=30.0)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument(
        "--require-all-archive-versions",
        action="store_true",
        help="Fail unless v1-v5 are present for every selected language.",
    )
    args = parser.parse_args()
    secret = os.environ.get(args.speaker_hmac_env, "")
    try:
        result = prepare_archive_sample(
            args.archive_root,
            args.output_dir,
            secret=secret,
            languages=[item.strip().lower() for item in args.languages.split(",") if item.strip()],
            speakers_per_language=args.speakers_per_language,
            clips_per_speaker=args.clips_per_speaker,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            ffmpeg=args.ffmpeg,
            require_all_archive_versions=args.require_all_archive_versions,
        )
    except Exception as exc:
        raise SystemExit(f"indicvoices-archive-prepare: {exc}") from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
