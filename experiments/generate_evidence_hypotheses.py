#!/usr/bin/env python3
"""Generate private, matched candidate hypotheses for the SOVEREIGN CPU router.

This runner expects the local sovereign_fast inference package from the
competitive research branch. It reads only approved local TRAIN and DEV
manifests, rejects TEST/pseudo references, never calls hosted APIs, and writes
candidate text only to a protected local JSONL file.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

LANGUAGES = ("assamese", "bengali", "hindi", "odia")
LANGUAGE_ALIASES = {
    "as": "assamese", "assamese": "assamese",
    "bn": "bengali", "bengali": "bengali",
    "hi": "hindi", "hindi": "hindi",
    "or": "odia", "odia": "odia", "oriya": "odia",
}
SPEAKER_RE = re.compile(r"^[0-9a-fA-F]{64}$")
CANDIDATES = {
    "indicconformer-rnnt": {"system_id": "indicconformer_rnnt", "kind": "indicconformer", "decoder": "rnnt"},
    "indicconformer-ctc": {"system_id": "indicconformer_ctc", "kind": "indicconformer", "decoder": "ctc"},
    "pravega-beam": {"system_id": "pravega_beam", "kind": "pravega", "decoder": "beam"},
    "pravega-greedy": {"system_id": "pravega_greedy", "kind": "pravega", "decoder": "greedy"},
    "sravaani-1.5": {"system_id": "sravaani_15", "kind": "sravaani", "decoder": "greedy"},
}


class GenerationError(ValueError):
    pass


def load_engine_module():
    try:
        from sovereign_fast import transcribe as engine
    except ImportError as exc:
        raise GenerationError(
            "The local sovereign_fast inference package is not present. "
            "Use this runner with the SOVEREIGN competitive research branch "
            "that contains sovereign_fast/transcribe.py; do not replace it "
            "with an unpinned model implementation."
        ) from exc
    return engine


def normalize_source_row(row: dict[str, Any], line: int) -> dict[str, Any]:
    required = (
        "clip_id", "language", "split", "speaker_hmac", "reference_gold",
        "reference_source", "audio_path",
    )
    missing = [key for key in required if key not in row or row[key] is None]
    if missing:
        raise GenerationError(f"line {line}: missing required field(s): {', '.join(missing)}")

    language_raw = str(row["language"]).strip().lower()
    language = LANGUAGE_ALIASES.get(language_raw)
    if language not in LANGUAGES:
        raise GenerationError(f"line {line}: unsupported language {language_raw!r}")

    split = str(row["split"]).strip().lower()
    if split == "test":
        raise GenerationError(f"line {line}: TEST rows are forbidden")
    if split not in {"train", "dev"}:
        raise GenerationError(f"line {line}: split must be train or dev")

    speaker_hmac = str(row["speaker_hmac"]).strip().lower()
    if not SPEAKER_RE.fullmatch(speaker_hmac):
        raise GenerationError(f"line {line}: speaker_hmac must be a 64-character HMAC-SHA256")

    recording_hmac = row.get("recording_hmac")
    if recording_hmac is not None:
        recording_hmac = str(recording_hmac).strip().lower()
        if not SPEAKER_RE.fullmatch(recording_hmac):
            raise GenerationError(f"line {line}: recording_hmac must be a 64-character HMAC-SHA256")

    reference = row["reference_gold"]
    if not isinstance(reference, str) or not reference.strip():
        raise GenerationError(f"line {line}: reference_gold must be non-empty human text")
    if str(row["reference_source"]).strip().lower() != "gold":
        raise GenerationError(f"line {line}: reference_source must be human gold")

    clip_id = str(row["clip_id"]).strip()
    if not clip_id:
        raise GenerationError(f"line {line}: clip_id must be non-empty")

    audio_path = Path(str(row["audio_path"])).expanduser()
    if not audio_path.is_file():
        raise FileNotFoundError(f"line {line}: local audio file does not exist")
    domain = str(row.get("domain", "unknown")).strip().lower() or "unknown"
    allowed_domains = {"read", "extempore", "conversation", "code_mixed", "telephony", "noisy", "broadcast_news", "unknown"}
    if domain not in allowed_domains:
        raise GenerationError(f"line {line}: unsupported domain; use the controlled domain vocabulary")
    duration = row.get("duration_seconds")
    if duration is not None:
        if isinstance(duration, bool):
            raise GenerationError(f"line {line}: duration_seconds must be numeric")
        try:
            duration = float(duration)
        except (TypeError, ValueError) as exc:
            raise GenerationError(f"line {line}: duration_seconds must be numeric") from exc
        if not math.isfinite(duration) or not 0.05 <= duration <= 3600.0:
            raise GenerationError(f"line {line}: duration_seconds is outside the accepted range")

    # Segment manifests may point multiple rows at one source recording. These
    # offsets are measured in seconds against the resampled 16 kHz waveform.
    start_value = row.get("audio_start_seconds", row.get("start_seconds"))
    end_value = row.get("audio_end_seconds", row.get("end_seconds"))
    if (start_value is None) != (end_value is None):
        raise GenerationError(f"line {line}: both segment start and end seconds are required")
    segment_start = segment_end = None
    if start_value is not None:
        if isinstance(start_value, bool) or isinstance(end_value, bool):
            raise GenerationError(f"line {line}: segment offsets must be numeric")
        try:
            segment_start = float(start_value)
            segment_end = float(end_value)
        except (TypeError, ValueError) as exc:
            raise GenerationError(f"line {line}: segment offsets must be numeric") from exc
        if (not math.isfinite(segment_start) or not math.isfinite(segment_end)
                or segment_start < 0.0 or segment_end <= segment_start
                or segment_end > 3600.0):
            raise GenerationError(f"line {line}: invalid segment time range")
        segment_duration = segment_end - segment_start
        if duration is not None and abs(duration - segment_duration) > max(0.02, 0.01 * segment_duration):
            raise GenerationError(f"line {line}: duration_seconds does not match segment offsets")
        duration = segment_duration

    clean = {
        "clip_id": clip_id,
        "language": language,
        "split": split,
        "speaker_hmac": speaker_hmac,
        "reference_gold": reference,
        "reference_source": "gold",
        "audio_path": str(audio_path.resolve()),
        "domain": domain,
    }
    if recording_hmac is not None:
        clean["recording_hmac"] = recording_hmac
    if duration is not None:
        clean["duration_seconds"] = duration
    if segment_start is not None:
        clean["audio_start_seconds"] = segment_start
        clean["audio_end_seconds"] = segment_end
    if row.get("snr_db") is not None:
        try:
            snr = float(row["snr_db"])
        except (TypeError, ValueError) as exc:
            raise GenerationError(f"line {line}: snr_db must be numeric") from exc
        if not math.isfinite(snr) or not -20.0 <= snr <= 80.0:
            raise GenerationError(f"line {line}: snr_db is outside the accepted finite range")
        clean["snr_db"] = snr
    return clean


def load_source_manifest(path: Path) -> list[dict[str, Any]]:
    rows = []
    seen = set()
    speakers = {"train": {lang: set() for lang in LANGUAGES},
                "dev": {lang: set() for lang in LANGUAGES}}
    recording_splits: dict[str, str] = {}
    recording_hmac_splits: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise GenerationError(f"line {line}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise GenerationError(f"line {line}: each record must be a JSON object")
            clean = normalize_source_row(row, line)
            key = (clean["language"], clean["clip_id"])
            if key in seen:
                raise GenerationError(f"line {line}: duplicate clip_id within language")
            seen.add(key)
            speakers[clean["split"]][clean["language"]].add(clean["speaker_hmac"])
            # Every segment from one physical source recording must stay in a
            # single partition, even when different speakers appear in it.
            recording_path = clean["audio_path"]
            previous_split = recording_splits.setdefault(recording_path, clean["split"])
            if previous_split != clean["split"]:
                raise GenerationError(
                    f"line {line}: source recording leakage between TRAIN and DEV"
                )
            recording_hmac = clean.get("recording_hmac")
            if recording_hmac is not None:
                hmac_previous_split = recording_hmac_splits.setdefault(
                    recording_hmac, clean["split"]
                )
                if hmac_previous_split != clean["split"]:
                    raise GenerationError(
                        f"line {line}: source recording HMAC leakage between TRAIN and DEV"
                    )
            rows.append(clean)

    if not rows:
        raise GenerationError("input manifest contains no rows")
    if not any(row["split"] == "train" for row in rows) or not any(row["split"] == "dev" for row in rows):
        raise GenerationError("both TRAIN and DEV rows are required")

    for language in LANGUAGES:
        if not any(row["language"] == language and row["split"] == "train" for row in rows):
            raise GenerationError(f"missing TRAIN coverage for {language}")
        if not any(row["language"] == language and row["split"] == "dev" for row in rows):
            raise GenerationError(f"missing DEV coverage for {language}")
        if speakers["train"][language] & speakers["dev"][language]:
            raise GenerationError(f"speaker leakage between TRAIN and DEV for {language}")
    return rows


def iter_clip_audio(sources: list[dict[str, Any]], engine: Any):
    """Yield each manifest segment, decoding one source recording at a time.

    The SOVEREIGN reader returns mono float32 audio at 16 kHz. Segment offsets
    are therefore sliced only after its deterministic resampling step. Sorting
    by local path lets adjacent segments reuse one decoded recording without
    keeping an entire corpus in memory.
    """
    cached_path = None
    cached_audio = None
    cached_duration = None
    cached_metadata = None
    sample_rate = 16000

    for source in sorted(sources, key=lambda item: (item["audio_path"], item["clip_id"])):
        audio_path = source["audio_path"]
        if audio_path != cached_path:
            cached_audio, cached_duration, cached_metadata = engine.read_audio(audio_path)
            cached_path = audio_path
            reported_rate = int(cached_metadata.get("sample_rate_hz", sample_rate))
            if reported_rate != sample_rate:
                raise GenerationError(
                    f"{source['clip_id']}: inference reader must return 16 kHz audio, got {reported_rate}"
                )

        start = source.get("audio_start_seconds")
        end = source.get("audio_end_seconds")
        if start is None:
            clip_audio = cached_audio
            clip_duration = float(cached_duration)
        else:
            start_index = int(round(float(start) * sample_rate))
            end_index = int(round(float(end) * sample_rate))
            if start_index < 0 or end_index <= start_index or end_index > len(cached_audio):
                raise GenerationError(
                    f"{source['clip_id']}: segment offsets exceed the decoded source recording"
                )
            clip_audio = cached_audio[start_index:end_index]
            clip_duration = len(clip_audio) / sample_rate
            if clip_duration < 0.05:
                raise GenerationError(f"{source['clip_id']}: segment is too short after sample rounding")

        expected_duration = source.get("duration_seconds")
        if expected_duration is not None:
            tolerance = (
                max(0.02, 0.01 * clip_duration)
                if start is not None
                else max(0.2, 0.02 * clip_duration)
            )
            if abs(float(expected_duration) - clip_duration) > tolerance:
                raise GenerationError(
                    f"{source['clip_id']}: manifest/audio segment duration mismatch"
                )
        yield source, clip_audio, clip_duration


def resolve_revision(engine: Any, spec: dict[str, str]) -> str:
    if spec["kind"] == "pravega":
        return str(engine.PRAVEGA_REV)
    if spec["kind"] == "indicconformer":
        return str(engine.INDICCONFORMER_REV)
    if spec["kind"] == "sravaani":
        return str(engine.SRAVAANI_REV)
    raise GenerationError(f"unsupported candidate kind {spec['kind']}")


def load_candidate(engine: Any, spec: dict[str, str], language: str,
                   threads: int, offline: bool):
    if spec["kind"] == "pravega":
        model, model_path = engine.load_pravega(language, spec["decoder"], threads, offline)
        route = {"backend": "pravega", "decoder": spec["decoder"], "language": language}
    elif spec["kind"] == "indicconformer":
        model, model_path = engine.load_indicconformer_int8(spec["decoder"], threads, offline)
        route = {"backend": "indicconformer_int8", "decoder": spec["decoder"], "language": language}
    elif spec["kind"] == "sravaani":
        if language not in engine.SRAVAANI_LANGUAGES:
            return None, None, None
        model, model_path = engine.load_sravaani(threads, offline)
        route = {"backend": "sravaani_int8", "decoder": "greedy", "language": language}
    else:
        raise GenerationError(f"unsupported candidate kind {spec['kind']}")
    return model, route, model_path


def generate_hypotheses(rows: list[dict[str, Any]], engine: Any,
                        candidate_names: list[str], threads: int = 2,
                        offline: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if threads < 1 or threads > 64:
        raise GenerationError("threads must be in [1, 64]")
    if not candidate_names or len(set(candidate_names)) != len(candidate_names):
        raise GenerationError("at least one unique candidate must be selected")
    unknown = sorted(set(candidate_names) - set(CANDIDATES))
    if unknown:
        raise GenerationError("unknown candidate(s): " + ", ".join(unknown))

    output_rows = []
    row_map = {}
    for source in rows:
        item = {key: value for key, value in source.items() if key != "audio_path"}
        item["hypotheses"] = []
        output_rows.append(item)
        row_map[(source["language"], source["clip_id"])] = item

    counts = {}
    model_revisions = {}
    for candidate_name in candidate_names:
        spec = CANDIDATES[candidate_name]
        revision = resolve_revision(engine, spec)
        if not revision:
            raise GenerationError(f"{candidate_name}: model revision is not pinned")
        model_revisions[spec["system_id"]] = revision
        candidate_count = 0

        # IndicConformer is a shared four-language model; load it once.
        if spec["kind"] == "indicconformer":
            model, model_path = engine.load_indicconformer_int8(spec["decoder"], threads, offline)
            try:
                for source, audio, duration in iter_clip_audio(rows, engine):
                    output_item = row_map[(source["language"], source["clip_id"])]
                    existing_duration = output_item.get("duration_seconds")
                    if existing_duration is not None and abs(float(existing_duration) - float(duration)) > 0.01:
                        raise GenerationError(f"{source['clip_id']}: candidate preprocessing duration drift")
                    output_item["duration_seconds"] = float(duration)
                    route = {
                        "backend": "indicconformer_int8",
                        "decoder": spec["decoder"],
                        "language": source["language"],
                    }
                    text, elapsed, _ = engine.transcribe_one(model, route, audio, duration)
                    row_map[(source["language"], source["clip_id"])]["hypotheses"].append({
                        "system_id": spec["system_id"],
                        "model_revision": revision,
                        "text": str(text),
                        "latency_ms": round(float(elapsed) * 1000.0, 3),
                    })
                    candidate_count += 1
            finally:
                del model
        else:
            for language in LANGUAGES:
                language_rows = [row for row in rows if row["language"] == language]
                if not language_rows:
                    continue
                model, route, model_path = load_candidate(
                    engine, spec, language, threads, offline
                )
                if model is None:
                    continue
                try:
                    for source, audio, duration in iter_clip_audio(language_rows, engine):
                        output_item = row_map[(source["language"], source["clip_id"])]
                        existing_duration = output_item.get("duration_seconds")
                        if existing_duration is not None and abs(float(existing_duration) - float(duration)) > 0.01:
                            raise GenerationError(f"{source['clip_id']}: candidate preprocessing duration drift")
                        output_item["duration_seconds"] = float(duration)
                        route_for_row = {**route, "language": source["language"]}
                        text, elapsed, _ = engine.transcribe_one(
                            model, route_for_row, audio, duration
                        )
                        row_map[(source["language"], source["clip_id"])]["hypotheses"].append({
                            "system_id": spec["system_id"],
                            "model_revision": revision,
                            "text": str(text),
                            "latency_ms": round(float(elapsed) * 1000.0, 3),
                        })
                        candidate_count += 1
                finally:
                    del model

        counts[spec["system_id"]] = candidate_count

    # Every row needs two hypotheses; the router will do the stronger detailed checks.
    for row in output_rows:
        if len(row["hypotheses"]) < 2:
            raise GenerationError(
                f"{row['language']}/{row['split']}: fewer than two supported candidates; "
                "do not fabricate a missing model output"
            )
    summary = {
        "status": "completed",
        "clips": len(output_rows),
        "clips_by_language_split": {
            f"{language}/{split}": sum(
                1 for row in output_rows
                if row["language"] == language and row["split"] == split
            )
            for language in LANGUAGES for split in ("train", "dev")
        },
        "candidate_counts": counts,
        "candidate_revisions": model_revisions,
        "publisher_test_accessed": False,
        "hosted_api_calls": 0,
        "gpu_requested": False,
        "private_hypotheses_written": True,
        "output_contains_transcripts_and_speaker_hmacs": True,
        "notice": "Keep output JSONL on protected local storage; never commit/upload it.",
    }
    return output_rows, summary


def _atomic_write(path: Path, writer) -> None:
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise GenerationError("output destinations must not be symbolic links")
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            writer(handle)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    def writer(handle):
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    _atomic_write(path, writer)


def write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    def writer(handle):
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    _atomic_write(path, writer)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Private TRAIN/DEV source manifest with audio_path, gold reference and speaker HMAC")
    parser.add_argument("--output", type=Path, required=True,
                        help="Private candidate-hypothesis JSONL; contains transcripts and speaker HMACs")
    parser.add_argument("--summary", type=Path, required=True,
                        help="Aggregate-only JSON summary")
    parser.add_argument("--candidates", nargs="+",
                        choices=tuple(CANDIDATES), default=["indicconformer-rnnt", "pravega-beam"])
    parser.add_argument("--threads", type=int, default=min(2, os.cpu_count() or 1))
    parser.add_argument("--offline", action="store_true",
                        help="Use cached model files only; do not download model weights")
    args = parser.parse_args()

    source_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    summary_path = args.summary.expanduser().resolve()
    if len({source_path, output_path, summary_path}) != 3:
        parser.error("input, output and summary paths must be distinct")
    if source_path == output_path or source_path == summary_path:
        parser.error("output and summary must not overwrite the source manifest")

    try:
        rows = load_source_manifest(source_path)
        engine = load_engine_module()
        output_rows, summary = generate_hypotheses(
            rows, engine, args.candidates, threads=args.threads, offline=args.offline
        )
        write_jsonl_atomic(output_path, output_rows)
        write_json_atomic(summary_path, summary)
    except (OSError, GenerationError, ValueError, RuntimeError, ImportError) as exc:
        print(f"EVIDENCE HYPOTHESIS GENERATION FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
