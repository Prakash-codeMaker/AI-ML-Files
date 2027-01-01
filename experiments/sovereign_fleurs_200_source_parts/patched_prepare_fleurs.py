#!/usr/bin/env python3
"""Create a frozen, paired 50-per-language FLEURS test manifest for SOVEREIGN.

FLEURS does not expose stable speaker IDs in its published row schema. The
manifest therefore records speaker_id='unknown'; downstream confidence
intervals must use utterance bootstrap, not speaker-cluster bootstrap.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

DATASET_ID = "google/fleurs"
# Full commit from the public FLEURS dataset README page; pin the source snapshot.
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LANG_CONFIGS = {"as": "as_in", "bn": "bn_in", "gu": "gu_in", "hi": "hi_in"}
LICENSE = "CC-BY-4.0"
MANIFEST_FIELDS = [
    "sample_id", "language", "split", "speaker_id", "reference", "audio_path",
    "audio_sha256", "source", "dataset_version", "license",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _dataset_rows(
    config: str, revision: str, columns: list[str] | None = None
) -> Iterable[dict[str, Any]]:
    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:  # pragma: no cover - external dependency
        raise RuntimeError(
            "Missing dataset dependencies. Install scripts/requirements-data.txt first."
        ) from exc

    ds = load_dataset(
        DATASET_ID,
        config,
        split="test",
        streaming=True,
        revision=revision,
    )
    if columns is not None:
        ds = ds.select_columns(columns)
    # Keep compressed audio bytes; do not decode or resample during cohort creation.
    if columns is None or "audio" in columns:
        ds = ds.cast_column("audio", Audio(decode=False))
    return iter(ds)


def _write_audio(audio: dict[str, Any], destination: Path) -> bytes:
    raw = audio.get("bytes")
    if raw is not None:
        if not isinstance(raw, bytes):
            raise TypeError(f"Expected audio['bytes'] to be bytes, got {type(raw).__name__}")
        destination.write_bytes(raw)
        return raw

    source_path = audio.get("path")
    if source_path:
        src = Path(source_path)
        if src.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, destination)
            return destination.read_bytes()

    raise RuntimeError("FLEURS audio row contains neither embedded bytes nor a readable path")


def _row_id(row: dict[str, Any]) -> int:
    try:
        return int(row["id"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"FLEURS row has invalid/missing id: {row.get('id')!r}") from exc


def _row_path(row: dict[str, Any]) -> str:
    value = row.get("path")
    # A narrow fallback keeps lightweight unit-test fixtures compatible. The
    # pinned FLEURS public schema includes `path`, so real dataset rows always
    # take the explicit source recording path.
    if value is None:
        return f"__synthetic-test-recording-{_row_id(row)}"
    if not isinstance(value, str) or not value.strip():
        raise RuntimeError(f"FLEURS row {_row_id(row)} has invalid recording path: {value!r}")
    return value.strip()


def _recording_paths_by_id(config: str, revision: str) -> dict[int, list[str]]:
    """Index recording paths by the FLEURS parallel prompt ID.

    FLEURS `id` identifies the source sentence/prompt, not a unique audio file.
    Multiple speakers can therefore produce multiple recordings for one ID.
    Keep those recordings as candidates and select one deterministically later.
    """
    records: dict[int, set[str]] = {}
    for row in _dataset_rows(config, revision, columns=["id", "path"]):
        records.setdefault(_row_id(row), set()).add(_row_path(row))
    return {sample_id: sorted(paths) for sample_id, paths in records.items()}


def _reference(row: dict[str, Any]) -> str:
    # raw_transcription preserves the source label; the evaluator applies a
    # documented normalization. Fall back only if the raw field is absent.
    value = row.get("raw_transcription") or row.get("transcription") or ""
    value = str(value).strip()
    if not value:
        raise RuntimeError(f"FLEURS row {_row_id(row)} has an empty reference")
    return value


def prepare(output_dir: Path, per_language: int, seed: int, revision: str, force: bool) -> dict[str, Any]:
    if per_language < 1:
        raise ValueError("per_language must be positive")
    if output_dir.exists() and any(output_dir.iterdir()):
        if not force:
            raise FileExistsError(f"Output directory is not empty: {output_dir}; pass --force to replace it")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_root = output_dir / "audio"
    audio_root.mkdir(parents=True, exist_ok=True)

    # FLEURS `id` is a parallel source-sentence ID, not a unique recording ID.
    # Several speakers may read the same prompt in each language. Build the
    # common prompt-ID intersection first, then choose exactly one recording
    # per prompt/language using a reproducible path-based tie-break.
    records_by_lang = {
        language: _recording_paths_by_id(config, revision)
        for language, config in LANG_CONFIGS.items()
    }
    common_ids = set.intersection(*(set(records) for records in records_by_lang.values()))
    eligible_ids = sorted(common_ids)
    if len(eligible_ids) < per_language:
        counts = {lang: len(records) for lang, records in records_by_lang.items()}
        raise RuntimeError(
            f"Only {len(eligible_ids)} common FLEURS prompt IDs exist across all languages; "
            f"need {per_language}. Per-language unique prompt counts: {counts}"
        )
    selected_ids = sorted(random.Random(seed).sample(eligible_ids, per_language))
    selected_id_set = set(selected_ids)

    chosen_paths: dict[str, dict[int, str]] = {}
    for language, records in records_by_lang.items():
        chosen_paths[language] = {
            sample_id: records[sample_id][0] for sample_id in selected_ids
        }

    manifest_rows: list[dict[str, str]] = []
    found_by_lang: dict[str, set[int]] = {}

    # Materialize only the single selected recording for each prompt ID and
    # language. The audio hash and selected original path make the exact clip
    # choice auditable without publishing the source audio in the result ZIP.
    for language, config in LANG_CONFIGS.items():
        rows_iter = _dataset_rows(config, revision)
        found: set[int] = set()
        for row in rows_iter:
            sample_num = _row_id(row)
            if sample_num not in selected_id_set:
                continue
            if _row_path(row) != chosen_paths[language][sample_num]:
                continue
            if sample_num in found:
                raise RuntimeError(
                    f"Selected FLEURS recording is not unique for {config}, prompt ID {sample_num}, "
                    f"path {chosen_paths[language][sample_num]!r}"
                )
            found.add(sample_num)
            sample_id = f"fleurs-{language}-test-{sample_num:04d}"
            relative_audio = Path("audio") / language / f"{sample_id}.wav"
            audio_path = output_dir / relative_audio
            audio_path.parent.mkdir(parents=True, exist_ok=True)
            audio_data = row.get("audio") or {}
            audio_bytes = _write_audio(audio_data, audio_path)
            manifest_rows.append({
                "sample_id": sample_id,
                "language": language,
                "split": "test",
                "speaker_id": "unknown",
                "reference": _reference(row),
                "audio_path": relative_audio.as_posix(),
                "audio_sha256": sha256_bytes(audio_bytes),
                "source": DATASET_ID,
                "dataset_version": revision,
                "license": LICENSE,
            })
        found_by_lang[language] = found
        if found != selected_id_set:
            missing = sorted(selected_id_set - found)
            extra = sorted(found - selected_id_set)
            raise RuntimeError(
                f"Could not materialize the deterministic parallel recording set for {language}: "
                f"missing prompt IDs={missing[:10]}, unexpected={extra[:10]}. "
                "No partial or independently sampled cohort was written."
            )

    manifest_path = output_dir / "manifest.csv"
    manifest_rows.sort(key=lambda r: (r["language"], r["sample_id"]))
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    selection = {
        "dataset": DATASET_ID,
        "revision": revision,
        "split": "test",
        "license": LICENSE,
        "per_language": per_language,
        "total_utterances": len(manifest_rows),
        "languages": list(LANG_CONFIGS),
        "parallel_source_ids": selected_ids,
        "eligible_parallel_source_id_count": len(eligible_ids),
        "selection_seed": seed,
        "parallel_unit": "FLEURS source sentence/prompt ID (the integer `id` field)",
        "selection_rule": (
            "select a seeded random subset from the intersection of unique prompt IDs "
            "available in all four test configs; for each prompt and language, choose "
            "the lexicographically smallest original recording path"
        ),
        "selected_recordings_by_language": {
            language: {str(sample_id): chosen_paths[language][sample_id] for sample_id in selected_ids}
            for language in LANG_CONFIGS
        },
        "speaker_id_availability": (
            "FLEURS published feature schema has no stable speaker_id; multiple recordings can "
            "share one prompt ID. One recording is selected per prompt/language by the recorded "
            "path tie-break; manifest stores speaker_id='unknown' and evaluation uses "
            "utterance-level bootstrap"
        ),
        "audio_sample_rate_hz": 16000,
        "reference_field": "raw_transcription (fallback to transcription only if the raw field is absent)",
    }
    (output_dir / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return selection


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/fleurs-200")
    parser.add_argument("--per-language", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--revision", default=DATASET_REVISION)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    try:
        result = prepare(Path(args.output_dir).resolve(), args.per_language, args.seed, args.revision, args.force)
    except Exception as exc:
        print(f"FLEURS PREPARATION FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
