#!/usr/bin/env python3
"""Build a private speaker-disjoint IndicVoices VALID evaluation pack.

Only the selected audio is materialized. Raw speaker IDs never leave process
memory; manifests contain corpus-global HMACs and references stay outside CI
artifacts. The publisher's `valid` split is used for evaluation only.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

DATASET_ID = "ai4bharat/IndicVoices"
DATASET_REVISION = "c96f9088f138cf89d419da7e8e643e1f05c00a87"
LANGUAGES = {
    "assamese": "as",
    "bengali": "bn",
    "hindi": "hi",
    "odia": "or",
}
LICENSE = "CC-BY-4.0"
LICENSE_SOURCE = "https://ai4bharat.iitm.ac.in/datasets/indicvoices"
SAMPLE_RATE = 16_000


class EvaluationPackError(RuntimeError):
    pass


def speaker_hmac(language: str, speaker_id: str, secret: str) -> str:
    if not language.strip() or not speaker_id.strip():
        raise ValueError("language and speaker_id must be non-empty")
    if len(secret.encode("utf-8")) < 32:
        raise ValueError("speaker HMAC key must contain at least 32 UTF-8 bytes")
    # Use a corpus-global HMAC (not a language-scoped HMAC) so a source
    # speaker identifier reused across language configs is excluded globally.
    payload = f"{DATASET_ID}|{speaker_id.strip()}".encode()
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def _rank(secret: str, purpose: str, language: str, value: str) -> bytes:
    payload = f"sovereign-indicvoices-eval-v1|{purpose}|{language}|{value}".encode()
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).digest()


def select_valid_rows(
    rows: Iterable[dict[str, Any]],
    *,
    language: str,
    train_speakers: set[str],
    secret: str,
    speakers_per_language: int = 32,
    clips_per_speaker: int = 2,
    min_duration: float = 1.0,
    max_duration: float = 30.0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select deterministic balanced VALID clips after excluding TRAIN speakers."""
    if language not in LANGUAGES:
        raise ValueError(f"unsupported evaluation language: {language}")
    if not train_speakers:
        raise ValueError("TRAIN speaker HMAC set is empty")
    if len(secret.encode("utf-8")) < 32:
        raise ValueError("speaker HMAC key must contain at least 32 UTF-8 bytes")
    if speakers_per_language < 20:
        raise ValueError("at least 20 held-out speakers per language are required")
    if clips_per_speaker < 1:
        raise ValueError("clips_per_speaker must be positive")
    if not (0 < min_duration < max_duration <= 30.0):
        raise ValueError("duration range must be positive and no longer than 30 seconds")

    by_speaker: dict[str, list[dict[str, Any]]] = {}
    scanned = missing_speaker = excluded_overlap_rows = invalid_rows = 0
    for raw in rows:
        scanned += 1
        speaker_id = str(raw.get("speaker_id") or "").strip()
        transcript = str(raw.get("text") or "").strip()
        try:
            duration = float(raw.get("duration") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        row_index = int(raw.get("row_index", -1))
        if not speaker_id:
            missing_speaker += 1
            continue
        if (not transcript or not math.isfinite(duration) or
                duration < min_duration or duration > max_duration or row_index < 0):
            invalid_rows += 1
            continue
        speaker_digest = speaker_hmac(language, speaker_id, secret)
        if speaker_digest in train_speakers:
            excluded_overlap_rows += 1
            continue
        candidate = {
            "row_index": row_index,
            "speaker_hmac": speaker_digest,
            "transcript": transcript,
            "duration": duration,
        }
        bucket = by_speaker.setdefault(speaker_digest, [])
        bucket.append(candidate)

    eligible = {
        speaker: sorted(
            items,
            key=lambda item: _rank(
                secret, "clip", language,
                f"{speaker}|{item['row_index']}",
            ),
        )[:clips_per_speaker]
        for speaker, items in by_speaker.items()
        if len(items) >= clips_per_speaker
    }
    chosen_speakers = sorted(
        eligible,
        key=lambda speaker: (_rank(secret, "speaker", language, speaker), speaker),
    )[:speakers_per_language]
    if len(chosen_speakers) < speakers_per_language:
        raise EvaluationPackError(
            f"{language}: only {len(chosen_speakers)} eligible speakers remain "
            f"after TRAIN overlap exclusion; {speakers_per_language} required"
        )

    selected = []
    for speaker in chosen_speakers:
        selected.extend(eligible[speaker])
    selected.sort(key=lambda item: (item["speaker_hmac"], item["row_index"]))
    summary = {
        "language": language,
        "language_code": LANGUAGES[language],
        "valid_rows_scanned": scanned,
        "valid_rows_missing_speaker": missing_speaker,
        "valid_rows_invalid_or_out_of_duration": invalid_rows,
        "valid_rows_excluded_for_train_speaker_overlap": excluded_overlap_rows,
        "eligible_nonoverlap_speakers_with_enough_clips": len(eligible),
        "selected_speakers": len(chosen_speakers),
        "clips_per_speaker": clips_per_speaker,
        "selected_clips": len(selected),
        "speaker_disjoint_from_full_train_scan": True,
    }
    return selected, summary


def _load_dataset(language: str, split: str, token: str, *, metadata_only: bool):
    from datasets import Audio, load_dataset

    dataset = load_dataset(
        DATASET_ID,
        language,
        split=split,
        revision=DATASET_REVISION,
        streaming=True,
        token=token,
    )
    if metadata_only:
        columns = ["speaker_id"] if split == "train" else ["text", "duration", "speaker_id"]
        return dataset.select_columns(columns)
    # Do not decode or write audio rows except the deterministic selected indexes.
    return dataset.cast_column("audio_filepath", Audio(decode=False))


def _read_audio_field(audio_field: Any):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    if not isinstance(audio_field, dict):
        raise EvaluationPackError("IndicVoices audio_filepath was not an audio object")
    raw = audio_field.get("bytes")
    path = audio_field.get("path")
    if raw is not None:
        audio, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    elif path and Path(str(path)).is_file():
        audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    else:
        raise EvaluationPackError("selected IndicVoices audio has neither bytes nor a local path")
    if audio.size == 0 or rate <= 0:
        raise EvaluationPackError("selected IndicVoices audio is empty or has invalid sample rate")
    mono = np.asarray(audio.mean(axis=1), dtype=np.float32)
    if int(rate) != SAMPLE_RATE:
        import math as _math
        divisor = _math.gcd(int(rate), SAMPLE_RATE)
        mono = resample_poly(
            mono, SAMPLE_RATE // divisor, int(rate) // divisor
        ).astype(np.float32)
    if mono.size < SAMPLE_RATE // 2 or not np.isfinite(mono).all():
        raise EvaluationPackError("selected audio is too short or contains non-finite samples")
    return np.ascontiguousarray(mono, dtype=np.float32)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_pack(
    *,
    output_dir: Path,
    token: str,
    speaker_secret: str,
    speakers_per_language: int = 32,
    clips_per_speaker: int = 2,
) -> dict[str, Any]:
    if not token.strip():
        raise ValueError("HF_TOKEN is required because IndicVoices is gated")
    if len(speaker_secret.encode("utf-8")) < 32:
        raise ValueError("speaker HMAC key must contain at least 32 UTF-8 bytes")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_root = output_dir / "audio"
    audio_root.mkdir()

    train_speaker_sets: dict[str, set[str]] = {}
    train_speakers_global: set[str] = set()
    train_speaker_rows: list[dict[str, str]] = []
    selected_by_language: dict[str, list[dict[str, Any]]] = {}
    diagnostics: dict[str, Any] = {}

    # Scan every language's full TRAIN speaker metadata before selecting any
    # VALID speaker. HMACs are corpus-global, so cross-language speaker-ID
    # reuse is also excluded rather than only checking within each config.
    for language in LANGUAGES:
        train_stream = _load_dataset(language, "train", token, metadata_only=True)
        train_set: set[str] = set()
        for row in train_stream:
            speaker_id = str(row.get("speaker_id") or "").strip()
            if speaker_id:
                train_set.add(speaker_hmac(language, speaker_id, speaker_secret))
        if not train_set:
            raise EvaluationPackError(f"{language}: full TRAIN scan found no speaker IDs")
        train_speaker_sets[language] = train_set
        train_speakers_global.update(train_set)
        train_speaker_rows.extend(
            {"language": LANGUAGES[language], "language_name": language,
             "speaker_hmac": digest, "split": "train"}
            for digest in sorted(train_set)
        )

    # Only after the global TRAIN scan is complete do we select speaker-
    # disjoint VALID rows. Every language is checked against the global set.
    for language in LANGUAGES:
        valid_stream = _load_dataset(language, "valid", token, metadata_only=True)

        def indexed_rows():
            for row_index, row in enumerate(valid_stream):
                yield {
                    "row_index": row_index,
                    "speaker_id": row.get("speaker_id"),
                    "text": row.get("text"),
                    "duration": row.get("duration"),
                }

        selected, diag = select_valid_rows(
            indexed_rows(),
            language=language,
            train_speakers=train_speakers_global,
            secret=speaker_secret,
            speakers_per_language=speakers_per_language,
            clips_per_speaker=clips_per_speaker,
        )
        selected_by_language[language] = selected
        diagnostics[language] = diag

    # Materialize only selected audio rows in deterministic VALID row order.
    manifest_rows: list[dict[str, Any]] = []
    for language in LANGUAGES:
        needed = {row["row_index"]: row for row in selected_by_language[language]}
        valid_audio_stream = _load_dataset(language, "valid", token, metadata_only=False)
        found: set[int] = set()
        language_dir = audio_root / language
        language_dir.mkdir()
        for row_index, row in enumerate(valid_audio_stream):
            selected = needed.get(row_index)
            if selected is None:
                continue
            waveform = _read_audio_field(row.get("audio_filepath"))
            # WAV is locally materialized and hashed; raw audio never enters CI artifacts.
            audio_path = language_dir / f"{selected['speaker_hmac'][:16]}-{row_index:08d}.wav"
            import soundfile as sf
            sf.write(audio_path, waveform, SAMPLE_RATE, subtype="PCM_16")
            digest = _sha256(audio_path)
            manifest_rows.append({
                "audio_sha256": digest,
                "language": LANGUAGES[language],
                "language_name": language,
                "audio_path": str(audio_path.relative_to(output_dir)),
                "speaker_hmac": selected["speaker_hmac"],
                "transcript": selected["transcript"],
                "license": LICENSE,
                "license_source": LICENSE_SOURCE,
                "dataset_id": DATASET_ID,
                "dataset_revision": DATASET_REVISION,
                "split": "dev",
                "source_split": "valid",
                "duration": len(waveform) / SAMPLE_RATE,
            })
            found.add(row_index)
            if len(found) == len(needed):
                break
        missing = set(needed) - found
        if missing:
            raise EvaluationPackError(
                f"{language}: failed to materialize {len(missing)} selected VALID audio rows"
            )

    manifest_rows.sort(key=lambda row: (row["language"], row["speaker_hmac"], row["audio_sha256"]))
    manifest_path = output_dir / "dev_manifest.jsonl"
    with manifest_path.open("x", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    train_path = output_dir / "train_speaker_manifest.jsonl"
    with train_path.open("x", encoding="utf-8") as handle:
        for row in train_speaker_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    # Recheck the exact materialized sample against the complete TRAIN HMAC sets.
    overlaps = {
        language: sorted({
            row["speaker_hmac"] for row in manifest_rows
            if row["language"] == LANGUAGES[language]
        } & train_speakers_global)
        for language in LANGUAGES
    }
    if any(overlaps.values()):
        raise EvaluationPackError("selected DEV sample unexpectedly overlaps TRAIN speakers")

    summary = {
        "status": "indicvoices_speaker_disjoint_eval_pack_ready",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "license": LICENSE,
        "source_split": "valid",
        "languages": list(LANGUAGES),
        "total_clips": len(manifest_rows),
        "speakers_per_language_target": speakers_per_language,
        "clips_per_speaker": clips_per_speaker,
        "total_audio_seconds": round(sum(row["duration"] for row in manifest_rows), 3),
        "manifest_sha256": _sha256(manifest_path),
        "train_speaker_manifest_sha256": _sha256(train_path),
        "train_unique_speakers_by_language": {
            language: len(speakers) for language, speakers in train_speaker_sets.items()
        },
        "selected_nonoverlap_counts": {
            language: diagnostics[language]["selected_speakers"] for language in LANGUAGES
        },
        "train_valid_overlap_rows_excluded": {
            language: diagnostics[language]["valid_rows_excluded_for_train_speaker_overlap"]
            for language in LANGUAGES
        },
        "speaker_disjoint_from_full_train_scan": True,
        "speaker_disjoint_scope": "corpus-global HMAC across all four TRAIN language configurations",
        "publisher_test_accessed": False,
        "audio_exported_to_artifact": False,
        "transcripts_exported_to_artifact": False,
        "raw_speaker_ids_exported": False,
        "per_language": diagnostics,
    }
    summary_path = output_dir / "summary.json"
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    # Do not print transcript/reference values or raw speaker identifiers.
    return {
        "status": summary["status"],
        "total_clips": summary["total_clips"],
        "total_audio_seconds": summary["total_audio_seconds"],
        "manifest_sha256": summary["manifest_sha256"],
        "speaker_disjoint_from_full_train_scan": True,
        "publisher_test_accessed": False,
        "summary_path": str(summary_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--token-env", default="HF_TOKEN")
    parser.add_argument("--speaker-hmac-env", default="SOVEREIGN_SPEAKER_HMAC_KEY")
    parser.add_argument("--speakers-per-language", type=int, default=32)
    parser.add_argument("--clips-per-speaker", type=int, default=2)
    args = parser.parse_args()
    token = os.environ.get(args.token_env, "")
    secret = os.environ.get(args.speaker_hmac_env, "")
    try:
        result = build_pack(
            output_dir=args.output_dir,
            token=token,
            speaker_secret=secret,
            speakers_per_language=args.speakers_per_language,
            clips_per_speaker=args.clips_per_speaker,
        )
    except Exception as exc:
        raise SystemExit(f"indicvoices-speaker-disjoint-pack: {exc}") from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
