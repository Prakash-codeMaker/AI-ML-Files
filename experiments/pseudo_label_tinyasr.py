#!/usr/bin/env python3
"""TRAIN-only TinyASR/Pravega consensus pseudo-labelling for SOVEREIGN Micro.

This script writes local training labels. Its JSONL output must never be
uploaded as a CI artifact because it contains transcript text and audio paths.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sovereign_fast.transcribe import (  # noqa: E402
    PRAVEGA_REV,
    load_pravega,
    read_audio,
    transcribe_one,
)
from sovereign_fast.tinyasr_capi import TinyASRPack  # noqa: E402

TINYASR_WEIGHTS_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
TINYASR_RUNTIME_COMMIT = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"

LANGUAGE_CODES = {
    "assamese": "as",
    "bengali": "bn",
    "hindi": "hi",
    "odia": "or",
}
LANGUAGE_PACKS = {
    "assamese": "gu-bn-pa-si-or-as.tzf",
    "bengali": "gu-bn-pa-si-or-as.tzf",
    "odia": "gu-bn-pa-si-or-as.tzf",
    "hindi": "hi-mr-ur.tzf",
}
PACK_GROUPS = {
    "gu-bn-pa-si-or-as.tzf": ("assamese", "bengali", "odia"),
    "hi-mr-ur.tzf": ("hindi",),
}
# IndicContextEval showed a material Hindi regression for TinyASR contextual speech.
# Keep Hindi gold-only in the first natural-speech corpus by default.
DEFAULT_PSEUDO_LANGUAGES = ("assamese", "bengali", "odia")
REQUIRED_FIELDS = (
    "audio_path",
    "audio_sha256",
    "language",
    "speaker_hmac",
    "split",
    "dataset_id",
    "dataset_revision",
    "license",
    "license_source",
)
MOVING_REVISIONS = {"main", "master", "latest", "stable", "unknown", "tbd"}
HEX64 = re.compile(r"^[0-9a-f]{64}$", re.IGNORECASE)


class DataContractError(ValueError):
    """Raised when a manifest row violates the TRAIN-only contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def format_v5_training_target(value: str) -> tuple[str, bool]:
    """Append TinyASR v5's terminal double-quote EOU marker exactly once."""
    text = " ".join(str(value or "").replace("\\r", " ").replace("\\n", " ").split())
    if not text:
        raise ValueError("cannot format an empty pseudo-label target")
    marker_added = not text.endswith('"')
    return (text if not marker_added else text + '"'), marker_added


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFC", str(value or "")).casefold()
    chars: list[str] = []
    for char in value:
        category = unicodedata.category(char)
        chars.append(char if category[0] in {"L", "N", "M"} or char.isspace() else " ")
    return " ".join("".join(chars).split())


def edit_distance(left: str, right: str) -> int:
    """Memory-bounded Levenshtein distance over normalized Unicode codepoints."""
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (a != b),
                )
            )
        previous = current
    return previous[-1]


def character_edit_similarity(left: str, right: str) -> float:
    a, b = normalize_text(left), normalize_text(right)
    if not a or not b:
        return 0.0
    return max(0.0, 1.0 - edit_distance(a, b) / max(len(a), len(b)))


def _is_immutable_revision(value: str) -> bool:
    value = str(value).strip().lower()
    if not value or value in MOVING_REVISIONS:
        return False
    if re.fullmatch(r"[0-9a-f]{8,64}", value):
        return True
    if re.fullmatch(r"v?\d+(?:\.\d+){1,3}(?:[-+][a-z0-9.-]+)?", value):
        return True
    # The full-length IndicVoices archive release versions are immutable per-language
    # data snapshots (v1-v5), distinct from the pinned Hub parquet revision.
    if re.fullmatch(r"archive-v[1-5]", value):
        return True
    return False


def validate_manifest_row(
    row: dict[str, Any],
    *,
    audio_root: Path,
    seen_audio_hashes: set[str],
    row_number: int,
) -> dict[str, Any]:
    missing = [key for key in REQUIRED_FIELDS if not str(row.get(key) or "").strip()]
    if missing:
        raise DataContractError(f"row {row_number}: missing fields {missing}")

    split = str(row["split"]).strip().lower()
    if split != "train":
        raise DataContractError(
            f"row {row_number}: only split='train' may be pseudo-labelled; got {split!r}"
        )

    language = str(row["language"]).strip().lower()
    if language not in LANGUAGE_CODES:
        raise DataContractError(
            f"row {row_number}: unsupported language {language!r}; "
            f"expected {sorted(LANGUAGE_CODES)}"
        )

    audio_hash = str(row["audio_sha256"]).strip().lower()
    if not HEX64.fullmatch(audio_hash):
        raise DataContractError(f"row {row_number}: audio_sha256 must be 64 hex characters")
    if audio_hash in seen_audio_hashes:
        raise DataContractError(f"row {row_number}: duplicate audio_sha256 {audio_hash}")
    seen_audio_hashes.add(audio_hash)

    speaker_hmac = str(row["speaker_hmac"]).strip().lower()
    if not HEX64.fullmatch(speaker_hmac):
        raise DataContractError(f"row {row_number}: speaker_hmac must be 64 hex characters")

    revision = str(row["dataset_revision"]).strip()
    if not _is_immutable_revision(revision):
        raise DataContractError(
            f"row {row_number}: dataset_revision must be an immutable commit or version, "
            f"not {revision!r}"
        )

    root = audio_root.resolve()
    raw_path = Path(str(row["audio_path"])).expanduser()
    path = (raw_path if raw_path.is_absolute() else root / raw_path).resolve()
    if path != root and root not in path.parents:
        raise DataContractError(f"row {row_number}: audio_path escapes audio_root")
    if not path.is_file():
        raise FileNotFoundError(f"row {row_number}: audio file not found: {path}")

    actual_hash = sha256_file(path)
    if actual_hash != audio_hash:
        raise DataContractError(
            f"row {row_number}: audio SHA-256 mismatch "
            f"(manifest={audio_hash}, actual={actual_hash})"
        )

    return {
        **row,
        "language": language,
        "audio_sha256": audio_hash,
        "speaker_hmac": speaker_hmac,
        "audio_path": str(path),
        "split": "train",
        "dataset_id": str(row["dataset_id"]).strip(),
        "dataset_revision": revision,
        "license": str(row["license"]).strip(),
        "license_source": str(row["license_source"]).strip(),
    }


def load_train_manifest(path: Path, audio_root: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: list[dict[str, Any]] = []
    seen_audio_hashes: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for row_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataContractError(f"{path}:{row_number}: invalid JSON: {exc}") from exc
            if not isinstance(raw, dict):
                raise DataContractError(f"{path}:{row_number}: each line must be a JSON object")
            rows.append(
                validate_manifest_row(
                    raw,
                    audio_root=audio_root,
                    seen_audio_hashes=seen_audio_hashes,
                    row_number=row_number,
                )
            )
    if not rows:
        raise DataContractError("TRAIN manifest contains no rows")
    return rows


def _load_audio(path: str):
    audio, duration, metadata = read_audio(path)
    # All TinyASR/Pravega inference receives contiguous mono float32 at 16 kHz.
    import numpy as np
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if audio.ndim != 1 or audio.size < 1600:
        raise ValueError(f"Audio is too short or not mono after resampling: {path}")
    return audio, duration, metadata


def select_pseudo_label_rows(
    rows: list[dict[str, Any]],
    languages: tuple[str, ...] = DEFAULT_PSEUDO_LANGUAGES,
) -> dict[str, list[dict[str, Any]]]:
    """Select only approved pseudo-label languages; excluded gold rows stay untouched."""
    if not languages or len(set(languages)) != len(languages):
        raise DataContractError("pseudo-label languages must be non-empty and unique")
    unsupported = sorted(set(languages) - set(LANGUAGE_CODES))
    if unsupported:
        raise DataContractError(f"unsupported pseudo-label languages: {unsupported}")
    selected: dict[str, list[dict[str, Any]]] = {language: [] for language in languages}
    for row in rows:
        language = str(row.get("language") or "").strip().lower()
        if language in selected:
            selected[language].append(row)
    missing = sorted(language for language, items in selected.items() if not items)
    if missing:
        raise DataContractError(f"pseudo-label TRAIN manifest has no rows for requested languages: {missing}")
    return selected


def generate_pseudo_labels(
    *,
    rows: list[dict[str, Any]],
    library_path: Path,
    models_dir: Path,
    output_path: Path,
    threads: int,
    min_agreement: float,
    limit_per_language: int | None = None,
    pseudo_languages: tuple[str, ...] = DEFAULT_PSEUDO_LANGUAGES,
) -> dict[str, Any]:
    if not 0.0 <= min_agreement <= 1.0:
        raise ValueError("min_agreement must be between 0 and 1")
    if not 1 <= threads <= 16:
        raise ValueError("threads must be between 1 and 16")
    if limit_per_language is not None and limit_per_language < 1:
        raise ValueError("limit_per_language must be positive")
    if output_path.exists():
        raise FileExistsError(f"Output path already exists; refusing to overwrite: {output_path}")

    selected_by_language = select_pseudo_label_rows(rows, pseudo_languages)

    if limit_per_language is not None:
        selected_by_language = {
            language: items[:limit_per_language]
            for language, items in selected_by_language.items()
        }

    counts = {
        language: {
            "input_rows": len(items),
            "accepted": 0,
            "rejected_low_agreement": 0,
            "rejected_empty_teacher": 0,
            "inference_failures": 0,
            "audio_hours_accepted": 0.0,
        }
        for language, items in selected_by_language.items()
    }
    started = time.perf_counter()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + ".tmp")
    if temp_path.exists():
        raise FileExistsError(f"Temporary output path already exists: {temp_path}")

    try:
        with temp_path.open("x", encoding="utf-8") as out:
            for pack_name, pack_languages in PACK_GROUPS.items():
                active_languages = [language for language in pack_languages if language in selected_by_language]
                if not active_languages:
                    continue
                pack_path = models_dir / pack_name
                vad_path = models_dir / "silero_vad.onnx"
                with TinyASRPack(library_path, pack_path, vad_path, threads=threads) as tinyasr:
                    available = {code.lower() for code in tinyasr.languages}
                    for language in active_languages:
                        code = LANGUAGE_CODES[language]
                        if code.lower() not in available:
                            raise RuntimeError(
                                f"TinyASR pack {pack_name} does not support {language} ({code})"
                            )

                        pravega, _ = load_pravega(
                            language, "beam", threads=threads, offline=False
                        )
                        route = {
                            "backend": "pravega",
                            "decoder": "beam",
                            "language": language,
                        }
                        try:
                            for row in selected_by_language[language]:
                                try:
                                    audio, duration, audio_meta = _load_audio(row["audio_path"])
                                    tiny_text = tinyasr.transcribe(audio, code, beam=4)
                                    pravega_text, _, _ = transcribe_one(
                                        pravega, route, audio, duration
                                    )
                                    if not normalize_text(tiny_text) or not normalize_text(pravega_text):
                                        counts[language]["rejected_empty_teacher"] += 1
                                        continue

                                    agreement = character_edit_similarity(tiny_text, pravega_text)
                                    if agreement < min_agreement:
                                        counts[language]["rejected_low_agreement"] += 1
                                        continue

                                    training_target, eou_marker_added = format_v5_training_target(
                                        tiny_text
                                    )
                                    pseudo = {
                                        "schema_version": 1,
                                        "label_type": "sequence_level_distillation",
                                        "split": "train",
                                        "language": language,
                                        "audio_path": row["audio_path"],
                                        "audio_sha256": row["audio_sha256"],
                                        "speaker_hmac": row["speaker_hmac"],
                                        "dataset_id": row["dataset_id"],
                                        "dataset_revision": row["dataset_revision"],
                                        "license": row["license"],
                                        "license_source": row["license_source"],
                                        "duration_seconds": round(float(duration), 4),
                                        "audio_metadata": {
                                            "source_sample_rate_hz": audio_meta["source_sample_rate_hz"],
                                            "source_channels": audio_meta["source_channels"],
                                            "sample_rate_hz": 16000,
                                        },
                                        "transcript": training_target,
                                        "target_eou_marker_added": eou_marker_added,
                                        "teacher_tinyasr": tiny_text.strip(),
                                        "teacher_pravega": pravega_text.strip(),
                                        "teacher_agreement_similarity": round(agreement, 6),
                                        "teacher_revisions": {
                                            "tinyasr_weights": TINYASR_WEIGHTS_REVISION,
                                            "tinyasr_runtime": TINYASR_RUNTIME_COMMIT,
                                            "pravega": PRAVEGA_REV,
                                        },
                                        "tinyasr_pack": pack_name,
                                        "target_policy": "TinyASR transcript accepted only after Pravega agreement; append v5 EOU marker exactly once",
                                    }
                                    out.write(
                                        json.dumps(pseudo, ensure_ascii=False, sort_keys=True) + "\n"
                                    )
                                    counts[language]["accepted"] += 1
                                    counts[language]["audio_hours_accepted"] += duration / 3600.0
                                except (OSError, RuntimeError, ValueError) as exc:
                                    counts[language]["inference_failures"] += 1
                                    # Error text is not written to the output because it can
                                    # contain local paths or other accidental identifying data.
                                    continue
                        finally:
                            del pravega
        accepted_by_language = {
            language: values["accepted"]
            for language, values in counts.items()
        }
        if any(value == 0 for value in accepted_by_language.values()):
            raise RuntimeError(
                "Refusing to finalize an incomplete pseudo-label set; "
                f"zero accepted consensus labels for {accepted_by_language}"
            )
        temp_path.replace(output_path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    total_input = sum(item["input_rows"] for item in counts.values())
    total_accepted = sum(item["accepted"] for item in counts.values())
    return {
        "status": "completed",
        "protocol": "TRAIN-only TinyASR/Pravega consensus pseudo-labelling",
        "target_format": "append v5 EOU double-quote marker exactly once after agreement; teacher hypotheses retained without synthetic marker",
        "pseudo_label_languages": sorted(selected_by_language),
        "gold_only_languages_excluded": sorted(set(LANGUAGE_CODES) - set(selected_by_language)),
        "languages": counts,
        "totals": {
            "input_rows": total_input,
            "accepted": total_accepted,
            "rejected_low_agreement": sum(x["rejected_low_agreement"] for x in counts.values()),
            "rejected_empty_teacher": sum(x["rejected_empty_teacher"] for x in counts.values()),
            "inference_failures": sum(x["inference_failures"] for x in counts.values()),
            "audio_hours_accepted": round(sum(x["audio_hours_accepted"] for x in counts.values()), 4),
        },
        "agreement": {
            "metric": "normalized_character_edit_similarity",
            "minimum": min_agreement,
            "target_transcript_source": "TinyASR",
            "both_teacher_outputs_retained_locally": True,
        },
        "revisions": {
            "tinyasr_weights": TINYASR_WEIGHTS_REVISION,
            "tinyasr_runtime": TINYASR_RUNTIME_COMMIT,
            "pravega": PRAVEGA_REV,
        },
        "test_accessed": False,
        "dev_accessed": False,
        "speaker_disjointness_claimed": False,
        "audio_uploaded": False,
        "transcripts_uploaded": False,
        "per_clip_outputs_uploaded": False,
        "output_path": str(output_path),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "warning": "Teacher agreement is not a correctness guarantee; retain gold supervision and independent speaker-disjoint evaluation.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-agreement", type=float, default=0.88)
    parser.add_argument("--limit-per-language", type=int)
    parser.add_argument(
        "--languages",
        default=",".join(DEFAULT_PSEUDO_LANGUAGES),
        help="Comma-separated languages eligible for pseudo labels; Hindi is gold-only by default.",
    )
    args = parser.parse_args()

    try:
        rows = load_train_manifest(args.manifest, args.audio_root)
        summary = generate_pseudo_labels(
            rows=rows,
            library_path=args.library,
            models_dir=args.models_dir,
            output_path=args.output,
            threads=args.threads,
            min_agreement=args.min_agreement,
            limit_per_language=args.limit_per_language,
            pseudo_languages=tuple(
                item.strip().lower() for item in args.languages.split(",") if item.strip()
            ),
        )
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({
            "status": summary["status"],
            "totals": summary["totals"],
            "test_accessed": summary["test_accessed"],
            "dev_accessed": summary["dev_accessed"],
            "audio_uploaded": summary["audio_uploaded"],
            "transcripts_uploaded": summary["transcripts_uploaded"],
            "summary_path": str(args.summary),
        }, ensure_ascii=False, indent=2))
        return 0
    except (FileNotFoundError, DataContractError, ValueError, RuntimeError, OSError) as exc:
        print(f"sovereign-pseudo-label: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
