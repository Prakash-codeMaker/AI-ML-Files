#!/usr/bin/env python3
"""Validate the local four-language IndicVoices→Lhotse→SentencePiece bundle.

This is a pre-training gate only. It never launches training or uploads local
transcripts, audio paths, speaker identifiers, or tokenizer models.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, TextIO

from validate_indicvoices_archive_sample import validate_sample

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = ("assamese", "bengali", "hindi", "odia")
LANG_CODES = {"assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or"}
UPSTREAM_REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
TOKENIZER_SIZE = 1024


class TrainingBundleError(ValueError):
    """Raised when local artifacts are incomplete or inconsistent."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise TrainingBundleError(
                    f"{path.name}:{line_no}: invalid JSONL"
                ) from exc
            if not isinstance(row, dict):
                raise TrainingBundleError(
                    f"{path.name}:{line_no}: expected an object"
                )
            rows.append(row)
    return rows


def _write_json_exclusive(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded)


def _validate_cut_manifest(
    sample_dir: Path,
    cuts_dir: Path,
    language: str,
) -> dict[str, Any]:
    code = LANG_CODES[language]
    input_path = sample_dir / f"train_{language}.jsonl"
    cut_path = cuts_dir / f"train_{language}.jsonl.gz"
    mix_path = cuts_dir / f"mix_{language}.json"
    if not cut_path.is_file() or not mix_path.is_file():
        raise TrainingBundleError(
            f"{language}: missing Lhotse cut manifest or language mix file"
        )

    input_rows = _read_jsonl(input_path)
    cut_rows = _read_jsonl(cut_path)
    if not input_rows or len(input_rows) != len(cut_rows):
        raise TrainingBundleError(
            f"{language}: Lhotse cut count does not match the TinyASR input manifest"
        )

    expected_by_id: dict[str, dict[str, Any]] = {}
    for row in input_rows:
        cut_id = str(row.get("id") or "")
        if not cut_id or cut_id in expected_by_id:
            raise TrainingBundleError(f"{language}: duplicate or missing TinyASR cut ID")
        if row.get("lang") != code:
            raise TrainingBundleError(f"{language}: TinyASR manifest language code mismatch")
        expected_by_id[cut_id] = row

    seen_ids: set[str] = set()
    durations: list[float] = []
    for index, cut in enumerate(cut_rows, 1):
        cut_id = str(cut.get("id") or "")
        if cut_id not in expected_by_id or cut_id in seen_ids:
            raise TrainingBundleError(
                f"{language} cut {index}: missing, unknown or duplicate cut ID"
            )
        seen_ids.add(cut_id)
        source = expected_by_id[cut_id]

        supervisions = cut.get("supervisions")
        if not isinstance(supervisions, list) or len(supervisions) != 1:
            raise TrainingBundleError(
                f"{language} cut {index}: expected exactly one supervision"
            )
        supervision = supervisions[0]
        if supervision.get("language") != code:
            raise TrainingBundleError(f"{language} cut {index}: supervision language mismatch")
        if supervision.get("text") != source.get("text"):
            raise TrainingBundleError(f"{language} cut {index}: supervision transcript mismatch")
        duration = float(cut.get("duration") or 0.0)
        source_duration = float(source.get("duration") or 0.0)
        if (
            not math.isfinite(duration)
            or duration <= 0
            or abs(duration - source_duration) > 0.02
        ):
            raise TrainingBundleError(f"{language} cut {index}: duration mismatch")
        durations.append(duration)

    if seen_ids != set(expected_by_id):
        raise TrainingBundleError(f"{language}: Lhotse cut ID set is incomplete")

    try:
        language_mix = json.loads(mix_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainingBundleError(f"{language}: malformed Lhotse mix file") from exc
    expected_mix_key = str(cut_path.resolve())
    if set(language_mix) != {expected_mix_key}:
        raise TrainingBundleError(f"{language}: mix file points to the wrong cut manifest")
    try:
        weight = float(language_mix[expected_mix_key])
    except (TypeError, ValueError) as exc:
        raise TrainingBundleError(f"{language}: invalid mix weight") from exc
    if not math.isfinite(weight) or weight <= 0:
        raise TrainingBundleError(f"{language}: mix weight must be positive and finite")

    return {
        "language": language,
        "language_code": code,
        "input_rows": len(input_rows),
        "lhotse_cuts": len(cut_rows),
        "audio_hours": round(sum(durations) / 3600.0, 6),
        "duration_min_seconds": round(min(durations), 6),
        "duration_max_seconds": round(max(durations), 6),
        "cut_manifest": str(cut_path.resolve()),
        "cut_manifest_sha256": _sha256(cut_path),
        "language_mix_weight": weight,
    }


def _validate_tokenizers(
    tokenizer_text_dir: Path,
    tokenizer_dir: Path,
) -> dict[str, Any]:
    text_summary_path = tokenizer_text_dir / "summary.json"
    if not text_summary_path.is_file():
        raise TrainingBundleError("tokenizer-text summary.json is missing")
    text_summary = json.loads(text_summary_path.read_text(encoding="utf-8"))
    expected_names = list(LANGUAGES)
    expected_codes = [LANG_CODES[name] for name in LANGUAGES]
    if text_summary.get("status") != "gold_train_tokenizer_text_ready":
        raise TrainingBundleError("tokenizer text is not marked as gold TRAIN")
    if text_summary.get("source_split") != "train_only":
        raise TrainingBundleError("tokenizer text must come from TRAIN only")
    if text_summary.get("language_order") != expected_names:
        raise TrainingBundleError("tokenizer text language order must be Assamese, Bengali, Hindi, Odia")
    tokenizer_meta = text_summary.get("tokenizer") or {}
    if (
        tokenizer_meta.get("upstream") != "TelegramMessenger/TinyASR"
        or tokenizer_meta.get("revision") != UPSTREAM_REVISION
        or tokenizer_meta.get("vocab_size_per_language") != TOKENIZER_SIZE
        or tokenizer_meta.get("normalization_rule_name") != "identity"
        or tokenizer_meta.get("byte_fallback") is not False
        or tokenizer_meta.get("split_digits") is not True
    ):
        raise TrainingBundleError("tokenizer text summary does not match the pinned upstream contract")

    try:
        import sentencepiece as spm
    except ImportError as exc:
        raise TrainingBundleError(
            "sentencepiece is required to inspect the four tokenizer.model files"
        ) from exc

    model_hashes: dict[str, str] = {}
    per_language: dict[str, Any] = {}
    for language, code in zip(LANGUAGES, expected_codes):
        text_path = tokenizer_text_dir / f"{language}.txt"
        model_path = tokenizer_dir / code / "tokenizer.model"
        if not text_path.is_file() or not model_path.is_file():
            raise TrainingBundleError(f"{language}: missing tokenizer text or model file")
        expected_lines = int((text_summary.get("languages") or {}).get(language, {}).get("training_lines", 0))
        lines = text_path.read_text(encoding="utf-8").splitlines()
        if expected_lines <= 0 or len(lines) != expected_lines:
            raise TrainingBundleError(f"{language}: tokenizer text line count mismatch")
        if any(not line.strip() or not line.endswith('"') for line in lines):
            raise TrainingBundleError(f"{language}: tokenizer text contains empty or EOU-unmarked labels")

        try:
            processor = spm.SentencePieceProcessor(model_file=str(model_path))
            vocab_size = int(processor.get_piece_size())
            unknown_id = int(processor.unk_id())
            eou_id = int(processor.piece_to_id('"'))
        except Exception as exc:
            raise TrainingBundleError(f"{language}: tokenizer model cannot be loaded") from exc
        if vocab_size != TOKENIZER_SIZE:
            raise TrainingBundleError(
                f"{language}: expected {TOKENIZER_SIZE} SentencePiece pieces, got {vocab_size}"
            )
        if eou_id == unknown_id or eou_id < 0 or eou_id >= vocab_size:
            raise TrainingBundleError(f"{language}: EOU quote is not a defined tokenizer piece")

        digest = _sha256(model_path)
        model_hashes[code] = digest
        per_language[language] = {
            "language_code": code,
            "training_lines": expected_lines,
            "vocab_size": vocab_size,
            "unknown_id": unknown_id,
            "eou_quote_piece_id": eou_id,
            "tokenizer_model": str(model_path.resolve()),
            "tokenizer_model_sha256": digest,
        }

    return {
        "language_order": expected_codes,
        "tokens_per_language": TOKENIZER_SIZE,
        "models": per_language,
        "tokenizer_hashes_by_language_code": model_hashes,
    }


def validate_training_bundle(
    *,
    sample_dir: Path,
    cuts_dir: Path,
    tokenizer_text_dir: Path,
    tokenizer_dir: Path,
    output_manifest: Path,
) -> dict[str, Any]:
    sample = sample_dir.resolve(strict=True)
    cuts = cuts_dir.resolve(strict=True)
    text_dir = tokenizer_text_dir.resolve(strict=True)
    tok_dir = tokenizer_dir.resolve(strict=True)
    output = output_manifest.resolve()

    for private_dir in (sample, cuts, text_dir, tok_dir):
        if not private_dir.is_dir():
            raise TrainingBundleError("all input artifacts must be directories")
        if private_dir == ROOT or ROOT in private_dir.parents:
            raise TrainingBundleError("private dataset and tokenizer artifacts must stay outside the Git repository")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite training bundle manifest: {output}")
    if output == ROOT or ROOT in output.parents:
        raise TrainingBundleError("training bundle manifest must stay outside the Git repository")
    if any(output == path or path in output.parents for path in (sample, cuts, text_dir, tok_dir)):
        raise TrainingBundleError("training bundle manifest must not be inside an input artifact directory")

    sample_audit = validate_sample(sample, expected_languages=LANGUAGES)
    language_cut_summaries = [
        _validate_cut_manifest(sample, cuts, language) for language in LANGUAGES
    ]
    merged_mix: dict[str, float] = {}
    for item in language_cut_summaries:
        cut_path = item["cut_manifest"]
        merged_mix[cut_path] = float(item["language_mix_weight"])
    if len(merged_mix) != len(LANGUAGES):
        raise TrainingBundleError("the combined mix must contain exactly four language cut manifests")

    combined_mix_path = cuts / "mix.json"
    if combined_mix_path.exists():
        existing = json.loads(combined_mix_path.read_text(encoding="utf-8"))
        normalized = {str(Path(key).resolve()): float(value) for key, value in existing.items()}
        if normalized != merged_mix:
            raise TrainingBundleError("combined mix.json does not match the four validated language mixes")
    else:
        _write_json_exclusive(combined_mix_path, merged_mix)

    tokenizer_summary = _validate_tokenizers(text_dir, tok_dir)
    payload = {
        "schema_version": 1,
        "status": "indicvoices_training_bundle_valid",
        "dataset": {
            "id": "ai4bharat/IndicVoices",
            "hub_revision": "c96f9088f138cf89d419da7e8e643e1f05c00a87",
            "archive_versions": "recorded per row as archive-v1 through archive-v5",
            "license": "CC-BY-4.0",
            "training_split": "train",
        },
        "upstream": {
            "repository": "TelegramMessenger/TinyASR",
            "revision": UPSTREAM_REVISION,
            "architecture": "zapformer_v10",
            "objective": "tdt_transducer",
        },
        "language_order": list(LANG_CODES.values()),
        "tokenizer": tokenizer_summary,
        "lhotse": {
            "language_manifests": language_cut_summaries,
            "combined_mix_json": str(combined_mix_path.resolve()),
            "combined_mix_json_sha256": _sha256(combined_mix_path),
            "combined_mix_weights": merged_mix,
        },
        "sample_audit": {
            "total_rows": sample_audit["totals"]["rows"],
            "audio_hours": sample_audit["totals"]["audio_hours"],
            "languages": sample_audit["languages"],
        },
        "privacy": {
            "transcript_values_in_bundle_manifest": False,
            "speaker_identifiers_in_bundle_manifest": False,
            "audio_paths_in_bundle_manifest": False,
            "tokenizer_hashes_recorded": True,
        },
        "training": {
            "launch_mode": "scratch",
            "start_step": 0,
            "init_checkpoint": None,
            "ctc_enabled": False,
            "tdt_enabled": True,
            "real_training_started": False,
        },
    }
    _write_json_exclusive(output, payload)
    return {
        "status": payload["status"],
        "output_manifest": str(output),
        "language_order": payload["language_order"],
        "rows": sample_audit["totals"]["rows"],
        "audio_hours": sample_audit["totals"]["audio_hours"],
        "tokenizer_models_validated": len(tokenizer_summary["models"]),
        "lhotse_manifests_validated": len(language_cut_summaries),
        "tokenizer_hashes_recorded": True,
        "training_started": False,
        "publisher_test_accessed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--cuts-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-text-dir", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = validate_training_bundle(
            sample_dir=args.sample_dir,
            cuts_dir=args.cuts_dir,
            tokenizer_text_dir=args.tokenizer_text_dir,
            tokenizer_dir=args.tokenizer_dir,
            output_manifest=args.output_manifest,
        )
    except Exception as exc:
        raise SystemExit(f"indicvoices-training-bundle: {exc}") from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
