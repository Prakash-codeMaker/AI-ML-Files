#!/usr/bin/env python3
"""Build license-aware, multi-teacher ASR pseudo-labels from public train audio.

The script accepts one audio manifest and 2+ teacher prediction JSONL files.
It selects a medoid transcript only when teachers agree on normalized WER/CER,
the output is in the expected script, and every contributing teacher license
is explicitly allowlisted. It writes the consensus transcript needed for
student training, but never writes individual teacher hypotheses or raw speaker
IDs. It rejects validation/test audio from the training pseudo-label set.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import hmac
import json
from pathlib import Path
import re
import tempfile
import unicodedata

LANGUAGES = ("as", "bn", "or")
DEFAULT_ALLOWED_TEACHER_LICENSES = ("MIT", "Apache-2.0", "BSD-3-Clause")
SCRIPT_RANGES = {
    "as": ((0x0980, 0x09FF),),
    "bn": ((0x0980, 0x09FF),),
    "or": ((0x0B00, 0x0B7F),),
}


def normalize(text: str) -> str:
    value = unicodedata.normalize("NFC", str(text or "")).casefold()
    chars = []
    for char in value:
        category = unicodedata.category(char)
        chars.append(char if category[0] in {"L", "N", "M"} or char.isspace() else " ")
    return " ".join("".join(chars).split())


def edit_distance(a, b) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def script_letter_ratio(text: str, language: str) -> float:
    letters = [c for c in text if unicodedata.category(c).startswith("L")]
    if not letters:
        return 0.0
    ranges = SCRIPT_RANGES[language]
    matching = sum(any(lo <= ord(c) <= hi for lo, hi in ranges) for c in letters)
    return matching / len(letters)


def agreement_scores(texts: list[str]) -> tuple[float, float, str]:
    normalized = [normalize(t) for t in texts]
    if len(normalized) < 2:
        return 0.0, 0.0, normalized[0] if normalized else ""
    candidates = []
    for index, candidate in enumerate(normalized):
        char_scores, word_scores = [], []
        for other_index, other in enumerate(normalized):
            if index == other_index:
                continue
            char_den = max(1, len(candidate), len(other))
            word_a, word_b = candidate.split(), other.split()
            word_den = max(1, len(word_a), len(word_b))
            char_scores.append(1.0 - edit_distance(candidate, other) / char_den)
            word_scores.append(1.0 - edit_distance(word_a, word_b) / word_den)
        candidates.append((sum(char_scores) + sum(word_scores), index, candidate))
    # Medoid transcript is the most central teacher output, not an invented blend.
    _, _, medoid = max(candidates, key=lambda item: (item[0], -item[1]))
    char_pair_scores, word_pair_scores = [], []
    for i in range(len(normalized)):
        for j in range(i + 1, len(normalized)):
            a, b = normalized[i], normalized[j]
            char_pair_scores.append(1.0 - edit_distance(a, b) / max(1, len(a), len(b)))
            wa, wb = a.split(), b.split()
            word_pair_scores.append(1.0 - edit_distance(wa, wb) / max(1, len(wa), len(wb)))
    return sum(char_pair_scores)/len(char_pair_scores), sum(word_pair_scores)/len(word_pair_scores), medoid


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSONL") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def load_teacher_predictions(paths: list[Path], allowed_licenses: set[str]) -> dict:
    predictions = defaultdict(list)
    # A teacher contributes at most one hypothesis per clip across *all* files.
    # Per-file duplicate checks are insufficient: splitting one teacher across
    # multiple JSONL files must not give it extra voting weight.
    seen_predictions = set()
    teacher_metadata: dict[str, tuple[str, str]] = {}
    for path in paths:
        for row in read_jsonl(path):
            digest = str(row.get("audio_sha256", "")).lower()
            lang = str(row.get("lang", "")).lower()
            text = str(row.get("hypothesis", "")).strip()
            teacher = str(row.get("teacher_name", "")).strip()
            revision = str(row.get("model_revision", "")).strip()
            license_id = str(row.get("teacher_license", "")).strip()
            if len(digest) != 64 or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"{path}: malformed audio_sha256")
            if lang not in LANGUAGES or not text or not teacher or not revision or not license_id:
                raise ValueError(f"{path}: require lang, hypothesis, teacher_name, model_revision and teacher_license")
            if license_id not in allowed_licenses:
                raise ValueError(f"Teacher license {license_id!r} is not allowlisted; review it first.")
            key = (digest, teacher)
            if key in seen_predictions:
                raise ValueError(f"duplicate prediction across teacher files for {teacher}/{digest}")
            seen_predictions.add(key)
            metadata = (revision, license_id)
            if teacher in teacher_metadata and teacher_metadata[teacher] != metadata:
                raise ValueError(
                    f"teacher {teacher!r} mixes model revisions or licenses: "
                    f"{teacher_metadata[teacher]} vs {metadata}"
                )
            teacher_metadata[teacher] = metadata
            predictions[digest].append({
                "lang": lang,
                "hypothesis": text,
                "teacher_name": teacher,
                "model_revision": revision,
                "teacher_license": license_id,
            })
    return predictions


def create_pseudo_labels(
    manifest_rows: list[dict],
    teacher_predictions: dict,
    *,
    min_teachers: int,
    min_char_agreement: float,
    min_word_agreement: float,
    min_script_ratio: float,
    speaker_hash_salt: str | None,
) -> tuple[list[dict], dict]:
    accepted = []
    rejected = Counter()
    by_language = {lang: Counter() for lang in LANGUAGES}
    seen_audio = set()
    seen_speakers = set()
    if not speaker_hash_salt or not speaker_hash_salt.strip():
        raise ValueError("SOVEREIGN_SPEAKER_HASH_SALT is required for speaker-safe pseudo-labelling")

    for row in manifest_rows:
        digest = str(row.get("audio_sha256", "")).lower()
        lang = str(row.get("lang", "")).lower()
        if len(digest) != 64 or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Audio manifest row requires valid audio_sha256")
        if digest in seen_audio:
            raise ValueError(f"Duplicate audio hash in manifest: {digest}")
        seen_audio.add(digest)
        if lang not in LANGUAGES:
            rejected["unsupported_language"] += 1
            continue
        split = str(row.get("source_split", row.get("split", "train"))).lower()
        if split not in ("train", "unlabeled"):
            rejected["non_training_split"] += 1
            by_language[lang]["non_training_split"] += 1
            continue
        audio_path = str(row.get("audio_filepath", "")).strip()
        if not audio_path:
            raise ValueError(f"Missing audio_filepath for {digest}")
        duration = float(row.get("duration", 0))
        if duration <= 0:
            raise ValueError(f"Invalid duration for {digest}")
        teachers = [p for p in teacher_predictions.get(digest, []) if p["lang"] == lang]
        distinct_teachers = {p["teacher_name"] for p in teachers}
        if len(distinct_teachers) < min_teachers:
            rejected["insufficient_teachers"] += 1
            by_language[lang]["insufficient_teachers"] += 1
            continue
        char_agreement, word_agreement, consensus = agreement_scores([p["hypothesis"] for p in teachers])
        if char_agreement < min_char_agreement:
            rejected["char_disagreement"] += 1
            by_language[lang]["char_disagreement"] += 1
            continue
        if word_agreement < min_word_agreement:
            rejected["word_disagreement"] += 1
            by_language[lang]["word_disagreement"] += 1
            continue
        if script_letter_ratio(consensus, lang) < min_script_ratio:
            rejected["script_mismatch"] += 1
            by_language[lang]["script_mismatch"] += 1
            continue
        speaker = str(row.get("speaker_id", "")).strip()
        if not speaker:
            rejected["missing_speaker_id"] += 1
            by_language[lang]["missing_speaker_id"] += 1
            continue
        source_dataset = str(row.get("source_dataset", "unknown"))
        source_license = str(row.get("source_license", "")).strip()
        if not source_license:
            raise ValueError(f"Missing source_license for {digest}")
        teacher_records = sorted(
            {(p["teacher_name"], p["model_revision"], p["teacher_license"]) for p in teachers}
        )
        output = {
            "audio_filepath": audio_path,
            "duration": duration,
            "text": consensus,
            "lang": lang,
            "audio_sha256": digest,
            "source_dataset": source_dataset,
            "source_license": source_license,
            "source_split": split,
            "teacher_consensus": [
                {"name": name, "revision": revision, "license": license_id}
                for name, revision, license_id in teacher_records
            ],
            "teacher_count": len(distinct_teachers),
            "char_agreement": round(char_agreement, 6),
            "word_agreement": round(word_agreement, 6),
        }
        message = f"{source_dataset}:{speaker}".encode("utf-8")
        output["speaker_group_hmac"] = hmac.new(
            speaker_hash_salt.encode("utf-8"), message, hashlib.sha256
        ).hexdigest()
        seen_speakers.add(output["speaker_group_hmac"])
        accepted.append(output)
        by_language[lang]["accepted"] += 1

    report = {
        "status": "completed",
        "accepted_examples": len(accepted),
        "rejected_examples": sum(rejected.values()),
        "rejection_reasons": dict(sorted(rejected.items())),
        "per_language": {k: dict(sorted(v.items())) for k, v in by_language.items()},
        "unique_audio_hashes_seen": len(seen_audio),
        "unique_speaker_groups_hmac": len(seen_speakers),
        "teacher_licenses_allowlisted": True,
        "transcripts_in_training_manifest": True,
        "individual_teacher_hypotheses_persisted": False,
        "raw_speaker_ids_persisted": False,
        "validation_or_test_audio_in_training_output": False,
        "note": "Thresholds must be calibrated per language on a separate gold speaker-disjoint dev set before large-scale use.",
    }
    return accepted, report


def self_test() -> None:
    # Cross-file duplicates from the same teacher must never count as
    # independent votes, and a teacher must use one pinned revision/license.
    with tempfile.TemporaryDirectory(prefix="sovereign-pseudolabel-test-") as temp_name:
        root = Path(temp_name)
        first = root / "teacher-a-part-1.jsonl"
        second = root / "teacher-a-part-2.jsonl"
        row = {
            "audio_sha256": "b" * 64,
            "lang": "or",
            "hypothesis": "ଓଡ଼ିଆ ଭାଷା",
            "teacher_name": "teacher-a",
            "model_revision": "rev-a",
            "teacher_license": "MIT",
        }
        first.write_text(json.dumps(row) + "\\n", encoding="utf-8")
        second.write_text(json.dumps(row) + "\\n", encoding="utf-8")
        try:
            load_teacher_predictions([first, second], {"MIT", "Apache-2.0"})
        except ValueError as exc:
            assert "duplicate prediction across teacher files" in str(exc)
        else:
            raise AssertionError("same teacher was counted twice across input files")

        second_row = dict(row, audio_sha256="c" * 64, model_revision="rev-b")
        second.write_text(json.dumps(second_row) + "\\n", encoding="utf-8")
        try:
            load_teacher_predictions([first, second], {"MIT", "Apache-2.0"})
        except ValueError as exc:
            assert "mixes model revisions or licenses" in str(exc)
        else:
            raise AssertionError("mixed revisions from one teacher were accepted")

    manifest = [{
        "audio_filepath": "/tmp/example.wav",
        "duration": 3.0,
        "lang": "or",
        "audio_sha256": "a" * 64,
        "source_dataset": "synthetic-fixture",
        "source_license": "CC-BY-4.0",
        "source_split": "train",
        "speaker_id": "speaker-17",
    }]
    predictions = {
        "a" * 64: [
            {"lang":"or","hypothesis":"ଓଡ଼ିଆ ଭାଷା","teacher_name":"teacher-a","model_revision":"rev-a","teacher_license":"MIT"},
            {"lang":"or","hypothesis":"ଓଡ଼ିଆ ଭାଷା","teacher_name":"teacher-b","model_revision":"rev-b","teacher_license":"Apache-2.0"},
        ]
    }
    accepted, report = create_pseudo_labels(
        manifest, predictions, min_teachers=2, min_char_agreement=0.90,
        min_word_agreement=0.90, min_script_ratio=0.60,
        speaker_hash_salt="synthetic-test-salt",
    )
    assert len(accepted) == 1
    assert accepted[0]["text"] == "ଓଡ଼ିଆ ଭାଷା"
    assert "speaker_id" not in accepted[0] and "speaker_group_hmac" in accepted[0]
    assert report["individual_teacher_hypotheses_persisted"] is False
    assert agreement_scores(["same text", "same text"])[0] == 1.0
    try:
        create_pseudo_labels(
            manifest, predictions, min_teachers=2, min_char_agreement=0.90,
            min_word_agreement=0.90, min_script_ratio=0.60,
            speaker_hash_salt=None,
        )
    except ValueError as exc:
        assert "SOVEREIGN_SPEAKER_HASH_SALT is required" in str(exc)
    else:
        raise AssertionError("speaker HMAC salt is optional")
    print({"self_test":"passed","accepted_examples":1,"speaker_hash":"hmac-sha256",
           "cross_file_duplicate_teacher_rejected":True,"teacher_revision_pinned":True})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--predictions", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--min-teachers", type=int, default=2)
    parser.add_argument("--min-char-agreement", type=float, default=0.92)
    parser.add_argument("--min-word-agreement", type=float, default=0.85)
    parser.add_argument("--min-script-ratio", type=float, default=0.60)
    parser.add_argument("--allowed-teacher-licenses", default=",".join(DEFAULT_ALLOWED_TEACHER_LICENSES))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    for name in ("manifest","predictions","output","report"):
        if getattr(args,name) is None:
            parser.error(f"--{name} is required unless --self-test is used")
    if args.min_teachers < 2:
        parser.error("--min-teachers must be at least 2")
    for name in ("min-char-agreement","min-word-agreement","min-script-ratio"):
        value = getattr(args,name.replace("-","_"))
        if not 0.0 <= value <= 1.0:
            parser.error(f"--{name} must be in [0,1]")

    allowed = {x.strip() for x in args.allowed_teacher_licenses.split(",") if x.strip()}
    predictions = load_teacher_predictions(args.predictions, allowed)
    accepted, report = create_pseudo_labels(
        read_jsonl(args.manifest), predictions,
        min_teachers=args.min_teachers,
        min_char_agreement=args.min_char_agreement,
        min_word_agreement=args.min_word_agreement,
        min_script_ratio=args.min_script_ratio,
        speaker_hash_salt=__import__("os").environ.get("SOVEREIGN_SPEAKER_HASH_SALT"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w",encoding="utf-8") as f:
        for row in accepted:
            f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n")
    args.report.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("per_language",)},sort_keys=True))


if __name__ == "__main__":
    main()
