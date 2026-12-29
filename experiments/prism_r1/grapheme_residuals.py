#!/usr/bin/env python3
"""Development-only grapheme residual analysis for SOVEREIGN PRISM-R1 research.

This is a new, explicitly versioned research component. It is not the missing
historical PRISM 0.2.6 implementation. It consumes DEV references/predictions
only and emits language-conditioned grapheme error statistics for TRAIN
sampling. TEST records are rejected, not silently ignored.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import regex

SCHEMA_VERSION = "1.1"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
NORMALIZATION = "Unicode NFC; whitespace collapsed; punctuation retained"


def normalize_text(value: str) -> str:
    if not isinstance(value, str):
        raise TypeError("transcript values must be strings")
    return " ".join(unicodedata.normalize("NFC", value).split())


def graphemes(value: str) -> list[str]:
    return regex.findall(r"\X", normalize_text(value))


def align_graphemes(reference: list[str], hypothesis: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Return deterministic unit-cost Levenshtein alignment.

    Tie order is match/substitution, deletion, insertion.
    """
    n, m = len(reference), len(hypothesis)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    back: list[list[str | None]] = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        cost[i][0], back[i][0] = i, "D"
    for j in range(1, m + 1):
        cost[0][j], back[0][j] = j, "I"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            same = reference[i - 1] == hypothesis[j - 1]
            diagonal = cost[i - 1][j - 1] + (0 if same else 1)
            deletion = cost[i - 1][j] + 1
            insertion = cost[i][j - 1] + 1
            best = min(diagonal, deletion, insertion)
            cost[i][j] = best
            if diagonal == best:
                back[i][j] = "M" if same else "S"
            elif deletion == best:
                back[i][j] = "D"
            else:
                back[i][j] = "I"
    aligned: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i or j:
        operation = back[i][j]
        if operation in {"M", "S"}:
            aligned.append((operation, reference[i - 1], hypothesis[j - 1]))
            i -= 1
            j -= 1
        elif operation == "D":
            aligned.append(("D", reference[i - 1], None))
            i -= 1
        elif operation == "I":
            aligned.append(("I", None, hypothesis[j - 1]))
            j -= 1
        else:  # pragma: no cover
            raise RuntimeError(f"invalid alignment backpointer at ({i}, {j})")
    aligned.reverse()
    return aligned


def _read_dev_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    dataset_identity: tuple[str, str, str] | None = None
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            if row.get("split") != "dev":
                raise ValueError(f"{path}:{line_number}: only split='dev' is accepted; got {row.get('split')!r}")
            if row.get("test_accessed") is True:
                raise ValueError(f"{path}:{line_number}: test_accessed=true is forbidden")
            record_id = str(row.get("record_id", "")).strip()
            language = str(row.get("language", "")).strip()
            dataset_id = str(row.get("dataset_id", "")).strip()
            dataset_revision = str(row.get("dataset_revision", "")).strip()
            speaker_hmac = str(row.get("speaker_hmac_sha256", "")).strip()
            speaker_scope = str(row.get("speaker_scope", "")).strip()
            reference, hypothesis = row.get("reference"), row.get("hypothesis")
            if not record_id or not language or not dataset_id:
                raise ValueError(f"{path}:{line_number}: record_id, language and dataset_id are required")
            if not SHA40_RE.fullmatch(dataset_revision):
                raise ValueError(f"{path}:{line_number}: dataset_revision must be an immutable 40-character commit SHA")
            if not SHA256_RE.fullmatch(speaker_hmac):
                raise ValueError(f"{path}:{line_number}: speaker_hmac_sha256 must be a lowercase SHA-256 HMAC")
            if speaker_scope not in {"global", "language"}:
                raise ValueError(f"{path}:{line_number}: speaker_scope must be 'global' or 'language'")
            identity = (dataset_id, dataset_revision, speaker_scope)
            if dataset_identity is None:
                dataset_identity = identity
            elif identity != dataset_identity:
                raise ValueError(f"{path}:{line_number}: one DEV residual profile must use one dataset, revision and speaker scope")
            if record_id in seen:
                raise ValueError(f"{path}:{line_number}: duplicate record_id {record_id!r}")
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError(f"{path}:{line_number}: non-empty reference is required")
            if not isinstance(hypothesis, str):
                raise ValueError(f"{path}:{line_number}: hypothesis must be a string")
            seen.add(record_id)
            rows.append({
                "record_id": record_id,
                "language": language,
                "dataset_id": dataset_id,
                "dataset_revision": dataset_revision,
                "speaker_scope": speaker_scope,
                "speaker_hmac_sha256": speaker_hmac,
                "reference": normalize_text(reference),
                "hypothesis": normalize_text(hypothesis),
                "split": "dev",
            })
    if not rows:
        raise ValueError("DEV prediction file is empty")
    return rows


def analyze_rows(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(rows)
    if not rows:
        raise ValueError("DEV prediction rows are empty")
    first = rows[0]
    dataset_id = first.get("dataset_id")
    dataset_revision = first.get("dataset_revision")
    speaker_scope = first.get("speaker_scope")
    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise ValueError("dataset_id is required")
    if not isinstance(dataset_revision, str) or not SHA40_RE.fullmatch(dataset_revision):
        raise ValueError("dataset_revision must be an immutable 40-character commit SHA")
    if speaker_scope not in {"global", "language"}:
        raise ValueError("speaker_scope must be 'global' or 'language'")
    speaker_hmacs: set[str] = set()
    seen_record_ids: set[str] = set()
    for index, row in enumerate(rows):
        if row.get("split", "dev") != "dev":
            raise ValueError(f"row {index}: only DEV rows are accepted")
        record_id = str(row.get("record_id", "")).strip()
        if not record_id or record_id in seen_record_ids:
            raise ValueError(f"row {index}: record_id must be non-empty and unique")
        seen_record_ids.add(record_id)
        if row.get("dataset_id") != dataset_id or row.get("dataset_revision") != dataset_revision:
            raise ValueError("DEV residual analysis must use one pinned dataset revision")
        if row.get("speaker_scope") != speaker_scope:
            raise ValueError("DEV residual analysis must use one verified speaker scope")
        speaker_hmac = row.get("speaker_hmac_sha256")
        if not isinstance(speaker_hmac, str) or not SHA256_RE.fullmatch(speaker_hmac):
            raise ValueError(f"row {index}: a valid speaker HMAC is required")
        speaker_hmacs.add(speaker_hmac)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["language"])].append(row)

    by_language: dict[str, dict[str, Any]] = {}
    for language in sorted(grouped):
        support: Counter[str] = Counter()
        substitutions: Counter[str] = Counter()
        deletions: Counter[str] = Counter()
        insertions_after: Counter[str] = Counter()
        errors = ref_units = hyp_units = 0
        for row in grouped[language]:
            ref, hyp = graphemes(row["reference"]), graphemes(row["hypothesis"])
            ref_units += len(ref)
            hyp_units += len(hyp)
            previous_ref = "<BOS>"
            for operation, ref_unit, hyp_unit in align_graphemes(ref, hyp):
                if operation in {"M", "S", "D"}:
                    assert ref_unit is not None
                    support[ref_unit] += 1
                    if operation == "S":
                        substitutions[ref_unit] += 1
                        errors += 1
                    elif operation == "D":
                        deletions[ref_unit] += 1
                        errors += 1
                    previous_ref = ref_unit
                elif operation == "I":
                    assert hyp_unit is not None
                    insertions_after[previous_ref] += 1
                    errors += 1
        residuals = {}
        for unit in sorted(support):
            denominator = support[unit]
            sub, deleted = substitutions[unit], deletions[unit]
            inserted = insertions_after[unit]
            residuals[unit] = {
                "reference_support": denominator,
                "substitutions": sub,
                "deletions": deleted,
                "insertions_after": inserted,
                "risk": min(1.0, (sub + deleted + inserted) / denominator),
            }
        by_language[language] = {
            "utterances": len(grouped[language]),
            "reference_graphemes": ref_units,
            "hypothesis_graphemes": hyp_units,
            "grapheme_errors": errors,
            "micro_cer": errors / ref_units if ref_units else 0.0,
            "residual_by_grapheme": residuals,
            "insertion_after_bos": int(insertions_after["<BOS>"]),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "method": "PRISM-R1 development-only grapheme residual profile",
        "source_split": "dev",
        "test_accessed": False,
        "dataset_id": dataset_id,
        "dataset_revision": dataset_revision,
        "speaker_scope": speaker_scope,
        "speaker_hmac_sha256_values": sorted(speaker_hmacs),
        "speaker_count": len(speaker_hmacs),
        "normalization": NORMALIZATION,
        "language_count": len(by_language),
        "utterance_count": sum(x["utterances"] for x in by_language.values()),
        "by_language": by_language,
        "claim_boundary": "Diagnostic statistics only; no quality, speaker-disjointness or PRISM 0.2.6 claim.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = analyze_rows(_read_dev_rows(Path(args.predictions)))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "PASS",
        "output": str(output),
        "languages": result["language_count"],
        "utterances": result["utterance_count"],
        "source_split": result["source_split"],
        "test_accessed": result["test_accessed"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
