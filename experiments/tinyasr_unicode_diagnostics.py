"""Aggregate-only Unicode error diagnostics for Indic ASR hypotheses.

The module aligns Unicode grapheme clusters and emits category counts only.
It never returns or persists the reference text, hypothesis text, or aligned
character sequences.
"""
from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping

import regex


def _normalize(value: str) -> str:
    value = unicodedata.normalize("NFC", str(value or "")).casefold()
    chars = []
    for char in value:
        category = unicodedata.category(char)
        chars.append(char if category[0] in {"L", "N", "M"} or char.isspace() else " ")
    return " ".join("".join(chars).split())


def _features(cluster: str) -> set[str]:
    features: set[str] = set()
    for char in cluster:
        codepoint = ord(char)
        name = unicodedata.name(char, "")
        category = unicodedata.category(char)
        if 0x0900 <= codepoint <= 0x097F and category.startswith("L"):
            features.add("devanagari_letter")
        if "VOWEL SIGN" in name:
            features.add("dependent_vowel_sign")
        if codepoint == 0x093C or name.endswith("NUKTA"):
            features.add("nukta")
        if codepoint == 0x094D or name.endswith("VIRAMA"):
            features.add("virama_halant")
        if codepoint in {0x0901, 0x0902, 0x0903}:
            features.add("nasal_or_visarga_mark")
        if category.startswith("M"):
            features.add("combining_mark")
        if category.startswith("N"):
            features.add("number")
        if category.startswith("L") and "devanagari_letter" not in features:
            features.add("other_script_letter")
        if char.isspace():
            features.add("whitespace")
    if not features:
        features.add("other")
    return features


def _class(cluster: str) -> str:
    features = _features(cluster)
    for feature in (
        "nukta",
        "virama_halant",
        "dependent_vowel_sign",
        "nasal_or_visarga_mark",
        "devanagari_letter",
        "other_script_letter",
        "number",
        "combining_mark",
        "whitespace",
    ):
        if feature in features:
            return feature
    return "other"


def _alignment(reference: list[str], hypothesis: list[str]) -> list[tuple[str, str | None, str | None]]:
    """Return deterministic edit operations; inputs are grapheme tokens."""
    rows, cols = len(reference), len(hypothesis)
    dp = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(rows + 1):
        dp[i][0] = i
    for j in range(cols + 1):
        dp[0][j] = j
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            substitution = dp[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1])
            deletion = dp[i - 1][j] + 1
            insertion = dp[i][j - 1] + 1
            dp[i][j] = min(substitution, deletion, insertion)

    operations: list[tuple[str, str | None, str | None]] = []
    i, j = rows, cols
    while i or j:
        if i and j and reference[i - 1] == hypothesis[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            operations.append(("match", reference[i - 1], hypothesis[j - 1]))
            i -= 1
            j -= 1
            continue

        candidates = []
        if i and j:
            candidates.append((dp[i - 1][j - 1] + 1, 0, "substitution"))
        if i:
            candidates.append((dp[i - 1][j] + 1, 1, "deletion"))
        if j:
            candidates.append((dp[i][j - 1] + 1, 2, "insertion"))
        cost, _priority, operation = min(candidates)
        if cost != dp[i][j]:
            raise RuntimeError("Unicode diagnostic alignment failed")
        if operation == "substitution":
            operations.append((operation, reference[i - 1], hypothesis[j - 1]))
            i -= 1
            j -= 1
        elif operation == "deletion":
            operations.append((operation, reference[i - 1], None))
            i -= 1
        else:
            operations.append((operation, None, hypothesis[j - 1]))
            j -= 1
    operations.reverse()
    return operations


def unicode_error_profile(reference: str, hypothesis: str) -> dict[str, Any]:
    """Return per-utterance category counts only; no text is retained."""
    ref = regex.findall(r"\\X", _normalize(reference))
    hyp = regex.findall(r"\\X", _normalize(hypothesis))
    substitutions: Counter[str] = Counter()
    deletions: Counter[str] = Counter()
    insertions: Counter[str] = Counter()
    feature_edits: Counter[str] = Counter()
    operation_counts: Counter[str] = Counter()

    for operation, ref_cluster, hyp_cluster in _alignment(ref, hyp):
        operation_counts[operation] += 1
        if operation == "match":
            continue
        ref_class = _class(ref_cluster) if ref_cluster is not None else None
        hyp_class = _class(hyp_cluster) if hyp_cluster is not None else None
        if operation == "substitution":
            substitutions[f"{ref_class}->{hyp_class}"] += 1
        elif operation == "deletion":
            deletions[str(ref_class)] += 1
        elif operation == "insertion":
            insertions[str(hyp_class)] += 1
        touched = set()
        if ref_cluster is not None:
            touched.update(_features(ref_cluster))
        if hyp_cluster is not None:
            touched.update(_features(hyp_cluster))
        for feature in touched:
            if feature in {
                "dependent_vowel_sign",
                "nukta",
                "virama_halant",
                "nasal_or_visarga_mark",
                "devanagari_letter",
                "combining_mark",
            }:
                feature_edits[feature] += 1

    return {
        "operations": dict(sorted(operation_counts.items())),
        "substitutions_by_class": dict(sorted(substitutions.items())),
        "deletions_by_class": dict(sorted(deletions.items())),
        "insertions_by_class": dict(sorted(insertions.items())),
        "indic_feature_edit_touches": dict(sorted(feature_edits.items())),
    }


def aggregate_unicode_profiles(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Sum diagnostic counts by language; output contains no utterance identifiers."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        profile = row.get("unicode_error_profile")
        if not isinstance(profile, Mapping):
            raise ValueError("benchmark row is missing its Unicode error profile")
        grouped[str(row.get("language") or "unknown")].append(profile)

    result: dict[str, Any] = {}
    for language, profiles in sorted(grouped.items()):
        operations: Counter[str] = Counter()
        substitutions: Counter[str] = Counter()
        deletions: Counter[str] = Counter()
        insertions: Counter[str] = Counter()
        features: Counter[str] = Counter()
        for profile in profiles:
            operations.update(profile.get("operations", {}))
            substitutions.update(profile.get("substitutions_by_class", {}))
            deletions.update(profile.get("deletions_by_class", {}))
            insertions.update(profile.get("insertions_by_class", {}))
            features.update(profile.get("indic_feature_edit_touches", {}))
        result[language] = {
            "clips": len(profiles),
            "operations": dict(sorted(operations.items())),
            "substitutions_by_class": dict(sorted(substitutions.items())),
            "deletions_by_class": dict(sorted(deletions.items())),
            "insertions_by_class": dict(sorted(insertions.items())),
            "indic_feature_edit_touches": dict(sorted(features.items())),
        }
    return {
        "unit": "Unicode extended grapheme cluster",
        "normalization": "NFC + casefold; punctuation becomes spaces; retain Unicode letters, numbers and marks",
        "privacy": "aggregate category counts only; no text, hypotheses, audio or sample identifiers",
        "by_language": result,
    }
