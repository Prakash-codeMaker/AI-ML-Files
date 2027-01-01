#!/usr/bin/env python3
"""Aggregate-only SOVEREIGN vs pinned Hima Indic ASR error-profile diagnostic.

Decodes the fixed 90-clip FLEURS validation manifest, aligns errors in memory,
and writes only language/system aggregates and Unicode codepoint confusion
counts. No references, hypotheses, words, or per-utterance rows are persisted.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata

from benchmark_indic_competitors import (
    LANGUAGES,
    bootstrap_delta,
    edit_distance,
    load_samples,
    native_sovereign,
    normalize,
    run_hima,
    score_rows,
    sha256_manifest,
)

EXPECTED_MANIFEST = "f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d"
SYSTEMS = ("sovereign_upstream_int4", "hima_asr_onnx_q4")


def align_ops(reference, hypothesis):
    """Levenshtein alignment with match/substitution/deletion/insertion ops."""
    n, m = len(reference), len(hypothesis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i][j] = min(
                dp[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
            )
    ops = []
    i, j = n, m
    while i or j:
        if i and j:
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                ops.append(("match" if cost == 0 else "substitution",
                            reference[i - 1], hypothesis[j - 1]))
                i -= 1
                j -= 1
                continue
        if i and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("deletion", reference[i - 1], None))
            i -= 1
            continue
        if j and dp[i][j] == dp[i][j - 1] + 1:
            ops.append(("insertion", None, hypothesis[j - 1]))
            j -= 1
            continue
        raise RuntimeError("Could not reconstruct Levenshtein alignment")
    ops.reverse()
    return ops


def char_class(char):
    if char == " ":
        return "space"
    category = unicodedata.category(char)
    if category.startswith("M"):
        return "mark"
    if category.startswith("L"):
        return "letter"
    if category.startswith("N"):
        return "number"
    return "other"


def codepoint(char):
    return f"U+{ord(char):04X}"


def character_label(char):
    return unicodedata.name(char, "UNNAMED")


def duration_bucket(seconds):
    if seconds <= 5:
        return "short_le_5s"
    if seconds <= 10:
        return "medium_5_to_10s"
    return "long_gt_10s"


def profile_system(rows):
    """Return aggregates only; raw words and utterance alignments never escape."""
    per_language = {}
    for row in rows:
        language = row["language"]
        cell = per_language.setdefault(language, {
            "examples": 0,
            "word_ops": Counter(),
            "word_substitution_distance": Counter(),
            "codepoint_ops": Counter(),
            "codepoint_class_ops": Counter(),
            "codepoint_confusions": Counter(),
            "duration_bins": {},
        })
        ref = normalize(row["reference"])
        hyp = normalize(row["hypothesis"])
        ref_words, hyp_words = ref.split(), hyp.split()
        for op, source, target in align_ops(ref_words, hyp_words):
            if op == "match":
                continue
            cell["word_ops"][op] += 1
            if op == "substitution":
                distance = edit_distance(source, target)
                label = "near_1_codepoint" if distance == 1 else (
                    "moderate_2_codepoints" if distance == 2 else "distant_ge_3_codepoints"
                )
                cell["word_substitution_distance"][label] += 1

        for op, source, target in align_ops(ref, hyp):
            if op == "match":
                continue
            cell["codepoint_ops"][op] += 1
            char = source if source is not None else target
            cell["codepoint_class_ops"][f"{op}:{char_class(char)}"] += 1
            if op == "substitution":
                cell["codepoint_confusions"][(source, target)] += 1

        bucket = duration_bucket(float(row["duration"]))
        duration_cell = cell["duration_bins"].setdefault(bucket, {
            "examples": 0, "word_errors": 0, "reference_words": 0,
            "character_errors": 0, "reference_codepoints": 0,
        })
        duration_cell["examples"] += 1
        duration_cell["word_errors"] += edit_distance(ref_words, hyp_words)
        duration_cell["reference_words"] += len(ref_words)
        duration_cell["character_errors"] += edit_distance(ref, hyp)
        duration_cell["reference_codepoints"] += len(ref)
        cell["examples"] += 1

    result = {}
    for language, cell in per_language.items():
        duration = {}
        for name, values in cell["duration_bins"].items():
            duration[name] = {
                **values,
                "wer": values["word_errors"] / max(1, values["reference_words"]),
                "cer": values["character_errors"] / max(1, values["reference_codepoints"]),
            }
        top_confusions = [
            {
                "reference_codepoint": codepoint(source),
                "reference_unicode_name": character_label(source),
                "hypothesis_codepoint": codepoint(target),
                "hypothesis_unicode_name": character_label(target),
                "count": count,
            }
            for (source, target), count in cell["codepoint_confusions"].most_common(15)
        ]
        result[language] = {
            "examples": cell["examples"],
            "word_edit_operations": dict(sorted(cell["word_ops"].items())),
            "word_substitution_character_distance": dict(sorted(cell["word_substitution_distance"].items())),
            "codepoint_edit_operations": dict(sorted(cell["codepoint_ops"].items())),
            "codepoint_edit_class_operations": dict(sorted(cell["codepoint_class_ops"].items())),
            "top_codepoint_substitutions": top_confusions,
            "duration_buckets": duration,
        }
    return result


def paired_clip_outcomes(base_scored, candidate_scored):
    base = {row["audio_sha256"]: row for row in base_scored}
    candidate = {row["audio_sha256"]: row for row in candidate_scored}
    if set(base) != set(candidate) or len(base) != 90:
        raise RuntimeError("Systems did not return exactly the same 90 audio hashes")
    output = {}
    for language in LANGUAGES:
        rows = [base[key] for key in base if base[key]["language"] == language]
        keys = [row["audio_sha256"] for row in rows]
        word = Counter()
        char = Counter()
        for key in keys:
            b, c = base[key], candidate[key]
            word["hima_fewer_errors" if c["word_errors"] < b["word_errors"] else
                 "sovereign_fewer_errors" if b["word_errors"] < c["word_errors"] else "tie"] += 1
            char["hima_fewer_errors" if c["char_errors"] < b["char_errors"] else
                 "sovereign_fewer_errors" if b["char_errors"] < c["char_errors"] else "tie"] += 1
        output[language] = {"word_error_clip_outcomes": dict(sorted(word.items())),
                            "character_error_clip_outcomes": dict(sorted(char.items()))}
    return output


def self_test():
    ops = align_ops(list("କଖଗ"), list("କଘଗ"))
    assert [item[0] for item in ops] == ["match", "substitution", "match"]
    ops = align_ops(["one", "two"], ["one", "three", "four"])
    assert sum(item[0] != "match" for item in ops) == 2
    assert duration_bucket(5) == "short_le_5s"
    assert duration_bucket(7) == "medium_5_to_10s"
    assert duration_bucket(12) == "long_gt_10s"
    print({"self_test": "passed", "raw_text_persistence": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-root", type=Path)
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--validation-summary", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    for name in ("native_root", "validation_dir", "validation_summary", "output"):
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required unless --self-test is used")

    samples = load_samples(args.validation_dir.resolve(), args.validation_summary.resolve())
    manifest_hash = sha256_manifest(samples)
    if manifest_hash != EXPECTED_MANIFEST:
        raise RuntimeError(f"Unexpected benchmark manifest: {manifest_hash}")
    if sum(len(samples[language]) for language in LANGUAGES) != 90:
        raise RuntimeError("Expected 90 FLEURS validation clips")
    metrics_by_system, scored_by_system, profiles, metadata = {}, {}, {}, {}

    baseline_rows, metadata[SYSTEMS[0]] = native_sovereign(samples, args.native_root.resolve())
    hima_rows, metadata[SYSTEMS[1]] = run_hima(samples)
    for name, rows in ((SYSTEMS[0], baseline_rows), (SYSTEMS[1], hima_rows)):
        if len(rows) != 90:
            raise RuntimeError(f"{name} returned {len(rows)} rather than 90 rows")
        metrics_by_system[name], scored_by_system[name] = score_rows(rows)
        profiles[name] = profile_system(rows)

    paired = bootstrap_delta(
        scored_by_system[SYSTEMS[0]], scored_by_system[SYSTEMS[1]], iterations=2000
    )
    report = {
        "status": "completed",
        "experiment": "SOVEREIGN vs Hima aggregate Indic ASR error profile",
        "dataset": "google/fleurs",
        "split": "validation",
        "clips_per_language": 30,
        "total_clips": 90,
        "manifest_sha256": manifest_hash,
        "publisher_test_split_accessed": False,
        "systems": {
            name: {"metadata": metadata[name], "metrics": metrics_by_system[name],
                   "error_profile": profiles[name]}
            for name in SYSTEMS
        },
        "hima_minus_sovereign_paired_bootstrap": paired,
        "paired_clip_outcomes": paired_clip_outcomes(
            scored_by_system[SYSTEMS[0]], scored_by_system[SYSTEMS[1]]
        ),
        "normalization": "Same Unicode NFC + casefold + Unicode letter/number/mark filtering and whitespace normalization as benchmark comparator.",
        "alignment": "Levenshtein codepoint and word-token edit alignment; word substitutions are grouped by character edit distance 1, 2, or >=3.",
        "privacy": "Only language/system aggregates, duration-bucket aggregates and Unicode codepoint confusion counts are persisted; no references, hypotheses, words, or per-utterance metrics are saved.",
        "promotion_eligible": False,
        "interpretation": "Diagnostic only. FLEURS is read speech; use this profile to prioritize error analysis, not to infer real-world conversational accuracy.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "completed",
        "manifest_sha256": manifest_hash,
        "sovereign_macro_wer_pct": round(100 * metrics_by_system[SYSTEMS[0]]["macro_wer"], 3),
        "hima_macro_wer_pct": round(100 * metrics_by_system[SYSTEMS[1]]["macro_wer"], 3),
        "sovereign_hima_error_profiles": "aggregate-only",
        "publisher_test_split_accessed": False,
    }), flush=True)


if __name__ == "__main__":
    main()
