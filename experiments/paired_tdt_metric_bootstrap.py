#!/usr/bin/env python3
"""Paired stratified clip-bootstrap over counts only; no audio or transcripts."""
from __future__ import annotations
import argparse
import json
import random
from pathlib import Path

REQUIRED = ("word_errors", "reference_words", "char_errors", "reference_characters")
FORBIDDEN = {"reference", "hypothesis", "transcript", "text", "audio", "audio_filepath", "waveform", "source_audio_sha256"}


def load_counts(path, label):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return load_counts_from_data(data, label)


def load_counts_from_data(data, label="input"):
    if not isinstance(data, dict):
        raise TypeError(f"{label}: expected a JSON object")
    if data.get("status") != "completed" or data.get("publisher_test_split_accessed") is not False:
        raise ValueError(f"{label}: invalid completion or TEST boundary")
    metrics = data.get("metrics", {})
    if not isinstance(metrics, dict):
        raise TypeError(f"{label}: metrics must be a JSON object")
    if data.get("raw_audio_or_per_utterance_hypotheses_included", False) is not False:
        raise ValueError(f"{label}: raw audio or per-utterance hypotheses are forbidden")
    rows = metrics.get("per_clip_error_counts")
    if metrics.get("per_clip_error_counts_only") is not True or not isinstance(rows, list) or not rows:
        raise ValueError(f"{label}: missing counts-only per-clip rows")
    grouped = {}
    for row in rows:
        if FORBIDDEN.intersection(k.lower() for k in row):
            raise ValueError(f"{label}: raw speech content is forbidden")
        lang = str(row.get("language") or "")
        idx = row.get("clip_index")
        if not lang or isinstance(idx, bool) or not isinstance(idx, int) or idx < 0:
            raise ValueError(f"{label}: invalid clip key")
        for key in REQUIRED:
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{label}: invalid {key}")
        if row["reference_words"] <= 0 or row["reference_characters"] <= 0:
            raise ValueError(f"{label}: empty reference")
        for key in ("hypothesis_words", "hypothesis_characters", "emitted_tokens"):
            if key in row and (isinstance(row[key], bool) or not isinstance(row[key], int) or row[key] < 0):
                raise ValueError(f"{label}: invalid {key}")
        if "blank_output" in row and not isinstance(row["blank_output"], bool):
            raise ValueError(f"{label}: invalid blank_output")
        grouped.setdefault(lang, []).append({key: row[key] for key in (
            "clip_index", "word_errors", "reference_words", "char_errors",
            "reference_characters", "hypothesis_words", "hypothesis_characters",
            "emitted_tokens", "blank_output"
        ) if key in row})
    declared_languages = metrics.get("languages")
    if declared_languages is not None:
        if not isinstance(declared_languages, dict) or sorted(declared_languages) != sorted(grouped):
            raise ValueError(f"{label}: declared language summaries differ from clip rows")
        for lang, clips in grouped.items():
            declared = declared_languages[lang]
            if not isinstance(declared, dict) or declared.get("examples") != len(clips):
                raise ValueError(f"{label}: example count mismatch for {lang}")
    declared_examples = metrics.get("examples")
    if declared_examples is not None and declared_examples != sum(map(len, grouped.values())):
        raise ValueError(f"{label}: total example count mismatch")
    for lang, clips in grouped.items():
        clips.sort(key=lambda x: x["clip_index"])
        indices = [x["clip_index"] for x in clips]
        if len(indices) != len(set(indices)):
            raise ValueError(f"{label}: duplicate clip ids in {lang}")
    return grouped


def aggregate(grouped):
    per_lang = {}
    totals = {"word_errors": 0, "reference_words": 0, "char_errors": 0, "reference_characters": 0,
              "hypothesis_words": 0, "hypothesis_characters": 0, "blank_outputs": 0}
    for lang in sorted(grouped):
        clips = grouped[lang]
        sums = {key: sum(x.get(key, 0) for x in clips) for key in totals}
        wer = sums["word_errors"] / sums["reference_words"]
        cer = sums["char_errors"] / sums["reference_characters"]
        per_lang[lang] = {"examples": len(clips), "wer": wer, "cer": cer, **sums}
        for key in totals:
            totals[key] += sums[key]
    return {
        "macro_wer": sum(x["wer"] for x in per_lang.values()) / len(per_lang),
        "macro_cer": sum(x["cer"] for x in per_lang.values()) / len(per_lang),
        "micro_wer": totals["word_errors"] / totals["reference_words"],
        "micro_cer": totals["char_errors"] / totals["reference_characters"],
        "per_language": per_lang,
        **totals,
    }


def quantile(values, p):
    pos = p * (len(values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] * (1 - (pos - lo)) + values[hi] * (pos - lo)


def compare(base, cand, bootstrap_samples, seed):
    langs = sorted(base)
    if langs != sorted(cand) or len(langs) < 2:
        raise ValueError("Language sets differ or too few languages")
    counts = {}
    for lang in langs:
        b, c = base[lang], cand[lang]
        if len(b) != len(c) or len(b) < 2:
            raise ValueError(f"{lang}: candidate/base sample sizes differ")
        for x, y in zip(b, c):
            if x["clip_index"] != y["clip_index"]:
                raise ValueError(f"{lang}: not paired by clip")
            if x["reference_words"] != y["reference_words"] or x["reference_characters"] != y["reference_characters"]:
                raise ValueError(f"{lang}: reference count mismatch")
        counts[lang] = len(b)

    bm, cm = aggregate(base), aggregate(cand)
    metric_names = ("macro_wer", "macro_cer", "micro_wer", "micro_cer")
    deltas = {m: [] for m in metric_names}
    rng = random.Random(seed)
    for _ in range(bootstrap_samples):
        bs, cs = {}, {}
        for lang in langs:
            n = len(base[lang])
            idxs = [rng.randrange(n) for _ in range(n)]
            bs[lang] = [base[lang][i] for i in idxs]
            cs[lang] = [cand[lang][i] for i in idxs]
        ba, ca = aggregate(bs), aggregate(cs)
        for m in metric_names:
            deltas[m].append(ca[m] - ba[m])

    ci = {}
    for m in metric_names:
        values = sorted(deltas[m])
        lower, upper = quantile(values, 0.025), quantile(values, 0.975)
        ci[m] = {
            "lower": lower, "upper": upper,
            "ci_excludes_zero": upper < 0 or lower > 0,
            "interpretation": "candidate_better" if upper < 0 else "candidate_worse" if lower > 0 else "inconclusive",
        }
    per_language = {}
    for lang in langs:
        b, c = bm["per_language"][lang], cm["per_language"][lang]
        per_language[lang] = {
            "clips": b["examples"],
            "baseline_wer": b["wer"], "candidate_wer": c["wer"],
            "wer_delta_candidate_minus_baseline": c["wer"] - b["wer"],
            "baseline_cer": b["cer"], "candidate_cer": c["cer"],
            "cer_delta_candidate_minus_baseline": c["cer"] - b["cer"],
        }
    return {
        "status": "completed",
        "experiment": "SOVEREIGN 64-update cautious Indic Zapformer paired extended DEV evaluation",
        "languages": langs, "examples": sum(counts.values()), "clips_per_language": counts,
        "baseline": {m: bm[m] for m in metric_names},
        "candidate": {m: cm[m] for m in metric_names},
        "delta_candidate_minus_baseline": {m: cm[m] - bm[m] for m in metric_names},
        "paired_clip_bootstrap_95pct_ci": ci,
        "bootstrap": {
            "method": "stratified paired bootstrap; resample paired clips within each language",
            "replicates": bootstrap_samples, "seed": seed,
            "resampling_unit": "clip", "speaker_clustered": False,
        },
        "per_language": per_language,
        "baseline_output_lengths": {m: bm[m] for m in ("hypothesis_words", "hypothesis_characters", "blank_outputs")},
        "candidate_output_lengths": {m: cm[m] for m in ("hypothesis_words", "hypothesis_characters", "blank_outputs")},
        "publisher_test_split_accessed": False,
        "historical_validation_exposures_excluded_by_ledger": True,
        "raw_audio_or_per_utterance_hypotheses_included": False,
        "per_clip_error_counts_only": True,
        "promotion_eligible": False,
        "interpretation": "Read-speech DEV only; clip-level intervals are not speaker-clustered and do not establish conversational robustness or universal superiority.",
    }


def self_test():
    def summary(errors, char_errors):
        rows = []
        for lang in ("as", "bn", "or"):
            for i in range(8):
                rows.append({
                    "language": lang, "clip_index": i, "word_errors": errors,
                    "reference_words": 20, "hypothesis_words": 20,
                    "char_errors": char_errors, "reference_characters": 100,
                    "hypothesis_characters": 100, "blank_output": False,
                })
        return {"status": "completed", "publisher_test_split_accessed": False,
                "metrics": {"per_clip_error_counts": rows, "per_clip_error_counts_only": True}}
    a_summary = summary(4, 10)
    b_summary = summary(4, 10)
    c_summary = summary(3, 8)
    a = load_counts_from_data(a_summary, "self-test")
    b = load_counts_from_data(b_summary, "self-test")
    c = load_counts_from_data(c_summary, "self-test")
    identical = compare(a, b, 200, 7)
    improved = compare(a, c, 200, 7)
    assert all(abs(v) < 1e-12 for v in identical["delta_candidate_minus_baseline"].values())
    assert improved["paired_clip_bootstrap_95pct_ci"]["macro_wer"]["upper"] < 0
    print({"status": "passed", "checks": ["identical-checkpoints-zero-delta", "paired-bootstrap-detects-known-improvement"]})


def load_object(data):
    if data.get("status") != "completed" or data.get("publisher_test_split_accessed") is not False:
        raise ValueError("bad self-test summary")
    grouped = {}
    for row in data["metrics"]["per_clip_error_counts"]:
        grouped.setdefault(row["language"], []).append({k: v for k, v in row.items() if k in (
            "clip_index", "word_errors", "reference_words", "char_errors", "reference_characters",
            "hypothesis_words", "hypothesis_characters", "blank_output"
        )})
    for rows in grouped.values():
        rows.sort(key=lambda x: x["clip_index"])
    return grouped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        if not (args.baseline and args.candidate and args.output):
            return
    if not (args.baseline and args.candidate and args.output):
        parser.error("provide --self-test or all three file paths")
    if not 1000 <= args.bootstrap_samples <= 100000:
        parser.error("bootstrap-samples must be between 1000 and 100000")
    base_json = json.loads(args.baseline.read_text(encoding="utf-8"))
    cand_json = json.loads(args.candidate.read_text(encoding="utf-8"))
    base, cand = load_counts_from_data(base_json), load_counts_from_data(cand_json)
    result = compare(base, cand, args.bootstrap_samples, args.seed)
    result["baseline_checkpoint_sha256"] = base_json.get("checkpoint_sha256")
    result["candidate_checkpoint_sha256"] = cand_json.get("checkpoint_sha256")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
