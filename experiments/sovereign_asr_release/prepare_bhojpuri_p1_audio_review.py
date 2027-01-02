#!/usr/bin/env python3
"""Build a compact, speaker-diverse P1 audio-review batch.

This script only packages clips for human listening. It never approves,
rewrites, or rejects any transcript and excludes the sealed test partition.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

NUMBER_WORDS = {
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "eleven", "twelve", "twenty", "thirty",
}
FINANCE_TERMS = {
    "bank", "debit", "credit", "card", "number", "account", "cash",
    "transfer", "bill", "payment", "pay", "upi", "atm", "code",
    "mobile", "app", "bhim", "freecharge", "phone",
}
DOMAIN_TERMS = {
    "doctor", "hospital", "medicine", "operation", "paralysis",
    "school", "teacher", "student", "oxygen", "tractor", "scooty",
    "gas", "licence", "license",
}

def terms_for(row: dict[str, str]) -> list[str]:
    return [x.strip() for x in (row.get("bracketed_latin_terms") or "").split("|") if x.strip()]

def category_for(terms: list[str]) -> str:
    low = {t.casefold() for t in terms}
    if any(len(t) == 1 and t.isalpha() for t in terms):
        return "letter_or_acronym"
    if low & NUMBER_WORDS:
        return "number_gloss"
    if low & FINANCE_TERMS:
        return "finance_or_digital_service"
    if low & DOMAIN_TERMS:
        return "domain_vocabulary"
    return "general_loanword_or_gloss"

def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))

def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def choose_batch(rows: list[dict[str, str]], max_samples: int) -> list[dict[str, Any]]:
    p1 = []
    for row in rows:
        if row.get("split") not in {"train", "dev"}:
            continue
        flags = {x for x in (row.get("flags") or "").split("|") if x}
        if flags != {"bracketed_latin_gloss"}:
            continue
        item = dict(row)
        item["terms_list"] = terms_for(row)
        item["review_category"] = category_for(item["terms_list"])
        try:
            item["duration_float"] = float(row.get("duration_seconds") or 0)
        except ValueError:
            item["duration_float"] = 0.0
        p1.append(item)

    if not p1:
        raise ValueError("No exact-P1 rows found (flags must equal bracketed_latin_gloss).")
    districts = sorted({r.get("district", "unknown") for r in p1})
    speakers: set[str] = set()
    selected: list[dict[str, Any]] = []
    target = min(max_samples, len(p1))
    per_district = max(1, target // max(len(districts), 1))
    district_counts = Counter()
    scenario_counts = Counter()
    category_counts = Counter()
    term_counts = Counter()

    def rank(row):
        cat = row["review_category"]
        terms = set(t.casefold() for t in row["terms_list"])
        novel_terms = sum(1 for t in terms if term_counts[t] == 0)
        rare_terms = sum(1 / (1 + term_counts[t]) for t in terms)
        cat_novel = 1 / (1 + category_counts[cat])
        duration_pref = 1.0 if 2.0 <= row["duration_float"] <= 15.0 else 0.0
        return (novel_terms, cat_novel, rare_terms, duration_pref, -row["duration_float"], row["sample_id"])

    remaining = p1[:]
    while remaining and len(selected) < target:
        progress = False
        for district in districts:
            if district_counts[district] >= per_district or len(selected) >= target:
                continue
            district_target = min(per_district, target - len(selected))
            ext_quota = round(district_target * 2 / 3)
            scenario = "Extempore" if scenario_counts[(district, "Extempore")] < ext_quota else "Read"
            candidates = [
                r for r in remaining
                if r.get("district") == district and r.get("scenario") == scenario
                and r.get("speaker_id") not in speakers
            ]
            if not candidates:
                alternate = "Read" if scenario == "Extempore" else "Extempore"
                candidates = [
                    r for r in remaining
                    if r.get("district") == district and r.get("scenario") == alternate
                    and r.get("speaker_id") not in speakers
                ]
            if not candidates:
                candidates = [
                    r for r in remaining
                    if r.get("district") == district and r.get("speaker_id") not in speakers
                ]
            if not candidates:
                continue
            best = max(candidates, key=rank)
            selected.append(best)
            remaining.remove(best)
            speakers.add(best.get("speaker_id", ""))
            district_counts[district] += 1
            scenario_counts[(district, best.get("scenario", "unknown"))] += 1
            category_counts[best["review_category"]] += 1
            term_counts.update(set(t.casefold() for t in best["terms_list"]))
            progress = True
        if not progress:
            break

    while remaining and len(selected) < target:
        candidates = [r for r in remaining if r.get("speaker_id") not in speakers]
        if not candidates:
            break
        best = max(candidates, key=rank)
        selected.append(best)
        remaining.remove(best)
        speakers.add(best.get("speaker_id", ""))
        district_counts[best.get("district", "unknown")] += 1
        scenario_counts[(best.get("district", "unknown"), best.get("scenario", "unknown"))] += 1
        category_counts[best["review_category"]] += 1
        term_counts.update(set(t.casefold() for t in best["terms_list"]))
    return selected

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review-queue", type=Path, required=True)
    p.add_argument("--audio-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-samples", type=int, default=30)
    args = p.parse_args()
    if args.max_samples < 1:
        raise SystemExit("--max-samples must be positive")
    root = args.audio_root.resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected = choose_batch(read_rows(args.review_queue), args.max_samples)
    audio_dir = output / "audio"
    audio_dir.mkdir(exist_ok=True)
    exported = []
    for index, row in enumerate(selected, 1):
        src = (root / str(row["audio_filepath"])).resolve()
        if root not in src.parents or not src.is_file():
            raise FileNotFoundError(f"missing or unsafe source audio for {row['sample_id']}: {src}")
        if src.read_bytes()[:4] != b"RIFF":
            raise ValueError(f"source audio is not a WAV: {src}")
        filename = f"{index:02d}_{row['sample_id']}.wav"
        shutil.copy2(src, audio_dir / filename)
        out = dict(row)
        out["batch_order"] = index
        out["audio_file"] = f"audio/{filename}"
        out.pop("terms_list", None)
        out.pop("duration_float", None)
        exported.append(out)

    fields = [
        "batch_order", "sample_id", "split", "speaker_id", "district", "scenario",
        "duration_seconds", "review_category", "bracketed_latin_terms", "raw_text",
        "audio_filepath", "audio_file", "review_priority_reason"
    ]
    write_csv(output / "p1_audio_review_batch.csv", exported, fields)
    write_csv(
        output / "p1_decisions_template.csv",
        [{"sample_id": r["sample_id"], "decision": "", "approved_text": ""} for r in exported],
        ["sample_id", "decision", "approved_text"],
    )
    summary = {
        "status": "P1_AUDIO_REVIEW_BATCH_READY",
        "selected_rows": len(exported),
        "selection_policy": "district-balanced; one clip per speaker; read/extempore balancing; lexical-category and term diversity",
        "district_counts": dict(Counter(r["district"] for r in exported)),
        "scenario_counts": dict(Counter(r["scenario"] for r in exported)),
        "category_counts": dict(Counter(r["review_category"] for r in exported)),
        "unique_speakers": len({r["speaker_id"] for r in exported}),
        "test_data_accessed": False,
        "human_decisions_applied": 0,
        "note": "Listening batch only. No row is approved, rewritten or rejected automatically."
    }
    (output / "batch_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    readme = """# SOVEREIGN Bhojpuri P1 audio review batch

This batch contains exact-P1 rows: their only flag is bracketed_latin_gloss.
The sample uses one clip per speaker and balances districts and read/extempore speech
while seeking coverage of different bracketed terms.

## Review procedure

1. Open p1_audio_review_batch.csv and play the corresponding audio_file WAV.
2. Compare the recording with raw_text.
3. Decide whether bracketed Latin is an editorial gloss, a spoken English word,
   a letter/acronym spelling, a number rendering, or another convention.
4. Enter APPROVE plus the complete corrected target, or REJECT with an empty target,
   in p1_decisions_template.csv.
5. Do not automatically apply a convention to all P1 rows based on this small sample.

No test data is included. No automatic corrections or approvals were made.
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
