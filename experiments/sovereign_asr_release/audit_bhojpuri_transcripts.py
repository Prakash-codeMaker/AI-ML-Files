#!/usr/bin/env python3
"""Conservative, auditable Bhojpuri transcript QA and training-manifest builder.

Raw text is never overwritten. Ambiguous targets are withheld until a human
adds an explicit APPROVE/REJECT decision and, for approvals, an approved_text.
Test data is intentionally not accepted by this script.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TAG_RE = re.compile(r"<[^<>]{1,80}>")
LATIN_RE = re.compile(r"[A-Za-z]")
DIGIT_RE = re.compile(r"[0-9०-९]")
WHITESPACE_RE = re.compile(r"\s+")
PUNCTUATION = {"।", "॥", ",", ".", "?", "!", ";", ":", "-", "—", "'", '"', "(", ")", "[", "]", "{", "}", "/", "\\", "…", "·"}
DEVANAGARI_START, DEVANAGARI_END = 0x0900, 0x097F

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows

def normalize_for_duplicate(text: str) -> str:
    text = unicodedata.normalize("NFC", text).casefold()
    return WHITESPACE_RE.sub(" ", text).strip()

def _is_devanagari(ch: str) -> bool:
    return DEVANAGARI_START <= ord(ch) <= DEVANAGARI_END

def inspect_text(text: str) -> dict[str, Any]:
    raw = text if isinstance(text, str) else ""
    tags = TAG_RE.findall(raw)
    text_without_tags = TAG_RE.sub(" ", raw)
    proposed = WHITESPACE_RE.sub(" ", text_without_tags).strip()

    # Separate bracketed Latin renderings from Latin outside square brackets.
    # The dataset documentation does not define this convention, so both are
    # withheld for review; neither is removed or assumed to be spoken.
    bracketed_terms = re.findall(r"\[([^\]]*)\]", text_without_tags)
    bracketed_latin_count = sum(len(LATIN_RE.findall(term)) for term in bracketed_terms)
    text_without_bracketed_terms = re.sub(r"\[[^\]]*\]", " ", text_without_tags)
    latin_outside_brackets = LATIN_RE.findall(text_without_bracketed_terms)

    flags: list[str] = []
    if not raw.strip():
        flags.append("empty_text")
    if tags:
        flags.append("annotation_markup")
    if bracketed_latin_count:
        flags.append("bracketed_latin_gloss")
    if latin_outside_brackets:
        flags.append("latin_script_or_code_switch")
    digits = DIGIT_RE.findall(text_without_tags)
    if digits:
        flags.append("numeric_token")
    letters = [
        ch for ch in text_without_bracketed_terms
        if unicodedata.category(ch).startswith("L")
    ]
    other_script_letters = [ch for ch in letters if not _is_devanagari(ch)]
    if other_script_letters and not latin_outside_brackets:
        flags.append("non_devanagari_script")
    if not proposed:
        flags.append("annotation_only_no_lexical_target")
    if len(proposed) < 3:
        flags.append("very_short_target")
    if len(proposed) > 400:
        flags.append("long_target_review")
    if re.search(r"(.)\1{5,}", proposed):
        flags.append("long_character_run")
    if "\ufffd" in raw or any(unicodedata.category(ch) == "Co" for ch in raw):
        flags.append("invalid_or_private_use_character")
    return {
        "raw_text": raw,
        "proposed_text_after_tag_removal": proposed,
        "annotation_tags": tags,
        "bracketed_latin_terms": [term for term in bracketed_terms if LATIN_RE.search(term)],
        "bracketed_latin_char_count": bracketed_latin_count,
        "latin_outside_brackets_char_count": len(latin_outside_brackets),
        "digit_char_count": len(digits),
        "non_devanagari_letters": sorted(set(other_script_letters)),
        "flags": sorted(set(flags)),
        "eligible_without_human_review": len(flags) == 0,
    }

def load_decisions(path: Path | None, allowed_ids: set[str]) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    decisions: dict[str, dict[str, str]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"sample_id", "decision", "approved_text"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"decision CSV must contain columns {sorted(required)}")
        for line_no, row in enumerate(reader, 2):
            sample_id = str(row.get("sample_id") or "").strip()
            decision = str(row.get("decision") or "").strip().upper()
            approved_text = str(row.get("approved_text") or "").strip()
            if not sample_id:
                raise ValueError(f"decision CSV line {line_no}: empty sample_id")
            if sample_id not in allowed_ids:
                raise ValueError(f"decision CSV line {line_no}: unknown/non-review sample {sample_id}")
            if sample_id in decisions:
                raise ValueError(f"decision CSV line {line_no}: duplicate decision for {sample_id}")
            if decision not in {"APPROVE", "REJECT"}:
                raise ValueError(f"decision CSV line {line_no}: decision must be APPROVE or REJECT")
            if decision == "APPROVE":
                if not approved_text:
                    raise ValueError(f"decision CSV line {line_no}: APPROVE requires approved_text")
                if TAG_RE.search(approved_text):
                    raise ValueError(f"decision CSV line {line_no}: approved_text may not contain annotation tags")
            elif approved_text:
                raise ValueError(f"decision CSV line {line_no}: REJECT must not supply approved_text")
            decisions[sample_id] = {"decision": decision, "approved_text": approved_text}
    return decisions

def audit_split(
    split_name: str,
    rows: list[dict[str, Any]],
    metadata_by_id: dict[str, dict[str, Any]],
    decisions: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], Counter[str]]:
    ready: list[dict[str, Any]] = []
    review: list[dict[str, Any]] = []
    audit: list[dict[str, Any]] = []
    flag_counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    for row in rows:
        sample_id = str(row.get("id") or "").strip()
        if not sample_id or sample_id in seen_ids:
            raise ValueError(f"{split_name}: missing or duplicate sample id {sample_id!r}")
        seen_ids.add(sample_id)
        if row.get("lang") != "bho":
            raise ValueError(f"{split_name}:{sample_id}: expected lang='bho'")
        if not isinstance(row.get("text"), str):
            raise ValueError(f"{split_name}:{sample_id}: text must be a string")
        meta = metadata_by_id.get(sample_id, {})
        result = inspect_text(row["text"])
        flags = result["flags"]
        flag_counts.update(flags)
        decision = decisions.get(sample_id)
        decision_value = decision["decision"] if decision else ("AUTO_CLEAN" if not flags else "PENDING")
        target = row["text"]
        include = False
        if not flags:
            include = True
        elif decision and decision["decision"] == "APPROVE":
            target = decision["approved_text"]
            include = True
        elif decision and decision["decision"] == "REJECT":
            include = False

        focus = []
        if "annotation_only_no_lexical_target" in flags:
            focus.append("ANNOTATION_ONLY_CHECK_AUDIO_OR_REJECT")
        if "annotation_markup" in flags:
            focus.append("ANGLE_TAGS_REVIEW")
        if "bracketed_latin_gloss" in flags:
            focus.append("BRACKETED_LATIN_TERMS_REVIEW_POLICY_AND_AUDIO")
        if "latin_script_or_code_switch" in flags:
            focus.append("LATIN_OUTSIDE_BRACKETS_VERIFY_SPOKEN_CONTENT")
        if "numeric_token" in flags:
            focus.append("NUMERIC_RENDERING_REVIEW")
        if "very_short_target" in flags:
            focus.append("VERY_SHORT_TARGET_CHECK_AUDIO")
        audit_row = {
            "sample_id": sample_id,
            "split": split_name,
            "speaker_id": str(row.get("speaker_id") or ""),
            "district": str(meta.get("district") or "unknown"),
            "scenario": str(meta.get("scenario") or "unknown"),
            "duration_seconds": row.get("duration"),
            "audio_filepath": str(row.get("audio_filepath") or ""),
            "flags": "|".join(flags),
            "review_focus": "|".join(focus),
            "annotation_tags": "|".join(result["annotation_tags"]),
            "bracketed_latin_terms": "|".join(result["bracketed_latin_terms"]),
            "latin_outside_brackets_char_count": result["latin_outside_brackets_char_count"],
            "decision": decision_value,
            "raw_text": row["text"],
            "proposed_text_after_tag_removal": result["proposed_text_after_tag_removal"],
            "approved_text": decision["approved_text"] if decision else "",
            "included_in_manifest": include,
        }
        audit.append(audit_row)
        if flags:
            review.append({
                "sample_id": sample_id,
                "split": split_name,
                "speaker_id": str(row.get("speaker_id") or ""),
                "district": str(meta.get("district") or "unknown"),
                "scenario": str(meta.get("scenario") or "unknown"),
                "duration_seconds": row.get("duration"),
                "audio_filepath": str(row.get("audio_filepath") or ""),
                "flags": "|".join(flags),
                "review_focus": "|".join(focus),
                "annotation_tags": "|".join(result["annotation_tags"]),
                "bracketed_latin_terms": "|".join(result["bracketed_latin_terms"]),
                "latin_outside_brackets_char_count": result["latin_outside_brackets_char_count"],
                "raw_text": row["text"],
                "proposed_text_after_tag_removal": result["proposed_text_after_tag_removal"],
                "decision": decision_value if decision else "",
                "approved_text": decision["approved_text"] if decision else "",
            })
        if include:
            output_row = dict(row)
            output_row["text"] = target
            output_row["source_text_raw"] = row["text"]
            output_row["qa_decision"] = decision_value
            ready.append(output_row)
    return ready, review, audit, flag_counts

def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--dev-manifest", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--decisions-csv", type=Path, default=None)
    args = parser.parse_args()

    train = read_jsonl(args.train_manifest)
    dev = read_jsonl(args.dev_manifest)
    metadata_rows = read_jsonl(args.metadata)
    metadata_by_id = {str(r["id"]): r for r in metadata_rows if r.get("id")}
    if len(metadata_by_id) != len(metadata_rows):
        raise ValueError("metadata contains missing or duplicate IDs")
    combined_ids = {str(r["id"]) for r in train + dev}
    decisions = load_decisions(args.decisions_csv, combined_ids)

    train_ready, train_review, train_audit, train_counts = audit_split("train", train, metadata_by_id, decisions)
    dev_ready, dev_review, dev_audit, dev_counts = audit_split("dev", dev, metadata_by_id, decisions)
    all_review = train_review + dev_review
    all_audit = train_audit + dev_audit

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "train_ready.jsonl", train_ready)
    write_jsonl(output / "dev_reviewed_candidates.jsonl", dev_ready)
    review_fields = [
        "sample_id", "split", "speaker_id", "district", "scenario", "duration_seconds",
        "audio_filepath", "flags", "review_focus", "annotation_tags",
        "bracketed_latin_terms", "latin_outside_brackets_char_count",
        "raw_text", "proposed_text_after_tag_removal", "decision", "approved_text"
    ]
    audit_fields = [
        "sample_id", "split", "speaker_id", "district", "scenario", "duration_seconds",
        "audio_filepath", "flags", "review_focus", "annotation_tags",
        "bracketed_latin_terms", "latin_outside_brackets_char_count",
        "decision", "raw_text", "proposed_text_after_tag_removal",
        "approved_text", "included_in_manifest"
    ]
    write_csv(output / "review_queue.csv", all_review, review_fields)
    write_csv(output / "audit_all_train_dev.csv", all_audit, audit_fields)

    # The template deliberately starts blank: no assistant-generated transcript
    # change is represented as human approval.
    template = [{
        "sample_id": row["sample_id"], "decision": "", "approved_text": ""
    } for row in all_review]
    write_csv(
        output / "review_decisions_template.csv",
        template,
        ["sample_id", "decision", "approved_text"],
    )

    summary = {
        "status": "TRANSCRIPT_QA_AUDIT_COMPLETED",
        "policy": "raw targets preserved; tagged/mixed-script/numeric/ambiguous items withheld until explicit human decision",
        "test_partition_accessed": False,
        "train": {
            "input_rows": len(train),
            "ready_rows": len(train_ready),
            "review_rows": len(train_review),
            "flag_counts": dict(sorted(train_counts.items())),
        },
        "dev": {
            "input_rows": len(dev),
            "candidate_rows": len(dev_ready),
            "review_rows": len(dev_review),
            "flag_counts": dict(sorted(dev_counts.items())),
        },
        "decisions_applied": len(decisions),
        "approved_decisions": sum(1 for d in decisions.values() if d["decision"] == "APPROVE"),
        "rejected_decisions": sum(1 for d in decisions.values() if d["decision"] == "REJECT"),
        "limits": [
            "Automatic screening is not Bhojpuri linguistic adjudication.",
            "Rows without flags are only low-risk candidates, not manually verified transcripts.",
            "No transliteration, dialect normalization, number expansion or tag stripping is automatically applied to training targets.",
            "Test manifest and test transcripts are not read by this tool.",
        ],
    }
    (output / "qa_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
