#!/usr/bin/env python3
"""Create a non-authoritative, independent ASR cross-check for the Bhojpuri P1 audio batch.

This script NEVER approves, rejects, or rewrites source transcripts. It produces
an independent Whisper-small draft and simple lexical evidence for human review.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any


def norm_tokens(value: str) -> list[str]:
    value = unicodedata.normalize("NFKC", value or "").casefold()
    return re.findall(r"[a-z0-9]+", value)


def contains_sequence(hyp_tokens: list[str], needle_tokens: list[str]) -> bool:
    if not needle_tokens:
        return False
    width = len(needle_tokens)
    return any(hyp_tokens[i:i + width] == needle_tokens for i in range(len(hyp_tokens) - width + 1))


def match_terms(terms_field: str, hypothesis: str) -> tuple[list[str], list[str]]:
    terms = [t.strip() for t in (terms_field or "").split("|") if t.strip()]
    hyp_tokens = norm_tokens(hypothesis)
    matched, unmatched = [], []
    for term in terms:
        if contains_sequence(hyp_tokens, norm_tokens(term)):
            matched.append(term)
        else:
            unmatched.append(term)
    return matched, unmatched


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_html(rows: list[dict[str, Any]], output: Path) -> None:
    cards = []
    for i, r in enumerate(rows, 1):
        audio = "../p1_audio_review_batch/" + r["audio_file"]
        cards.append(f"""
<section class="card">
  <div class="head"><h2>{i:02d}. {html.escape(r['sample_id'])}</h2>
  <span>{html.escape(r['district'])} · {html.escape(r['scenario'])} · {html.escape(r['split'])}</span></div>
  <audio controls preload="none" src="{html.escape(audio, quote=True)}"></audio>
  <div class="terms"><b>Bracketed terms:</b> {html.escape(r['bracketed_latin_terms'])}</div>
  <h3>Original dataset transcript (unchanged)</h3><p>{html.escape(r['raw_text'])}</p>
  <h3>Independent Whisper-small draft (not ground truth)</h3><p>{html.escape(r['asr_text']) or '[No text returned]'}</p>
  <div class="evidence"><b>Lexical cross-check:</b> {html.escape(r['match_status'])}<br>
    <b>Matched terms:</b> {html.escape(r['matched_terms'] or 'none')}<br>
    <b>Not matched:</b> {html.escape(r['unmatched_terms'] or 'none')}</div>
  <small>ASR mean segment log-probability: {html.escape(str(r['mean_avg_logprob']))}; mean no-speech probability: {html.escape(str(r['mean_no_speech_prob']))}. These are diagnostics, not calibrated confidence.</small>
</section>""")
    page = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bhojpuri P1 — ASR-assisted evidence</title><style>
body{font:15px system-ui,sans-serif;background:#f4f6f9;color:#202938;margin:0}
header{background:white;padding:22px max(18px,calc((100vw - 980px)/2));border-bottom:1px solid #dbe1e8}
main{max-width:980px;margin:22px auto;padding:0 18px}
.card{background:white;border:1px solid #dbe1e8;border-radius:12px;padding:16px;margin:14px 0}
h1{font-size:22px;margin:0 0 8px}h2{font-size:17px;margin:0}h3{font-size:13px;color:#526070;margin:14px 0 5px}
.head{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap}.head span,small{font-size:12px;color:#657284}
audio{width:100%;margin:12px 0}.terms{font-size:13px;color:#4b5868}
p{white-space:pre-wrap;line-height:1.6;margin:6px 0}.evidence{background:#f4f7fb;padding:10px;border-radius:8px;font-size:13px;line-height:1.6}
.notice{background:#fff8e8;border:1px solid #ead6a8;padding:13px;border-radius:9px;line-height:1.55}
</style></head><body><header><h1>Bhojpuri P1 — ASR-assisted evidence</h1>
<p>Independent multilingual Whisper-small CPU pass · 30 clips · no automatic transcript decisions</p></header>
<main><div class="notice"><b>Read this correctly:</b> ASR output is a machine-generated hypothesis, not ground truth. A matched bracketed word is only an additional signal; a missing word is not proof it was not spoken. Whisper may normalize, omit, or hallucinate speech. Listen to the clip before making any annotation decision. Raw source text is unchanged. This report does not approve, reject, or alter any row.</div>
""" + "".join(cards) + "</main></body></html>"
    output.write_text(page, encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model-size", default="small", choices=["small"])
    p.add_argument("--language", default="hi")
    args = p.parse_args()

    try:
        from faster_whisper import WhisperModel
        import faster_whisper
    except ImportError as e:
        raise SystemExit("Install faster-whisper before running this script.") from e

    batch = args.batch_dir.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_rows = read_csv(batch / "p1_audio_review_batch.csv")
    if not source_rows:
        raise SystemExit("No P1 rows found in batch CSV.")
    if len(source_rows) > 100:
        raise SystemExit("Refusing to process more than 100 clips in this bounded review pass.")
    speaker_ids = {r["speaker_id"] for r in source_rows}
    if len(speaker_ids) != len(source_rows):
        raise SystemExit("Expected speaker-disjoint P1 batch; duplicate speaker ID detected.")
    for r in source_rows:
        if r.get("split") not in {"train", "dev"}:
            raise SystemExit(f"Unexpected split in P1 batch: {r.get('split')}")
        if not (batch / r["audio_file"]).is_file():
            raise FileNotFoundError(batch / r["audio_file"])

    model = WhisperModel(args.model_size, device="cpu", compute_type="int8")
    output_rows: list[dict[str, Any]] = []
    for index, row in enumerate(source_rows, 1):
        audio_path = batch / row["audio_file"]
        segments, info = model.transcribe(
            str(audio_path),
            language=args.language,
            beam_size=5,
            vad_filter=True,
            condition_on_previous_text=False,
        )
        segment_rows = list(segments)
        hypothesis = " ".join(s.text.strip() for s in segment_rows if s.text.strip()).strip()
        matched, unmatched = match_terms(row.get("bracketed_latin_terms", ""), hypothesis)
        term_count = len(matched) + len(unmatched)
        if term_count == 0:
            status = "NO_BRACKET_TERMS"
        elif len(matched) == term_count:
            status = "ALL_TERMS_MATCHED_BY_ASR"
        elif matched:
            status = "SOME_TERMS_MATCHED_BY_ASR"
        else:
            status = "NO_TERMS_MATCHED_BY_ASR"

        def mean_or_blank(attr: str) -> str:
            values = [float(getattr(s, attr)) for s in segment_rows if getattr(s, attr, None) is not None]
            return f"{sum(values) / len(values):.4f}" if values else ""

        output_rows.append({
            "batch_order": row.get("batch_order", index),
            "sample_id": row["sample_id"],
            "split": row["split"],
            "speaker_id": row["speaker_id"],
            "district": row["district"],
            "scenario": row["scenario"],
            "bracketed_latin_terms": row.get("bracketed_latin_terms", ""),
            "raw_text": row.get("raw_text", ""),
            "asr_text": hypothesis,
            "match_status": status,
            "matched_terms": " | ".join(matched),
            "unmatched_terms": " | ".join(unmatched),
            "mean_avg_logprob": mean_or_blank("avg_logprob"),
            "mean_no_speech_prob": mean_or_blank("no_speech_prob"),
            "asr_detected_language": getattr(info, "language", args.language),
            "asr_language_probability": f"{getattr(info, 'language_probability', 0.0):.4f}",
            "asr_segment_count": len(segment_rows),
            "audio_file": row["audio_file"],
        })
        print(f"[{index}/{len(source_rows)}] {row['sample_id']}: {status}", flush=True)

    fields = list(output_rows[0].keys())
    write_csv(output / "p1_asr_assisted_evidence.csv", output_rows, fields)
    (output / "p1_asr_assisted_evidence.json").write_text(
        json.dumps({
            "model": "faster-whisper small (multilingual baseline)",
            "package_version": getattr(faster_whisper, "__version__", "unknown"),
            "language_argument": args.language,
            "device": "cpu",
            "compute_type": "int8",
            "beam_size": 5,
            "sample_count": len(output_rows),
            "decisions_applied": 0,
            "test_data_included": False,
            "interpretation": "ASR hypotheses and lexical matches are diagnostic signals only; they are not transcript approval/rejection evidence.",
            "results": output_rows,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    build_html(output_rows, output / "index.html")
    summary = {
        "sample_count": len(output_rows),
        "match_status_counts": dict(Counter(r["match_status"] for r in output_rows)),
        "test_data_included": False,
        "automatic_decisions_applied": 0,
        "model": "faster-whisper small (multilingual baseline), CPU int8, language=hi",
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "README.md").write_text(
        "# P1 independent ASR evidence\n\n"
        "This is an independent multilingual Whisper-small hypothesis for the 30-clip P1 sample. "
        "Open index.html to play audio and compare raw source text with the machine draft. "
        "p1_asr_assisted_evidence.csv contains the same information in tabular form.\n\n"
        "**Not ground truth:** lexical matches/mismatches are only signals. ASR can omit, normalize, "
        "or hallucinate speech. No row is approved, rejected, or rewritten. Human audio adjudication "
        "remains necessary for decisions used in training. The test partition is not included.\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
