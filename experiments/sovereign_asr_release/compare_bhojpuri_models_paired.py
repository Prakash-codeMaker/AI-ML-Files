#!/usr/bin/env python3
"""Paired comparison of SraVaani 1.5 and the frozen Whisper-small baseline.

All scores are recomputed with run_bhojpuri_open_baseline.score, ensuring the
same test samples, references, normalization and edit-distance implementation.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from pathlib import Path
from typing import Any
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_bhojpuri_open_baseline import score


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_predictions(path: Path, label: str) -> dict[str, dict[str, str]]:
    rows = read_csv(path)
    if not rows:
        raise ValueError(f"{label} predictions file is empty: {path}")
    output: dict[str, dict[str, str]] = {}
    for row in rows:
        sid = row.get("sample_id", "")
        if not sid:
            raise ValueError(f"{label} prediction without sample_id")
        if sid in output:
            raise ValueError(f"Duplicate {label} prediction for {sid}")
        if row.get("status", "ok") != "ok":
            raise ValueError(f"{label} prediction failed for {sid}: {row.get('error', '')}")
        if not row.get("hypothesis", "").strip():
            raise ValueError(f"{label} prediction empty for {sid}")
        output[sid] = row
    return output


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("No bootstrap draws")
    position = (len(ordered) - 1) * q
    lo = int(position)
    hi = min(lo + 1, len(ordered) - 1)
    frac = position - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def aggregate(rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    selected = [r for r in rows if r[model]["scorable"]]
    if not selected:
        raise ValueError(f"No scorable rows for {model}")
    ref_words = sum(r[model]["reference_words"] for r in selected)
    word_edits = sum(r[model]["word_edits"] for r in selected)
    ref_chars = sum(r[model]["reference_graphemes"] for r in selected)
    char_edits = sum(r[model]["char_edits"] for r in selected)
    return {
        "samples_total": len(rows),
        "samples_scorable": len(selected),
        "speakers": len({r["speaker_id"] for r in rows}),
        "reference_words": ref_words,
        "word_edits": word_edits,
        "reference_graphemes": ref_chars,
        "char_edits": char_edits,
        "wer_micro": word_edits / ref_words,
        "wer_macro": statistics.mean(r[model]["wer"] for r in selected),
        "cer_micro": char_edits / ref_chars,
        "cer_macro": statistics.mean(r[model]["cer"] for r in selected),
    }


def paired_speaker_bootstrap(
    rows: list[dict[str, Any]], *, resamples: int = 10000, seed: int = 20270102
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if row["baseline"]["scorable"] and row["candidate"]["scorable"]:
            groups.setdefault(row["speaker_id"], []).append(row)
    speakers = sorted(groups)
    if len(speakers) < 2:
        raise ValueError("paired speaker bootstrap requires at least two scorable speakers")
    rng = random.Random(seed)
    metrics = ("wer_micro", "wer_macro", "cer_micro", "cer_macro")
    draws = {key: [] for key in metrics}
    for _ in range(resamples):
        sample: list[dict[str, Any]] = []
        for _ in speakers:
            sample.extend(groups[rng.choice(speakers)])
        base_rows = [r["baseline"] for r in sample]
        cand_rows = [r["candidate"] for r in sample]
        base_rw = sum(r["reference_words"] for r in base_rows)
        cand_rw = sum(r["reference_words"] for r in cand_rows)
        base_we = sum(r["word_edits"] for r in base_rows)
        cand_we = sum(r["word_edits"] for r in cand_rows)
        base_rc = sum(r["reference_graphemes"] for r in base_rows)
        cand_rc = sum(r["reference_graphemes"] for r in cand_rows)
        base_ce = sum(r["char_edits"] for r in base_rows)
        cand_ce = sum(r["char_edits"] for r in cand_rows)
        deltas = {
            "wer_micro": cand_we / cand_rw - base_we / base_rw,
            "wer_macro": statistics.mean(r["wer"] for r in cand_rows) - statistics.mean(r["wer"] for r in base_rows),
            "cer_micro": cand_ce / cand_rc - base_ce / base_rc,
            "cer_macro": statistics.mean(r["cer"] for r in cand_rows) - statistics.mean(r["cer"] for r in base_rows),
        }
        for key, value in deltas.items():
            draws[key].append(value)
    return {
        "method": "paired speaker-cluster percentile bootstrap; whole speakers sampled with replacement",
        "resamples": resamples,
        "seed": seed,
        "confidence_level": 0.95,
        "delta_definition": "candidate minus baseline; negative favours SraVaani",
        "intervals": {
            key: [percentile(values, 0.025), percentile(values, 0.975)]
            for key, values in draws.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-predictions", type=Path, required=True)
    parser.add_argument("--candidate-predictions", type=Path, required=True)
    parser.add_argument("--test-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    args = parser.parse_args()

    if args.bootstrap_resamples < 1000:
        raise SystemExit("--bootstrap-resamples must be >= 1000")

    baseline = load_predictions(args.baseline_predictions, "baseline")
    candidate = load_predictions(args.candidate_predictions, "candidate")
    manifest = []
    with args.test_manifest.open("r", encoding="utf-8") as handle:
        manifest = [json.loads(line) for line in handle if line.strip()]
    manifest_by_id = {str(r["id"]): r for r in manifest}
    expected = set(manifest_by_id)
    if len(expected) != len(manifest):
        raise ValueError("test manifest contains duplicate IDs")
    if set(baseline) != expected:
        raise ValueError(
            f"baseline prediction IDs do not match test manifest: "
            f"missing={len(expected-set(baseline))}, extra={len(set(baseline)-expected)}"
        )
    candidate_ids = set(candidate)
    if not candidate_ids or not candidate_ids.issubset(expected):
        raise ValueError(
            f"candidate prediction IDs must be a non-empty subset of the frozen test manifest: "
            f"unknown={len(candidate_ids-expected)}"
        )

    # Validate references and speakers against the frozen manifest, then
    # recompute both models' metrics instead of trusting stored aggregates.
    paired: list[dict[str, Any]] = []
    for sid in sorted(candidate_ids):
        reference = str(manifest_by_id[sid]["text"])
        speaker = str(manifest_by_id[sid]["speaker_id"])
        b = baseline[sid]
        c = candidate[sid]
        if b.get("speaker_id") != speaker or c.get("speaker_id") != speaker:
            raise ValueError(f"speaker mismatch for {sid}")
        if b.get("reference_raw") != reference or c.get("reference_raw") != reference:
            raise ValueError(f"reference mismatch for {sid}")
        paired.append({
            "sample_id": sid,
            "speaker_id": speaker,
            "baseline_hypothesis": b["hypothesis"],
            "candidate_hypothesis": c["hypothesis"],
            "baseline": score(reference, b["hypothesis"]),
            "candidate": score(reference, c["hypothesis"]),
        })

    summary = {
        "status": "PAIRED_SAME_AUDIO_COMPARISON_COMPLETED",
        "dataset": "ai4bharat/Rural_Women_ASR_v2",
        "language": "Bhojpuri",
        "test_manifest_samples": len(manifest),
        "test_samples": len(paired),
        "full_test_split": len(paired) == len(manifest),
        "test_speakers": len({r["speaker_id"] for r in paired}),
        "baseline_model": baseline[next(iter(baseline))].get("model", "unknown"),
        "baseline_revision": baseline[next(iter(baseline))].get("model_revision", "unknown"),
        "candidate_model": candidate[next(iter(candidate))].get("model", "unknown"),
        "candidate_revision": candidate[next(iter(candidate))].get("model_revision", "unknown"),
        "baseline_metrics": aggregate(paired, "baseline"),
        "candidate_metrics": aggregate(paired, "candidate"),
        "paired_speaker_bootstrap_95_ci": paired_speaker_bootstrap(
            paired, resamples=args.bootstrap_resamples
        ),
        "scoring": "Recomputed for both models with run_bhojpuri_open_baseline.score; same NFC/casefold/punctuation-to-space normalization, angle-bracket annotation removal, whitespace token WER and grapheme CER.",
        "interpretation": "Negative candidate-minus-baseline deltas favour SraVaani. Confidence intervals crossing zero do not establish a reliable difference.",
        "caveats": [
            "The held-out test set was previously evaluated for the historical Whisper-small baseline; this comparison adds a fixed candidate without using test data for tuning.",
            "SraVaani 1.5 is an external comparator, not a SOVEREIGN-trained model.",
            "Its code-switch output style may differ from the dataset's reference convention; primary results are strict same-reference WER/CER.",
            "A single Bhojpuri test cohort does not establish performance across all Indian languages.",
        ],
    }

    out = args.output_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "paired_comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    fields = [
        "sample_id", "speaker_id", "baseline_hypothesis", "candidate_hypothesis",
        "baseline_wer", "candidate_wer", "delta_wer",
        "baseline_cer", "candidate_cer", "delta_cer",
    ]
    with (out / "paired_per_sample_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in paired:
            b, c = row["baseline"], row["candidate"]
            writer.writerow({
                "sample_id": row["sample_id"],
                "speaker_id": row["speaker_id"],
                "baseline_hypothesis": row["baseline_hypothesis"],
                "candidate_hypothesis": row["candidate_hypothesis"],
                "baseline_wer": b["wer"], "candidate_wer": c["wer"],
                "delta_wer": c["wer"] - b["wer"] if b["scorable"] and c["scorable"] else "",
                "baseline_cer": b["cer"], "candidate_cer": c["cer"],
                "delta_cer": c["cer"] - b["cer"] if b["scorable"] and c["scorable"] else "",
            })
    b, c = summary["baseline_metrics"], summary["candidate_metrics"]
    report = f"""# Paired Bhojpuri ASR comparison

- Dataset: AI4Bharat Rural Women ASR v2, identical held-out test audio.
- Samples: {len(paired)} of {len(manifest)} test clips; full split: {summary['full_test_split']}; speakers: {summary['test_speakers']}.
- Baseline: {summary['baseline_model']} ({summary['baseline_revision']}).
- Candidate: {summary['candidate_model']} ({summary['candidate_revision']}).

| Metric | Whisper-small baseline | SraVaani 1.5 | Candidate − baseline |
|---|---:|---:|---:|
| Micro WER | {b['wer_micro']:.4%} | {c['wer_micro']:.4%} | {c['wer_micro']-b['wer_micro']:+.4%} |
| Macro WER | {b['wer_macro']:.4%} | {c['wer_macro']:.4%} | {c['wer_macro']-b['wer_macro']:+.4%} |
| Micro CER | {b['cer_micro']:.4%} | {c['cer_micro']:.4%} | {c['cer_micro']-b['cer_micro']:+.4%} |
| Macro CER | {b['cer_macro']:.4%} | {c['cer_macro']:.4%} | {c['cer_macro']-b['cer_macro']:+.4%} |

Paired speaker-cluster bootstrap 95% CIs for candidate-minus-baseline:
{json.dumps(summary['paired_speaker_bootstrap_95_ci']['intervals'], indent=2)}

Negative differences favour SraVaani 1.5. Confidence intervals crossing zero do not establish a reliable difference. Both models were rescored with the exact same reference, normalization and metric code.

This comparison is Bhojpuri-only. It does not establish SOVEREIGN model superiority or pan-Indian-language performance. The SraVaani model is an external comparator, not a SOVEREIGN-trained checkpoint.
"""
    (out / "paired_comparison_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
