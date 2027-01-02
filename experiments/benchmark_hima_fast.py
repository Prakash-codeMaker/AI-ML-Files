#!/usr/bin/env python3
"""Fast Hima-ASR diagnostic against the already-validated SOVEREIGN reference.

This intentionally runs Hima only and reports an aggregate same-manifest
comparison. The historical SOVEREIGN artifact retained aggregate metrics,
not per-utterance errors, so this fast path does not fabricate a paired CI.
The full competitive workflow separately re-runs both systems and computes
paired stratified bootstrap intervals.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_indic_competitors import (
    LANGUAGES,
    load_samples,
    run_hima,
    score_rows,
    sha256_manifest,
)

EXPECTED_MANIFEST = "f2dc284a634cb3be5a6dcbebb13ce3fc384050f6201f6566f6313409975f6c1d"
SOVEREIGN_REFERENCE = {
    "as": {"wer": 0.1875, "cer": 0.0447},
    "bn": {"wer": 0.1566, "cer": 0.0419},
    "or": {"wer": 0.2207, "cer": 0.0526},
    "macro": {"wer": 0.1883, "cer": 0.0464},
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-dir", type=Path, required=True)
    parser.add_argument("--validation-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    samples = load_samples(args.validation_dir.resolve(), args.validation_summary.resolve())
    manifest_hash = sha256_manifest(samples)
    if manifest_hash != EXPECTED_MANIFEST:
        raise RuntimeError(
            f"Validation manifest mismatch: expected {EXPECTED_MANIFEST}, got {manifest_hash}"
        )

    rows, metadata = run_hima(samples)
    if len(rows) != 90:
        raise RuntimeError(f"Expected exactly 90 Hima transcripts, got {len(rows)}")
    metrics, _ = score_rows(rows)

    language_comparison = {}
    for language in LANGUAGES:
        observed = metrics["languages"][language]
        reference = SOVEREIGN_REFERENCE[language]
        language_comparison[language] = {
            "hima_wer": observed["wer"],
            "hima_cer": observed["cer"],
            "sovereign_wer_reference": reference["wer"],
            "sovereign_cer_reference": reference["cer"],
            "hima_minus_sovereign_wer_pp": 100.0 * (observed["wer"] - reference["wer"]),
            "hima_minus_sovereign_cer_pp": 100.0 * (observed["cer"] - reference["cer"]),
        }

    report = {
        "status": "completed",
        "model": metadata,
        "dataset": "google/fleurs",
        "split": "validation",
        "languages": list(LANGUAGES),
        "clips_per_language": 30,
        "total_clips": 90,
        "manifest_sha256": manifest_hash,
        "publisher_test_split_accessed": False,
        "hima_metrics": metrics,
        "sovereign_reference": {
            "provider": "SOVEREIGN upstream pretrained INT4 native CPU",
            "workflow": "https://github.com/Prakash-codeMaker/AI-ML-Files/actions/runs/53010646410",
            "macro_wer": SOVEREIGN_REFERENCE["macro"]["wer"],
            "macro_cer": SOVEREIGN_REFERENCE["macro"]["cer"],
            "languages": SOVEREIGN_REFERENCE,
            "rounding": "published in prior report to 2 decimal percentage points",
        },
        "comparison": {
            "macro_hima_minus_sovereign_wer_pp": 100.0 * (
                metrics["macro_wer"] - SOVEREIGN_REFERENCE["macro"]["wer"]
            ),
            "macro_hima_minus_sovereign_cer_pp": 100.0 * (
                metrics["macro_cer"] - SOVEREIGN_REFERENCE["macro"]["cer"]
            ),
            "by_language": language_comparison,
            "paired_confidence_interval": None,
            "reason_no_ci": (
                "The historical SOVEREIGN report retained aggregate metrics and audio hashes, "
                "not per-utterance error counts. The full workflow re-runs SOVEREIGN and Hima "
                "on this manifest and computes the paired bootstrap."
            ),
        },
        "privacy": "No raw audio, references, transcripts or per-utterance hypotheses are written.",
        "promotion_eligible": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"],
        "clips": report["total_clips"],
        "manifest_sha256": manifest_hash,
        "hima_macro_wer_pct": round(100 * metrics["macro_wer"], 3),
        "hima_macro_cer_pct": round(100 * metrics["macro_cer"], 3),
        "hima_minus_sovereign_macro_wer_pp": round(
            report["comparison"]["macro_hima_minus_sovereign_wer_pp"], 3
        ),
        "hima_minus_sovereign_macro_cer_pp": round(
            report["comparison"]["macro_hima_minus_sovereign_cer_pp"], 3
        ),
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
