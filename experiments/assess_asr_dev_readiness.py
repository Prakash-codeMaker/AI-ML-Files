#!/usr/bin/env python3
"""Assess whether an audited internal ASR DEV split is usable for pilot or promotion decisions.

This is a policy/readiness check, not a model evaluation and not a guarantee that
any DEV sample represents the full language, dialect or deployment distribution.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

LANGUAGES = ("assamese", "bengali", "hindi", "odia")
POLICY_VERSION = "SOVEREIGN-DEV-READINESS-v1"
PILOT_MINIMUMS = {"dev_speakers": 3, "dev_clips": 25, "dev_hours": 0.05}
PROMOTION_MINIMUMS = {"dev_speakers": 10, "dev_clips": 100, "dev_hours": 0.5}


class ReadinessError(ValueError):
    """Raised when an aggregate audit summary is incomplete or malformed."""


def _finite_number(value: Any, field: str, language: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ReadinessError(f"{language}: {field} must be numeric")
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ReadinessError(f"{language}: {field} must be finite and non-negative")
    return result


def assess_readiness(audit: dict[str, Any]) -> dict[str, Any]:
    if audit.get("status") != "passed":
        raise ReadinessError("integrity audit must have status=passed before readiness is assessed")
    raw_languages = audit.get("languages")
    if not isinstance(raw_languages, dict):
        raise ReadinessError("audit summary is missing its languages object")

    languages: dict[str, Any] = {}
    missing = [language for language in LANGUAGES if language not in raw_languages]
    if missing:
        raise ReadinessError("audit summary is missing languages: " + ", ".join(missing))

    for language in LANGUAGES:
        source = raw_languages[language]
        if not isinstance(source, dict):
            raise ReadinessError(f"{language}: language summary must be an object")
        values = {
            "dev_speakers": _finite_number(source.get("dev_speakers"), "dev_speakers", language),
            "dev_clips": _finite_number(source.get("dev_clips"), "dev_clips", language),
            "dev_hours": _finite_number(source.get("dev_hours"), "dev_hours", language),
        }
        pilot_blockers = [
            f"{field}<{minimum:g}" for field, minimum in PILOT_MINIMUMS.items()
            if values[field] < minimum
        ]
        promotion_blockers = [
            f"{field}<{minimum:g}" for field, minimum in PROMOTION_MINIMUMS.items()
            if values[field] < minimum
        ]
        languages[language] = {
            **{key: int(value) if key != "dev_hours" else round(value, 4)
               for key, value in values.items()},
            "pilot_ready": not pilot_blockers,
            "pilot_blockers": pilot_blockers,
            "promotion_ready": not promotion_blockers,
            "promotion_blockers": promotion_blockers,
        }

    all_pilot = all(item["pilot_ready"] for item in languages.values())
    all_promotion = all(item["promotion_ready"] for item in languages.values())
    status = "promotion_ready" if all_promotion else ("pilot_ready" if all_pilot else "blocked")
    return {
        "status": status,
        "policy_version": POLICY_VERSION,
        "integrity_audit_status": "passed",
        "pilot_minimums_per_language": PILOT_MINIMUMS,
        "promotion_minimums_per_language": PROMOTION_MINIMUMS,
        "all_languages_pilot_ready": all_pilot,
        "all_languages_promotion_ready": all_promotion,
        "languages": languages,
        "publisher_test_accessed_by_this_tool": False,
        "raw_ids_transcripts_or_audio_emitted": False,
        "interpretation": (
            "Thresholds are explicit project operational gates, not universal statistical guarantees. "
            "A passing DEV inventory still requires manual corpus-quality review and matched model evaluation."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-summary", type=Path, required=True,
                        help="Aggregate JSON produced by audit_indic_speech_manifest.py")
    parser.add_argument("--output", type=Path, required=True,
                        help="New aggregate readiness JSON; keep separate from the input")
    args = parser.parse_args()
    try:
        if args.audit_summary.resolve() == args.output.resolve():
            raise ReadinessError("input and output paths must be distinct")
        audit = json.loads(args.audit_summary.read_text(encoding="utf-8"))
        if not isinstance(audit, dict):
            raise ReadinessError("audit summary must be a JSON object")
        report = assess_readiness(audit)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, json.JSONDecodeError, ReadinessError) as exc:
        print(f"DEV READINESS ASSESSMENT FAILED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
