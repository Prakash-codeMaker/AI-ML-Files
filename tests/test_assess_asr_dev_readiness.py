from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from assess_asr_dev_readiness import ReadinessError, assess_readiness


class AssessAsrDevReadinessTests(unittest.TestCase):
    def audit(self, *, speakers=12, clips=150, hours=0.6, status="passed"):
        return {
            "status": status,
            "languages": {
                language: {
                    "dev_speakers": speakers,
                    "dev_clips": clips,
                    "dev_hours": hours,
                }
                for language in ("assamese", "bengali", "hindi", "odia")
            },
        }

    def test_all_languages_meeting_promotion_minimums_are_promotion_ready(self):
        result = assess_readiness(self.audit())
        self.assertEqual(result["status"], "promotion_ready")
        self.assertTrue(result["all_languages_pilot_ready"])
        self.assertTrue(result["all_languages_promotion_ready"])

    def test_pilot_ready_is_distinct_from_promotion_ready(self):
        result = assess_readiness(self.audit(speakers=4, clips=30, hours=0.06))
        self.assertEqual(result["status"], "pilot_ready")
        self.assertTrue(result["all_languages_pilot_ready"])
        self.assertFalse(result["all_languages_promotion_ready"])

    def test_one_language_below_pilot_minimum_blocks_all_language_pilot(self):
        audit = self.audit()
        audit["languages"]["odia"] = {
            "dev_speakers": 1,
            "dev_clips": 2,
            "dev_hours": 0.0029,
        }
        result = assess_readiness(audit)
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(result["languages"]["odia"]["pilot_ready"])
        self.assertIn("dev_speakers<3", result["languages"]["odia"]["pilot_blockers"])
        self.assertFalse(result["all_languages_pilot_ready"])

    def test_integrity_audit_must_pass_first(self):
        with self.assertRaisesRegex(ReadinessError, "status=passed"):
            assess_readiness(self.audit(status="failed"))

    def test_missing_language_is_rejected(self):
        audit = self.audit()
        del audit["languages"]["assamese"]
        with self.assertRaisesRegex(ReadinessError, "missing languages"):
            assess_readiness(audit)

    def test_negative_or_non_finite_durations_are_rejected(self):
        audit = self.audit()
        audit["languages"]["hindi"]["dev_hours"] = float("nan")
        with self.assertRaisesRegex(ReadinessError, "finite and non-negative"):
            assess_readiness(audit)


if __name__ == "__main__":
    unittest.main(verbosity=2)
