from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from evidence_first_router import RouterError, load_rows
from speaker_safe_selective_escalation import (
    EscalationError,
    build_policy,
    evaluate_policy,
    predict_escalation,
)


LANGUAGES = ("assamese", "bengali", "hindi", "odia")
PRIMARY = {language: "fast_primary" for language in LANGUAGES}
SPECIALIST = {language: "slow_specialist" for language in LANGUAGES}


class SpeakerSafeSelectiveEscalationTests(unittest.TestCase):
    def make_row(self, language, split, speaker_index, clip_index):
        correct_primary = (speaker_index + clip_index) % 2 == 0
        reference = "spoken words stay the same"
        primary_text = reference if correct_primary else "incorrect recognition output"
        specialist_text = "incorrect recognition output" if correct_primary else reference
        speaker = hashlib.sha256(
            f"{language}-{split}-speaker-{speaker_index}".encode()
        ).hexdigest()
        return {
            "clip_id": f"{language}-{split}-{speaker_index}-{clip_index}",
            "language": language,
            "split": split,
            "speaker_hmac": speaker,
            "reference_gold": reference,
            "reference_source": "gold",
            "domain": "conversation",
            "duration_seconds": 2.0 + clip_index / 10,
            "snr_db": 18.0 + clip_index,
            "hypotheses": [
                {
                    "system_id": "fast_primary",
                    "model_revision": "a" * 40,
                    "text": primary_text,
                    "confidence": 0.95 if correct_primary else 0.10,
                    "latency_ms": 45.0,
                },
                {
                    "system_id": "slow_specialist",
                    "model_revision": "b" * 40,
                    "text": specialist_text,
                    "confidence": None,
                    "latency_ms": 110.0,
                },
            ],
        }

    def make_rows(self):
        rows = []
        for language in LANGUAGES:
            for speaker_index in range(8):
                for clip_index in range(4):
                    rows.append(
                        self.make_row(language, "train", speaker_index, clip_index)
                    )
            for speaker_index in range(6):
                for clip_index in range(4):
                    rows.append(
                        self.make_row(language, "dev", speaker_index, clip_index)
                    )
        return rows

    def load(self, rows):
        handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False)
        try:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        finally:
            handle.close()
        path = Path(handle.name)
        self.addCleanup(lambda: path.unlink(missing_ok=True))
        return load_rows(path)

    def test_oof_speaker_safe_policy_learns_first_pass_risk(self):
        rows = self.load(self.make_rows())
        policy = build_policy(rows, PRIMARY, SPECIALIST, folds=4, seed=31)
        self.assertEqual(policy["training_split"], "human_gold_train_only")
        self.assertEqual(
            policy["threshold_selection"],
            "speaker_grouped_out_of_fold_train_only",
        )
        for language in LANGUAGES:
            model = policy["models_by_language"][language]
            self.assertEqual(model["training_speakers"], 8)
            self.assertEqual(model["primary_revision"], "a" * 40)
            self.assertEqual(model["specialist_revision"], "b" * 40)
            self.assertIn("threshold", model)

    def test_inference_decision_does_not_need_specialist_hypothesis_or_gold(self):
        rows = self.load(self.make_rows())
        policy = build_policy(rows, PRIMARY, SPECIALIST, folds=4, seed=31)
        first_pass_only = {
            "language": "hindi",
            "duration_seconds": 2.0,
            "snr_db": 18.0,
            "primary_hypothesis": {
                "model_revision": "a" * 40,
                "text": "incorrect recognition output",
                "confidence": 0.10,
                "latency_ms": 45.0,
            },
        }
        decision = predict_escalation(policy, first_pass_only)
        self.assertEqual(decision["decision_source"], "primary_first_pass_only")
        self.assertEqual(decision["specialist_system"], "slow_specialist")
        self.assertIsInstance(decision["probability_specialist_has_lower_WER"], float)
        self.assertTrue(decision["escalate"])

    def test_development_report_measures_quality_and_actual_sequential_cost(self):
        rows = self.load(self.make_rows())
        policy = build_policy(rows, PRIMARY, SPECIALIST, folds=4, seed=31)
        report = evaluate_policy(rows, policy, bootstrap_reps=200, seed=31)
        self.assertEqual(report["dev_clips"], 96)
        self.assertIn("wer", report["quality"]["selective_cascade"]["macro"])
        self.assertIn("cer", report["quality"]["selective_cascade"]["macro"])
        self.assertGreater(report["fallback"]["overall_escalation_rate"], 0.0)
        for language in LANGUAGES:
            detail = report["fallback"]["per_language"][language]
            self.assertGreaterEqual(detail["mean_estimated_sequential_latency_ms"], 45.0)
            self.assertLessEqual(detail["mean_estimated_sequential_latency_ms"], 155.0)
        self.assertIn("speaker_cluster_bootstrap_95ci_pp",
                      report["speaker_clustered_wer_uncertainty"])

    def test_policy_and_report_do_not_export_private_rows(self):
        rows = self.load(self.make_rows())
        policy = build_policy(rows, PRIMARY, SPECIALIST, folds=4, seed=31)
        report = evaluate_policy(rows, policy, bootstrap_reps=200, seed=31)
        serialized = json.dumps({"policy": policy, "report": report})
        self.assertNotIn("reference_gold", serialized)
        self.assertNotIn("spoken words stay the same", serialized)
        self.assertNotIn("incorrect recognition output", serialized)
        for row in rows:
            self.assertNotIn(row["speaker_hmac"], serialized)
            self.assertNotIn(row["clip_id"], serialized)
        self.assertTrue(policy["speaker_hmacs_not_exported"])
        self.assertFalse(report["privacy"]["private_content_exported"])

    def test_train_dev_speaker_overlap_is_rejected_by_shared_manifest_gate(self):
        rows = self.make_rows()
        rows[8 * 4]["speaker_hmac"] = rows[0]["speaker_hmac"]
        with self.assertRaisesRegex(RouterError, "speaker leakage"):
            self.load(rows)

    def test_test_and_pseudo_rows_are_rejected(self):
        rows = self.make_rows()
        rows[0]["split"] = "test"
        with self.assertRaisesRegex(RouterError, "TEST rows are forbidden"):
            self.load(rows)
        rows = self.make_rows()
        rows[0]["reference_source"] = "pseudo"
        with self.assertRaisesRegex(RouterError, "human gold"):
            self.load(rows)

    def test_revision_drift_and_missing_candidates_are_rejected(self):
        rows = self.make_rows()
        rows[1]["hypotheses"][0]["model_revision"] = "c" * 40
        with self.assertRaisesRegex(RouterError, "model revision drift"):
            self.load(rows)
        rows = self.make_rows()
        rows[0]["hypotheses"].pop()
        with self.assertRaisesRegex(RouterError, "at least two candidate"):
            self.load(rows)

    def test_inference_refuses_wrong_primary_revision(self):
        rows = self.load(self.make_rows())
        policy = build_policy(rows, PRIMARY, SPECIALIST, folds=4, seed=31)
        first_pass_only = {
            "language": "odia",
            "primary_hypothesis": {
                "model_revision": "latest",
                "text": "hello",
                "confidence": 0.5,
            },
        }
        with self.assertRaisesRegex(EscalationError, "revision mismatch"):
            predict_escalation(policy, first_pass_only)

    def test_each_language_requires_speaker_grouped_oof_coverage(self):
        rows = self.load(self.make_rows())
        reduced = [
            row for row in rows
            if not (row["language"] == "odia" and row["split"] == "train"
                    and row["speaker_hmac"] not in {
                        row2["speaker_hmac"] for row2 in rows
                        if row2["language"] == "odia" and row2["split"] == "train"
                    })
        ]
        # Three speakers is insufficient for the four-fold threshold protocol.
        odia_speakers = sorted({
            row["speaker_hmac"] for row in reduced
            if row["language"] == "odia" and row["split"] == "train"
        })[:3]
        reduced = [
            row for row in reduced
            if row["language"] != "odia" or row["split"] != "train"
            or row["speaker_hmac"] in odia_speakers
        ]
        with self.assertRaisesRegex(EscalationError, "at least 4 independent TRAIN speakers"):
            build_policy(reduced, PRIMARY, SPECIALIST, folds=4, seed=31)


if __name__ == "__main__":
    unittest.main(verbosity=2)
