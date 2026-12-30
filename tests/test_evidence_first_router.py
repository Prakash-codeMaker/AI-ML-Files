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

from evidence_first_router import (
    RouterError,
    load_rows,
    predict_system,
    train_and_evaluate,
)


class EvidenceFirstRouterTests(unittest.TestCase):
    def make_row(self, language, split, index, speaker_suffix):
        reference = "spoken words stay the same"
        model_a_correct = index % 2 == 0
        model_b_correct = not model_a_correct
        model_a = reference if model_a_correct else "wrong words from model"
        model_b = reference if model_b_correct else "wrong words from model"
        hypotheses = [
            {
                "system_id": "model_a",
                "model_revision": "a" * 40,
                "text": model_a,
                "confidence": 0.95 if model_a_correct else 0.10,
                "beam_score_per_token": -0.05 if model_a_correct else -0.9,
                "beam_margin_mean": 0.8 if model_a_correct else 0.02,
                "beam_rank_mean": 1.0 if model_a_correct else 4.0,
                "latency_ms": 45.0,
            },
            {
                "system_id": "model_b",
                "model_revision": "b" * 40,
                "text": model_b,
                "confidence": 0.95 if model_b_correct else 0.10,
                "beam_score_per_token": -0.05 if model_b_correct else -0.9,
                "beam_margin_mean": 0.8 if model_b_correct else 0.02,
                "beam_rank_mean": 1.0 if model_b_correct else 4.0,
                "latency_ms": 110.0,
            },
        ]
        # Make candidate sets differ across languages to validate a shared feature space.
        if language == "hindi":
            hypotheses.append({
                "system_id": "model_c",
                "model_revision": "c" * 40,
                "text": "always incorrect output",
                "confidence": 0.05,
                "beam_score_per_token": -1.4,
                "beam_margin_mean": 0.0,
                "beam_rank_mean": 8.0,
                "latency_ms": 80.0,
            })
        return {
            "clip_id": f"{language}-{split}-{index}",
            "language": language,
            "split": split,
            "speaker_hmac": hashlib.sha256(f"{language}-{split}-{speaker_suffix}".encode()).hexdigest(),
            "reference_gold": reference,
            "reference_source": "gold",
            "domain": "conversation" if index % 2 else "extempore",
            "duration_seconds": 2.5 + index / 10,
            "snr_db": 18.0 + (index % 5),
            "hypotheses": hypotheses,
        }

    def make_rows(self):
        rows = []
        for language in ("assamese", "bengali", "hindi", "odia"):
            for i in range(40):
                rows.append(self.make_row(language, "train", i, f"train-{i}"))
            for i in range(24):
                rows.append(self.make_row(language, "dev", i, f"dev-{i}"))
        return rows

    def write_rows(self, rows):
        temp = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False)
        try:
            for row in rows:
                temp.write(json.dumps(row, ensure_ascii=False) + "\n")
        finally:
            temp.close()
        self.addCleanup(lambda: Path(temp.name).unlink(missing_ok=True))
        return Path(temp.name)

    def test_adaptive_cpu_router_learns_confidence_and_beats_static_control(self):
        rows = self.load(self.make_rows())
        policy, report = train_and_evaluate(rows, bootstrap_reps=300, seed=23)
        self.assertEqual(report["train_dev_speaker_overlap"], 0)
        self.assertFalse(report["test_rows_accessed"])
        self.assertLess(
            report["macro_native_wer"]["adaptive_cpu_router"],
            report["macro_native_wer"]["train_selected_static_router"],
        )
        self.assertLessEqual(
            report["macro_native_wer"]["adaptive_cpu_router"],
            report["macro_native_wer"]["oracle_per_utterance_upper_bound_only"] + 1e-12,
        )
        self.assertEqual(policy["training_split"], "human_gold_train_only")
        self.assertEqual(set(policy["systems_by_language"]["hindi"]), {"model_a", "model_b", "model_c"})
        self.assertEqual(len(policy["feature_means"]), len(policy["weights"]))

    def test_inference_policy_requires_pinned_candidate_revisions_and_no_reference(self):
        rows = self.load(self.make_rows())
        policy, _ = train_and_evaluate(rows, bootstrap_reps=300, seed=23)
        inference_row = {
            "language": "Assamese",
            "domain": "conversation",
            "duration_seconds": 2.4,
            "snr_db": 20.0,
            "hypotheses": {
                "model_a": {
                    "model_revision": "a" * 40,
                    "text": "spoken words stay the same",
                    "confidence": 0.95,
                    "beam_score_per_token": -0.05,
                    "beam_margin_mean": 0.8,
                    "beam_rank_mean": 1.0,
                    "latency_ms": 45.0,
                },
                "model_b": {
                    "model_revision": "b" * 40,
                    "text": "wrong words from model",
                    "confidence": 0.10,
                    "beam_score_per_token": -0.9,
                    "beam_margin_mean": 0.02,
                    "beam_rank_mean": 4.0,
                    "latency_ms": 110.0,
                },
            },
        }
        self.assertEqual(predict_system(policy, inference_row), "model_a")
        broken = copy.deepcopy(inference_row)
        broken["hypotheses"]["model_a"]["model_revision"] = "latest"
        with self.assertRaisesRegex(RouterError, "pinned model_revision"):
            predict_system(policy, broken)

    def test_public_policy_contains_no_private_speaker_or_transcript_rows(self):
        policy, report = train_and_evaluate(self.load(self.make_rows()), bootstrap_reps=300, seed=23)
        serialized = json.dumps({"policy": policy, "report": report}, ensure_ascii=False)
        self.assertNotIn("reference_gold", serialized)
        self.assertIn("speaker_hmacs_not_exported", serialized)
        for row in self.make_rows():
            self.assertNotIn(row["speaker_hmac"], serialized)
        self.assertNotIn("spoken words stay the same", serialized)
        self.assertNotIn("wrong words from model", serialized)
        self.assertNotIn("clip_id", serialized)

    def test_test_split_is_rejected(self):
        rows = self.make_rows()
        rows[0]["split"] = "test"
        with self.assertRaisesRegex(RouterError, "TEST rows are forbidden"):
            self.load(rows)

    def test_pseudo_reference_is_rejected(self):
        rows = self.make_rows()
        rows[0]["reference_source"] = "pseudo"
        with self.assertRaisesRegex(RouterError, "human gold"):
            self.load(rows)

    def test_train_dev_speaker_overlap_is_rejected(self):
        rows = self.make_rows()
        rows[40]["speaker_hmac"] = rows[0]["speaker_hmac"]
        with self.assertRaisesRegex(RouterError, "speaker leakage"):
            self.load(rows)

    def test_model_revision_drift_is_rejected(self):
        rows = self.make_rows()
        rows[1]["hypotheses"][0]["model_revision"] = "f" * 40
        with self.assertRaisesRegex(RouterError, "model revision drift"):
            self.load(rows)

    def test_model_ids_must_be_consistent_within_each_language(self):
        rows = self.make_rows()
        hindi_train_row = next(row for row in rows if row["language"] == "hindi" and row["split"] == "train")
        hindi_train_row["hypotheses"].pop()
        with self.assertRaisesRegex(RouterError, "inconsistent candidate set"):
            self.load(rows)

    def test_beam_evidence_features_are_used_and_normalized(self):
        rows = self.load(self.make_rows())
        policy, report = train_and_evaluate(rows, bootstrap_reps=300, seed=23)
        self.assertIn("beam_score_per_token_z", policy["feature_names"])
        self.assertIn("beam_margin_mean_z", policy["feature_names"])
        self.assertIn("beam_rank_mean_z", policy["feature_names"])
        self.assertEqual(len(policy["feature_means"]), len(policy["weights"]))

    def test_beam_rank_must_be_positive(self):
        rows = self.make_rows()
        rows[0]["hypotheses"][0]["beam_rank_mean"] = 0
        with self.assertRaisesRegex(RouterError, "below its permitted range"):
            self.load(rows)

    def test_confidence_range_is_validated(self):
        rows = self.make_rows()
        rows[0]["hypotheses"][0]["confidence"] = 1.5
        with self.assertRaisesRegex(RouterError, "above its permitted range"):
            self.load(rows)

    def load(self, rows):
        path = self.write_rows(rows)
        return load_rows(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
