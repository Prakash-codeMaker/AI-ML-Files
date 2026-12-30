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

from evidence_first_router import load_rows, train_and_evaluate
from evidence_first_diagnostics import DiagnosticError, build_diagnostics, cer_parts


class EvidenceFirstDiagnosticsTests(unittest.TestCase):
    def make_row(self, language, split, index, speaker_suffix):
        reference = "spoken words stay the same"
        model_a_correct = index % 2 == 0
        model_b_correct = not model_a_correct
        model_a = reference if model_a_correct else "wrong words from model"
        model_b = reference if model_b_correct else "wrong words from model"
        return {
            "clip_id": f"{language}-{split}-{index}",
            "language": language,
            "split": split,
            "speaker_hmac": hashlib.sha256(
                f"{language}-{split}-{speaker_suffix}".encode()
            ).hexdigest(),
            "reference_gold": reference,
            "reference_source": "gold",
            "domain": "conversation" if index % 2 else "extempore",
            "duration_seconds": 2.5 + index / 10,
            "snr_db": 18.0 + (index % 5),
            "hypotheses": [
                {
                    "system_id": "model_a",
                    "model_revision": "a" * 40,
                    "text": model_a,
                    "confidence": 0.95 if model_a_correct else 0.10,
                    "latency_ms": 45.0,
                },
                {
                    "system_id": "model_b",
                    "model_revision": "b" * 40,
                    "text": model_b,
                    "confidence": 0.95 if model_b_correct else 0.10,
                    "latency_ms": 110.0,
                },
            ],
        }

    def make_rows(self):
        rows = []
        for language in ("assamese", "bengali", "hindi", "odia"):
            for i in range(40):
                rows.append(self.make_row(language, "train", i, f"train-{i}"))
            for i in range(24):
                rows.append(self.make_row(language, "dev", i, f"dev-{i}"))
        return rows

    def setUp(self):
        self.rows = load_rows_from_memory(self.make_rows())
        self.policy, _ = train_and_evaluate(self.rows, bootstrap_reps=200, seed=23)

    def test_reports_wer_and_whitespace_insensitive_codepoint_cer(self):
        errors, characters = cer_parts("namaskar dosto", "namaskardosto")
        self.assertEqual(errors, 0)
        self.assertEqual(characters, len("namaskardosto"))
        report = build_diagnostics(self.rows, self.policy, bootstrap_reps=200, seed=23)
        self.assertIn("wer", report["quality"]["adaptive_router"]["macro"])
        self.assertIn("cer", report["quality"]["adaptive_router"]["macro"])
        self.assertEqual(
            set(report["quality"]["adaptive_router"]["per_language"]),
            {"assamese", "bengali", "hindi", "odia"},
        )
        for metric in ("wer", "cer"):
            self.assertEqual(
                set(report["speaker_clustered_uncertainty"][metric]["per_language"]),
                {"assamese", "bengali", "hindi", "odia"},
            )
            for bounds in report["speaker_clustered_uncertainty"][metric]["per_language"].values():
                self.assertEqual(len(bounds["speaker_cluster_bootstrap_95ci_pp"]), 2)

    def test_full_fanout_cost_sums_all_candidate_times(self):
        report = build_diagnostics(self.rows, self.policy, bootstrap_reps=200, seed=23)
        runtime = report["runtime"]["adaptive_router"]
        self.assertEqual(
            runtime["full_fanout_sum_candidate_inference_ms"]["mean"], 155.0
        )
        self.assertEqual(
            runtime["full_fanout_sum_candidate_inference_ms"]["p95"], 155.0
        )
        self.assertEqual(
            runtime["full_fanout_sum_candidate_inference_ms"]["observations"], 96
        )
        self.assertGreater(
            runtime["full_fanout_rtf"]["mean"],
            runtime["selected_candidate_rtf"]["mean"],
        )

    def test_missing_candidate_timing_is_not_imputed(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            if row["split"] == "dev":
                row["hypotheses"]["model_b"]["latency_ms"] = None
        report = build_diagnostics(rows, self.policy, bootstrap_reps=200, seed=23)
        runtime = report["runtime"]["adaptive_router"]
        self.assertEqual(
            runtime["full_fanout_sum_candidate_inference_ms"]["observations"], 0
        )
        self.assertEqual(runtime["clips_missing_one_or_more_candidate_timings"], 96)

    def test_private_rows_are_not_in_exported_diagnostics(self):
        report = build_diagnostics(self.rows, self.policy, bootstrap_reps=200, seed=23)
        serialized = json.dumps(report, ensure_ascii=False)
        self.assertNotIn("reference_gold", serialized)
        self.assertNotIn("spoken words stay the same", serialized)
        self.assertNotIn("wrong words from model", serialized)
        for row in self.rows:
            self.assertNotIn(row["speaker_hmac"], serialized)
            self.assertNotIn(row["clip_id"], serialized)
        self.assertFalse(report["privacy"]["private_content_exported"])

    def test_policy_must_be_human_gold_and_speaker_disjoint(self):
        broken = copy.deepcopy(self.policy)
        broken["training_split"] = "pseudo"
        with self.assertRaisesRegex(DiagnosticError, "human-gold TRAIN"):
            build_diagnostics(self.rows, broken, bootstrap_reps=200, seed=23)


def load_rows_from_memory(rows):
    temp = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False)
    try:
        for row in rows:
            temp.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        temp.close()
    path = Path(temp.name)
    try:
        return load_rows(path)
    finally:
        path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
