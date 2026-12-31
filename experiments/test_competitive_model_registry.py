import json
import unittest
from pathlib import Path


class CompetitiveModelRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry_path = Path(__file__).with_name("competitive_model_registry_2026-12-29.json")
        cls.registry = json.loads(cls.registry_path.read_text(encoding="utf-8"))

    def test_registry_has_date_scope_and_candidates(self):
        self.assertEqual(self.registry["as_of"], "2026-12-30")
        self.assertIn("Indian", self.registry["scope"])
        self.assertGreaterEqual(len(self.registry["candidates"]), 10)

    def test_candidate_ids_are_unique_and_source_links_are_https(self):
        candidates = self.registry["candidates"]
        ids = [row["id"] for row in candidates]
        self.assertEqual(len(ids), len(set(ids)))
        for row in candidates:
            self.assertTrue(row["id"])
            self.assertTrue(row["role"])
            self.assertTrue(row["source_urls"])
            self.assertTrue(all(url.startswith("https://") for url in row["source_urls"]))

    def test_indic_transcribe_not_marked_as_permissive_base(self):
        row = next(x for x in self.registry["candidates"] if x["id"] == "indic-transcribe-core")
        self.assertEqual(row["license"]["category"], "conditional_share_alike")
        self.assertEqual(row["license"]["project_decision"], "benchmark_only_until_full_license_review")

    def test_qwen3_coverage_is_not_claimed_as_all_indic(self):
        row = next(x for x in self.registry["candidates"] if x["id"] == "qwen3-asr")
        self.assertEqual(row["coverage"]["languages"], 30)
        self.assertIn("not a complete", row["coverage"]["detail"])

    def test_tinyasr_is_registered_as_a_matched_indic_challenger(self):
        row = next(x for x in self.registry["candidates"] if x["id"] == "telegram-tinyasr-int4")
        self.assertIn("GPL-3.0-or-later", row["license"]["declared"])
        self.assertIn("Apache-2.0", row["license"]["declared"])
        self.assertEqual(
            row["license"]["project_decision"],
            "research_only_until_publisher_resolves_model_card_vs_hub_metadata_conflict",
        )
        self.assertEqual(row["coverage"]["languages"], 12)
        self.assertIn("not one universal", row["coverage"]["detail"])
        self.assertEqual(
            row["publisher_claims"]["status"],
            "publisher_reported_unverified_by_SOVEREIGN",
        )

    def test_required_protocol_forbids_test_leakage(self):
        policy = " ".join(self.registry["required_protocol"]).lower()
        self.assertIn("test", policy)
        self.assertIn("speaker-disjoint", policy)
        self.assertIn("publisher claims", policy)


if __name__ == "__main__":
    unittest.main(verbosity=2)
