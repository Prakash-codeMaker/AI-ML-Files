#!/usr/bin/env python3
"""Contract tests for the held-out FLEURS Pravega comparison."""
from __future__ import annotations

import unittest

import benchmark_sovereign_vs_pravega_fleurs_test as bench


class BenchmarkContractTests(unittest.TestCase):
    def test_unicode_normalization_is_deterministic(self):
        self.assertEqual(
            bench.normalize_text("  नमस्ते, दुनिया!  "),
            bench.normalize_text("नमस्ते दुनिया"),
        )

    def test_edit_distance(self):
        self.assertEqual(bench.edit_distance(list("abc"), list("abc")), 0)
        self.assertEqual(bench.edit_distance(list("abc"), list("adc")), 1)

    def test_reference_counts(self):
        counts = bench.reference_counts("ନମସ୍କାର ଦୁନିଆ", "ନମସ୍କାର ଦୁନିଆ")
        self.assertEqual(counts["word_errors"], 0)
        self.assertEqual(counts["char_errors"], 0)
        self.assertGreater(counts["reference_words"], 0)

    def test_paired_bootstrap_positive_favours_pravega(self):
        samples = {}
        sovereign = {}
        pravega = {}
        for language in bench.LANGUAGES:
            samples[language] = [{"duration": 1.0} for _ in range(20)]
            sovereign[language] = [
                {
                    "word_errors": 2,
                    "reference_words": 10,
                    "char_errors": 2,
                    "reference_characters": 20,
                }
                for _ in range(20)
            ]
            pravega[language] = [
                {
                    "word_errors": 1,
                    "reference_words": 10,
                    "char_errors": 1,
                    "reference_characters": 20,
                }
                for _ in range(20)
            ]
        result = bench.paired_bootstrap(
            samples, sovereign, pravega, replicates=200, seed=17
        )
        self.assertEqual(result["macro_wer_improvement_pp"]["mean"], 10.0)
        self.assertEqual(result["macro_cer_improvement_pp"]["mean"], 5.0)
        self.assertIn("positive values favour Pravega", result["metric"])
        self.assertIn("paired on identical FLEURS test clips", result["bootstrap_unit"])

    def test_dataset_policy_is_pinned_to_test_split_only(self):
        self.assertEqual(bench.DATASET_ID, "google/fleurs")
        self.assertTrue(len(bench.DATASET_REVISION) >= 40)
        self.assertEqual(set(bench.LANGUAGES), {"as", "bn", "or"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
