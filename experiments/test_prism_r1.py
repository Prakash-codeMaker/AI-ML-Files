import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.prism_r1.grapheme_residuals import (
    _read_dev_rows, align_graphemes, analyze_rows, graphemes, normalize_text,
)
from experiments.prism_r1.residual_sampler import (
    _apply_overlapping_caps, _capped_group_masses, _group_cap_diagnostic,
    build_sampling_weights,
)

DATASET = "synthetic/indic-demo"
REVISION = "a" * 40
DEV_SPEAKERS = ["f" * 64, "e" * 64, "d" * 64]


def train_row(record_id, language, speaker, text, seconds=60):
    return {
        "record_id": record_id,
        "language": language,
        "speaker_hmac_sha256": (speaker * 64)[:64],
        "reference": text,
        "duration_seconds": seconds,
        "split": "train",
        "dataset_id": DATASET,
        "dataset_revision": REVISION,
    }


def dev_row(record_id, language, speaker, reference, hypothesis):
    return {
        "record_id": record_id,
        "language": language,
        "reference": reference,
        "hypothesis": hypothesis,
        "split": "dev",
        "dataset_id": DATASET,
        "dataset_revision": REVISION,
        "speaker_scope": "global",
        "speaker_hmac_sha256": speaker,
    }


def residual_fixture():
    return analyze_rows([
        dev_row("d1", "Hindi", DEV_SPEAKERS[0], "कमल", "कमल"),
        dev_row("d2", "Hindi", DEV_SPEAKERS[1], "कल", "कमल"),
        dev_row("d3", "Assamese", DEV_SPEAKERS[2], "নমস্কাৰ", "নমস্কাৰ"),
    ])


def train_fixture():
    return [
        train_row("h1", "Hindi", "a", "ककक"),
        train_row("h2", "Hindi", "b", "ममम"),
        train_row("h3", "Hindi", "c", "कमम"),
        train_row("a1", "Assamese", "x", "কক"),
        train_row("a2", "Assamese", "y", "মক"),
    ]


class GraphemeResidualTests(unittest.TestCase):
    def test_indic_combining_sequence_is_one_grapheme(self):
        self.assertEqual(graphemes("কা"), ["কা"])

    def test_unicode_nfc_normalization(self):
        self.assertEqual(normalize_text("e\u0301"), "é")

    def test_alignment_counts_substitution_insertion_and_deletion(self):
        self.assertEqual(
            [x[0] for x in align_graphemes(list("abc"), list("axcZ"))],
            ["M", "S", "M", "I"],
        )
        self.assertEqual(
            [x[0] for x in align_graphemes(list("abc"), list("ac"))],
            ["M", "D", "M"],
        )

    def test_residual_profile_is_dev_only_and_pinned(self):
        result = residual_fixture()
        self.assertEqual(result["source_split"], "dev")
        self.assertFalse(result["test_accessed"])
        self.assertEqual(result["dataset_revision"], REVISION)
        self.assertEqual(result["speaker_count"], 3)
        self.assertGreater(result["by_language"]["Hindi"]["micro_cer"], 0)

    def test_rejects_test_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text(json.dumps({"record_id":"x","language":"Hindi","reference":"क","hypothesis":"ख","split":"test"}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "only split='dev'"):
                _read_dev_rows(path)

    def test_rejects_missing_dataset_identity_or_speaker_hmac(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text(json.dumps({"record_id":"x","language":"Hindi","reference":"क","hypothesis":"ख","split":"dev"}) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "dataset_id"):
                _read_dev_rows(path)


class ResidualSamplerTests(unittest.TestCase):
    def setUp(self):
        self.residual = residual_fixture()
        self.train = train_fixture()

    def test_weights_sum_to_one_and_preserve_sqrt_hour_language_mass(self):
        result = build_sampling_weights(self.train, self.residual)
        self.assertAlmostEqual(result["weight_sum"], 1.0, places=12)
        expected_hi = (3 ** 0.5) / ((3 ** 0.5) + (2 ** 0.5))
        self.assertAlmostEqual(result["languages"]["Hindi"]["realized_mass_after_caps"], expected_hi, places=12)
        self.assertAlmostEqual(result["languages"]["Assamese"]["realized_mass_after_caps"], 1 - expected_hi, places=12)

    def test_dev_residuals_raise_weight_within_language(self):
        result = build_sampling_weights(self.train, self.residual)
        weights = {x["record_id"]: x["sampling_weight"] for x in result["weights"]}
        self.assertGreater(weights["h1"], weights["h2"])

    def test_rejects_train_dev_speaker_overlap(self):
        bad = [dict(self.train[0], speaker_hmac_sha256=DEV_SPEAKERS[0])]
        with self.assertRaisesRegex(ValueError, "speaker overlap between TRAIN and DEV"):
            build_sampling_weights(bad, self.residual)

    def test_rejects_dataset_revision_mismatch(self):
        bad = [dict(self.train[0], dataset_revision="b" * 40)]
        with self.assertRaisesRegex(ValueError, "dataset_revision does not match"):
            build_sampling_weights(bad, self.residual)

    def test_rejects_non_train_rows_and_test_derived_profile(self):
        with self.assertRaisesRegex(ValueError, "only split='train'"):
            build_sampling_weights([dict(self.train[0], split="test")], self.residual)
        bad_profile = dict(self.residual, source_split="test")
        with self.assertRaisesRegex(ValueError, "source_split='dev'"):
            build_sampling_weights(self.train, bad_profile)

    def test_rejects_invalid_speaker_hmac(self):
        bad = [dict(self.train[0], speaker_hmac_sha256="raw-speaker-id")]
        with self.assertRaisesRegex(ValueError, "speaker_hmac_sha256"):
            build_sampling_weights(bad, self.residual)

    def test_output_contains_no_speaker_hmac_or_raw_identifiers(self):
        result = build_sampling_weights(self.train, self.residual)
        serialized = json.dumps(result)
        self.assertNotIn("speaker_hmac_sha256", serialized)
        for speaker in ("a"*64, "b"*64, "c"*64, "x"*64, "y"*64, *DEV_SPEAKERS):
            self.assertNotIn(speaker, serialized)

    def test_individual_speaker_and_phrase_caps(self):
        weights = [1.0] * 12
        speakers = ["sA"] * 10 + ["sB", "sC"]
        capped = _capped_group_masses(weights, speakers, 2.0)
        self.assertTrue(_group_cap_diagnostic(capped, speakers, 2.0)["satisfied"])
        phrases = ["pA"] * 10 + ["pB", "pC"]
        capped = _capped_group_masses(weights, phrases, 1.5)
        self.assertTrue(_group_cap_diagnostic(capped, phrases, 1.5)["satisfied"])

    def test_overlapping_caps_iterate_until_both_constraints_pass(self):
        weights = [0.6691242157, 0.0304671769, 0.8913416077, 0.2941331959,
                   0.2883111711, 0.8392309306, 0.5567369432, 0.7160825735]
        speakers = ["s4", "s5", "s3", "s0", "s4", "s1", "s1", "s2"]
        phrases = ["p2", "p2", "p1", "p0", "p2", "p0", "p0", "p0"]
        _, passes, success = _apply_overlapping_caps(weights, speakers, phrases, 1.5, 1.5, max_iterations=1)
        self.assertEqual(passes, 1)
        self.assertFalse(success)
        final, passes, success = _apply_overlapping_caps(weights, speakers, phrases, 1.5, 1.5, max_iterations=500)
        self.assertTrue(success)
        self.assertGreater(passes, 1)
        self.assertTrue(_group_cap_diagnostic(final, speakers, 1.5)["satisfied"])
        self.assertTrue(_group_cap_diagnostic(final, phrases, 1.5)["satisfied"])
        self.assertAlmostEqual(sum(final), sum(weights), places=9)

    def test_final_diagnostics_can_expose_overlap_conflict(self):
        weights = [0.1873689589, 0.1874459950, 0.2037278854, 0.2339031557, 0.1875540050]
        speakers = ["s3", "s4", "s3", "s3", "s2"]
        phrases = ["p0", "p3", "p1", "p4", "p3"]
        self.assertFalse(_group_cap_diagnostic(weights, speakers, 1.5)["satisfied"])
        self.assertTrue(_group_cap_diagnostic(weights, phrases, 1.5)["satisfied"])

    def test_final_output_contains_cap_diagnostics_and_split_provenance(self):
        result = build_sampling_weights(self.train, self.residual)
        self.assertTrue(result["source_train_only"])
        self.assertEqual(result["train_dev_speaker_overlap"], 0)
        self.assertTrue(result["all_concentration_caps_satisfied"])
        self.assertEqual(set(result["speaker_cap_diagnostics_by_language"]), {"Hindi", "Assamese"})
        self.assertEqual(set(result["phrase_cap_diagnostics_by_language"]), {"Hindi", "Assamese"})


if __name__ == "__main__":
    unittest.main()
