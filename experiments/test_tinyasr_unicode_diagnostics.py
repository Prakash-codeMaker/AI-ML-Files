import unittest

from tinyasr_unicode_diagnostics import (
    aggregate_unicode_profiles,
    unicode_error_profile,
)


class TinyASRUnicodeDiagnosticsTests(unittest.TestCase):
    def test_identical_text_has_no_edits_and_no_text_fields(self):
        profile = unicode_error_profile("नमस्ते दुनिया", "नमस्ते दुनिया")
        self.assertGreater(profile["operations"].get("match", 0), 0)
        self.assertEqual(profile["substitutions_by_class"], {})
        self.assertEqual(profile["deletions_by_class"], {})
        self.assertEqual(profile["insertions_by_class"], {})
        self.assertNotIn("reference", profile)
        self.assertNotIn("hypothesis", profile)
        self.assertNotIn("नमस्ते", str(profile))

    def test_dependent_vowel_matra_change_is_categorized(self):
        profile = unicode_error_profile("कि", "की")
        self.assertEqual(profile["operations"].get("substitution"), 1)
        self.assertEqual(
            profile["substitutions_by_class"],
            {"dependent_vowel_sign->dependent_vowel_sign": 1},
        )
        self.assertEqual(
            profile["indic_feature_edit_touches"].get("dependent_vowel_sign"), 1
        )

    def test_nukta_and_virama_features_are_detected(self):
        nukta = unicode_error_profile("क़", "क")
        self.assertGreaterEqual(
            nukta["indic_feature_edit_touches"].get("nukta", 0), 1
        )
        virama = unicode_error_profile("क्", "क")
        self.assertGreaterEqual(
            virama["indic_feature_edit_touches"].get("virama_halant", 0), 1
        )

    def test_nasal_mark_change_is_detected(self):
        profile = unicode_error_profile("क", "कं")
        self.assertGreaterEqual(
            profile["indic_feature_edit_touches"].get("nasal_or_visarga_mark", 0), 1
        )

    def test_aggregate_contains_only_language_level_counts(self):
        rows = [
            {"language": "hindi", "unicode_error_profile": unicode_error_profile("कि", "की")},
            {"language": "hindi", "unicode_error_profile": unicode_error_profile("क़", "क")},
            {"language": "bengali", "unicode_error_profile": unicode_error_profile("কথা", "কতা")},
        ]
        result = aggregate_unicode_profiles(rows)
        self.assertEqual(result["by_language"]["hindi"]["clips"], 2)
        self.assertEqual(result["by_language"]["bengali"]["clips"], 1)
        serialized = str(result)
        for private_text in ("कि", "की", "क़", "কথা", "কতা"):
            self.assertNotIn(private_text, serialized)
        self.assertNotIn("audio", result)
        self.assertNotIn("sentence_group_id", result)

    def test_punctuation_and_case_follow_scorer_normalization(self):
        left = unicode_error_profile("WORLD!", "world")
        self.assertEqual(left["operations"].get("substitution", 0), 0)
        self.assertEqual(left["operations"].get("deletion", 0), 0)
        self.assertEqual(left["operations"].get("insertion", 0), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
