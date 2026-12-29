import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from bootstrap_fleurs_sentence_groups import bootstrap_report, normalize_text, row_counts


def fake_row(language, sentence_id, audio_hash, reference, prediction):
    return {
        "language_config": language,
        "publisher_test_id": sentence_id,
        "source_audio_sha256": audio_hash,
        "reference": reference,
        "prediction": prediction,
    }


def fixture_report():
    rows = [
        fake_row("as_in", 1, "a" * 64, "এটা ভাল", "এটা ভাল"),
        fake_row("as_in", 1, "b" * 64, "এটা ভাল", "এটা বাল"),
        fake_row("as_in", 2, "c" * 64, "আৰু এটা", "আৰু"),
        fake_row("bn_in", 1, "d" * 64, "এটি ভালো", "এটি ভালো"),
        fake_row("bn_in", 2, "e" * 64, "আরও একটি", "আরও একটি"),
        fake_row("hi_in", 1, "f" * 64, "यह ठीक है", "यह ठीक है"),
        fake_row("hi_in", 2, "0" * 64, "एक और", "एक"),
        fake_row("or_in", 1, "1" * 64, "ଏହା ଭଲ", "ଏହା ଭଲ"),
        fake_row("or_in", 2, "2" * 64, "ଆଉ ଗୋଟିଏ", "ଆଉ"),
    ]
    return {
        "dataset": {"configs": ["as_in", "bn_in", "hi_in", "or_in"]},
        "results": rows,
    }


class FleursSentenceGroupBootstrapTests(unittest.TestCase):
    def test_normalization_preserves_indic_marks_and_removes_punctuation(self):
        self.assertEqual(normalize_text("  नमस्ते, दुनिया!  "), "नमस्ते दुनिया")

    def test_row_counts_uses_unicode_grapheme_clusters(self):
        counts = row_counts({
            "reference": "कि",
            "prediction": "क",
        })
        self.assertEqual(counts["reference_graphemes"], 1)
        self.assertEqual(counts["grapheme_errors"], 1)

    def test_bootstrap_is_reproducible_and_reports_sentence_groups(self):
        report = bootstrap_report(fixture_report(), resamples=1000, seed=29)
        repeated = bootstrap_report(fixture_report(), resamples=1000, seed=29)
        self.assertEqual(report, repeated)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["recordings"], 9)
        self.assertEqual(report["per_language"]["as_in"]["recording_count"], 3)
        self.assertEqual(report["per_language"]["as_in"]["sentence_group_count"], 2)
        self.assertEqual(
            report["resampling_unit"],
            "publisher_test_id (sentence group), resampled within language",
        )
        self.assertIn("NOT_ESTIMATED", report["speaker_uncertainty"])
        for lang in ("as_in", "bn_in", "hi_in", "or_in"):
            self.assertLessEqual(
                report["per_language"][lang]["micro_wer_95_ci"][0],
                report["per_language"][lang]["micro_wer_95_ci"][1],
            )

    def test_duplicate_audio_hash_is_rejected(self):
        report = fixture_report()
        report["results"].append(dict(report["results"][0], publisher_test_id=99))
        with self.assertRaisesRegex(ValueError, "duplicate source audio hash"):
            bootstrap_report(report, resamples=100)

    def test_invalid_audio_hash_is_rejected(self):
        report = fixture_report()
        report["results"][0]["source_audio_sha256"] = "not-a-hash"
        with self.assertRaisesRegex(ValueError, "invalid source_audio_sha256"):
            bootstrap_report(report, resamples=100)

    def test_macro_interval_is_conditional_on_fixed_language_set(self):
        report = bootstrap_report(fixture_report(), resamples=1000, seed=7)
        self.assertIn("fixed four-language set", report["language_estimand"])
        self.assertIn("fixed_language_macro", report)
        self.assertIn("wer_95_ci", report["fixed_language_macro"])


if __name__ == "__main__":
    unittest.main()
