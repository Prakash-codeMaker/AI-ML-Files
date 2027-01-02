from __future__ import annotations
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_bhojpuri_p1_audio_review import choose_batch, category_for

class P1AudioBatchTests(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(category_for(["I", "D"]), "letter_or_acronym")
        self.assertEqual(category_for(["Zero"]), "number_gloss")
        self.assertEqual(category_for(["Bank", "Card"]), "finance_or_digital_service")
    def test_only_exact_p1_rows_are_selected(self):
        rows = [
            {"sample_id":"a","split":"train","speaker_id":"s1","district":"Buxar","scenario":"Read","flags":"bracketed_latin_gloss","duration_seconds":"5","bracketed_latin_terms":"Bank"},
            {"sample_id":"b","split":"train","speaker_id":"s2","district":"Buxar","scenario":"Read","flags":"annotation_markup|bracketed_latin_gloss","duration_seconds":"5","bracketed_latin_terms":"Card"},
            {"sample_id":"c","split":"test","speaker_id":"s3","district":"Buxar","scenario":"Read","flags":"bracketed_latin_gloss","duration_seconds":"5","bracketed_latin_terms":"Zero"},
        ]
        picked = choose_batch(rows, 30)
        self.assertEqual([r["sample_id"] for r in picked], ["a"])
    def test_one_clip_per_speaker(self):
        rows = [
            {"sample_id":"a","split":"train","speaker_id":"s1","district":"Buxar","scenario":"Read","flags":"bracketed_latin_gloss","duration_seconds":"5","bracketed_latin_terms":"Bank"},
            {"sample_id":"b","split":"train","speaker_id":"s1","district":"Buxar","scenario":"Extempore","flags":"bracketed_latin_gloss","duration_seconds":"8","bracketed_latin_terms":"Card"},
            {"sample_id":"c","split":"dev","speaker_id":"s2","district":"Buxar","scenario":"Read","flags":"bracketed_latin_gloss","duration_seconds":"6","bracketed_latin_terms":"Zero"},
        ]
        picked = choose_batch(rows, 30)
        speakers = [r["speaker_id"] for r in picked]
        self.assertEqual(len(speakers), len(set(speakers)))

if __name__ == "__main__":
    unittest.main()
