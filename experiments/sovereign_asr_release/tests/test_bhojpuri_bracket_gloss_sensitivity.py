# CI test: bracket-gloss scorer remains diagnostic only
from __future__ import annotations
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from analyze_bhojpuri_bracket_glosses import normalize, has_bracketed_latin, score

class BracketGlossSensitivityTests(unittest.TestCase):
    def test_strict_normalizer_keeps_bracketed_term(self):
        self.assertEqual(normalize("फ्रीचार्ज [Freecharge]"),"फ्रीचार्ज freecharge")
    def test_diagnostic_normalizer_removes_bracketed_term(self):
        self.assertEqual(normalize("फ्रीचार्ज [Freecharge]",True),"फ्रीचार्ज")
    def test_angle_tag_latin_is_not_bracketed_gloss(self):
        self.assertFalse(has_bracketed_latin("<Persistent-noise-start> हमनी"))
    def test_bracketed_latin_is_detected(self):
        self.assertTrue(has_bracketed_latin("कार्ड [Card]"))
    def test_strict_score_uses_same_normalizer_for_reference_and_hypothesis(self):
        rows=[{"reference_scorable":"True","reference_raw":"हम कार्ड [Card]","hypothesis":"हम कार्ड [Card]"}]
        self.assertEqual(score(rows,False)["micro_wer"],0.0)
        self.assertEqual(score(rows,True)["micro_wer"],0.0)

if __name__=="__main__":
    unittest.main()
