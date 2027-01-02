from __future__ import annotations
import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from finetune_bhojpuri_lora import normalize, edit_distance, corpus_wer

class FinetuneHelpersTests(unittest.TestCase):
    def test_normalizer_preserves_bhojpuri_lexical_text(self):
        self.assertEqual(normalize("हमनी के गाँव में।"),"हमनी के गाँव में")
    def test_edit_distance(self):
        self.assertEqual(edit_distance(["हम","गाँव"],["हम","घर"]),1)
    def test_corpus_wer(self):
        self.assertAlmostEqual(corpus_wer(["हम गाँव जाइब"],["हम घर जाइब"]),1/3)
    def test_empty_reference_is_excluded_from_wer_denominator(self):
        self.assertEqual(corpus_wer(["","हम जाइब"],["कुछ","हम जाइब"]),0.0)

if __name__=="__main__":
    unittest.main()
