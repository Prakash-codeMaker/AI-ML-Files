from __future__ import annotations
import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_bhojpuri_transformers import metrics, select_dev_config

class DecoderSweepTests(unittest.TestCase):
    def test_dev_selection_prefers_lowest_wer(self):
        items = [
            {"num_beams": 1, "metrics": {"wer_micro": .60, "wer_macro": .61, "cer_micro": .30}},
            {"num_beams": 2, "metrics": {"wer_micro": .55, "wer_macro": .58, "cer_micro": .29}},
            {"num_beams": 4, "metrics": {"wer_micro": .57, "wer_macro": .57, "cer_micro": .28}},
        ]
        self.assertEqual(select_dev_config(items)["num_beams"], 2)

    def test_ties_break_by_macro_wer_then_cer_then_smaller_beam(self):
        items = [
            {"num_beams": 4, "metrics": {"wer_micro": .5, "wer_macro": .52, "cer_micro": .25}},
            {"num_beams": 2, "metrics": {"wer_micro": .5, "wer_macro": .51, "cer_micro": .26}},
            {"num_beams": 1, "metrics": {"wer_micro": .5, "wer_macro": .51, "cer_micro": .26}},
        ]
        self.assertEqual(select_dev_config(items)["num_beams"], 1)

    def test_annotation_only_reference_is_excluded(self):
        rows = [
            {"speaker_id":"a", "scorable":True, "reference_words":4, "word_edits":1, "wer":.25,
             "reference_graphemes":10, "char_edits":2, "cer":.2},
            {"speaker_id":"b", "scorable":False, "reference_words":0, "word_edits":None, "wer":None,
             "reference_graphemes":0, "char_edits":None, "cer":None},
        ]
        result = metrics(rows)
        self.assertEqual(result["utterances"], 2)
        self.assertEqual(result["scorable_utterances"], 1)
        self.assertAlmostEqual(result["wer_micro"], .25)
        self.assertAlmostEqual(result["cer_micro"], .2)

    def test_empty_inputs_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "no scorable"):
            metrics([])
        with self.assertRaisesRegex(ValueError, "empty dev leaderboard"):
            select_dev_config([])

if __name__ == "__main__":
    unittest.main()
