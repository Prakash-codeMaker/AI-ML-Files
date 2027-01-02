from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT))

from train_fleurs_micro_ctc_pilot import (
    MicroCTC, build_vocabulary, character_similarity,
    decode_greedy, decode_greedy_with_diagnostics, normalize_text, score_text,
)


class MicroCTCPilotTests(unittest.TestCase):
    def test_unicode_normalization_preserves_indic_marks_and_spaces(self):
        self.assertEqual(normalize_text(" नमस्ते, दुनिया! "), "नमस्ते दुनिया")

    def test_teacher_consensus_similarity_is_normalized(self):
        self.assertGreaterEqual(
            character_similarity("नमस्ते, दुनिया!", "नमस्ते दुनिया"), 0.95
        )
        self.assertEqual(character_similarity("", "नमस्ते"), 0.0)

    def test_vocabulary_has_blank_unknown_and_space(self):
        tokens, vocab = build_vocabulary(["नमस्ते दुनिया", "অসমীয়া"])
        self.assertEqual(tokens[0], "<blank>")
        self.assertEqual(tokens[1], "<unk>")
        self.assertEqual(tokens[2], " ")
        self.assertEqual(vocab[" "], 2)

    def test_ctc_greedy_decoder_collapses_repeats_and_blanks(self):
        tokens = ["<blank>", "<unk>", " ", "न", "म"]
        self.assertEqual(decode_greedy([3, 3, 0, 4, 4, 0, 2, 3], tokens), "नम न")

    def test_micro_ctc_forward_preserves_valid_time_dimension(self):
        model = MicroCTC(vocabulary_size=32, hidden=32)
        features = torch.randn(3, 41, 80)
        lengths = torch.tensor([41, 35, 28])
        logits = model(features, lengths)
        self.assertEqual(tuple(logits.shape), (3, 41, 32))
        self.assertGreater(sum(p.numel() for p in model.parameters()), 0)

    def test_grapheme_cer_scoring_uses_unicode_clusters(self):
        result = score_text("क्ष", "क")
        self.assertEqual(result["cer_units"], 1)
        self.assertEqual(result["cer_errors"], 1)



    def test_ctc_decoder_reports_blank_collapse_without_retaining_text(self):
        tokens = ["<blank>", "<unk>", " ", "न", "म"]
        hypothesis, diagnostics = decode_greedy_with_diagnostics(
            [0, 0, 3, 3, 0, 4, 4, 0], tokens
        )
        self.assertEqual(hypothesis, "नम")
        self.assertEqual(diagnostics["frames"], 8)
        self.assertEqual(diagnostics["nonblank_frame_count"], 4)
        self.assertAlmostEqual(diagnostics["blank_frame_fraction"], 0.5)
        self.assertEqual(diagnostics["unique_nonblank_label_count"], 2)
        empty, empty_stats = decode_greedy_with_diagnostics([0, 0, 0, 0], tokens)
        self.assertEqual(empty, "")
        self.assertEqual(empty_stats["blank_frame_fraction"], 1.0)
        self.assertEqual(empty_stats["nonblank_frame_count"], 0)

if __name__ == "__main__":
    unittest.main(verbosity=2)
