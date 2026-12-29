import json
import tempfile
import unittest
from pathlib import Path

import teacher_complementarity as tc


class AlignmentTests(unittest.TestCase):
    def test_alignment_reconstructs_both_sequences(self):
        left = ["a", "b", "c"]
        right = ["a", "x", "c", "d"]
        result = tc.align(left, right)
        self.assertEqual([a for a, _ in result if a is not None], left)
        self.assertEqual([b for _, b in result if b is not None], right)

    def test_progressive_alignment_preserves_all_sequences(self):
        seqs = [["a", "b", "c"], ["a", "x", "c"], ["a", "b", "c", "d"]]
        columns = tc.progressive(seqs)
        for row, seq in enumerate(seqs):
            self.assertEqual([c[row] for c in columns if c[row] is not None], seq)

    def test_unanimous_rover_preserves_transcript(self):
        models = ["m1", "m2", "m3"]
        weights = {m: 1.0 for m in models}
        self.assertEqual(tc.rover(["hello world"] * 3, models, weights, "word"), "hello world")

    def test_graphemes_round_trip(self):
        text = "କି ନମସ୍କାର"
        self.assertEqual("".join(tc.graphemes(text)), tc.norm(text))


class DataAndCrossFitTests(unittest.TestCase):
    def make_predictions(self):
        rows = []
        for i in range(10):
            rows.extend([
                {"language": "Hindi", "audio_sha256": f"h{i}", "reference": "namaste duniya",
                 "model": "teacher-a", "hypothesis": "namaste duniya", "latency_seconds": 0.1},
                {"language": "Hindi", "audio_sha256": f"h{i}", "reference": "namaste duniya",
                 "model": "teacher-b", "hypothesis": "namaste" if i % 3 == 0 else "namaste duniya",
                 "latency_seconds": 0.2},
            ])
        return rows

    def test_load_and_five_fold_crossfit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            path.write_text("".join(json.dumps(x) + "\n" for x in self.make_predictions()), encoding="utf-8")
            rows = tc.load(path)
            result, oof, details = tc.crossfit(rows, 5, 11)
            self.assertEqual(len(oof), 10)
            self.assertEqual(result["oof_clips"], 10)
            self.assertEqual({x["fold"] for x in details}, {0, 1, 2, 3, 4})

    def test_duplicate_model_rows_rejected(self):
        row = {"language":"Hindi","audio_sha256":"same","reference":"a","model":"m","hypothesis":"a"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                tc.load(path)

    def test_mismatched_references_rejected(self):
        rows = [
            {"language":"Hindi","audio_sha256":"same","reference":"one","model":"m1","hypothesis":"one"},
            {"language":"Hindi","audio_sha256":"same","reference":"two","model":"m2","hypothesis":"two"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
            with self.assertRaises(ValueError):
                tc.load(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
