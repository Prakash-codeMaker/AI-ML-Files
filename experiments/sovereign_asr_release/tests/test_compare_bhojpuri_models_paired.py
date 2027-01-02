import csv
import tempfile
import unittest
from pathlib import Path
import importlib.util

SCRIPT = Path(__file__).resolve().parents[1] / "compare_bhojpuri_models_paired.py"
spec = importlib.util.spec_from_file_location("compare_bhojpuri_models_paired", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class PairedComparisonTests(unittest.TestCase):
    def test_rejects_duplicate_sample_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.csv"
            fields = ["sample_id", "hypothesis", "status"]
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerow({"sample_id": "x", "hypothesis": "text", "status": "ok"})
                writer.writerow({"sample_id": "x", "hypothesis": "text", "status": "ok"})
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                mod.load_predictions(path, "baseline")

    def test_rejects_failed_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["sample_id", "hypothesis", "status", "error"])
                writer.writeheader()
                writer.writerow({"sample_id": "x", "hypothesis": "", "status": "error", "error": "decode"})
            with self.assertRaisesRegex(ValueError, "failed"):
                mod.load_predictions(path, "candidate")

    def test_bootstrap_returns_paired_delta_intervals(self):
        rows = []
        for speaker in ("s1", "s2", "s3"):
            for _ in range(2):
                rows.append({
                    "speaker_id": speaker,
                    "baseline": {
                        "scorable": True, "reference_words": 4, "word_edits": 2, "wer": 0.5,
                        "reference_graphemes": 8, "char_edits": 3, "cer": 0.375
                    },
                    "candidate": {
                        "scorable": True, "reference_words": 4, "word_edits": 1, "wer": 0.25,
                        "reference_graphemes": 8, "char_edits": 2, "cer": 0.25
                    }
                })
        result = mod.paired_speaker_bootstrap(rows, resamples=1000, seed=7)
        self.assertEqual(result["delta_definition"], "candidate minus baseline; negative favours SraVaani")
        self.assertLess(result["intervals"]["wer_micro"][1], 0)
        self.assertLess(result["intervals"]["cer_micro"][1], 0)


if __name__ == "__main__":
    unittest.main()
