from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "experiments" / "kaggle_indicvoices_access_preflight.ipynb"


class IndicVoicesAccessPreflightNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.code_cells = [
            "".join(cell.get("source", []))
            for cell in cls.notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        ]
        cls.code = "\n\n".join(cls.code_cells)

    def test_notebook_is_valid_and_all_code_cells_compile(self):
        self.assertEqual(self.notebook.get("nbformat"), 4)
        self.assertGreaterEqual(len(self.code_cells), 4)
        for index, source in enumerate(self.code_cells):
            compile(source, f"indicvoices_preflight_cell_{index}", "exec")

    def test_reads_token_from_kaggle_secret_not_notebook_literal(self):
        self.assertIn('get_secret("HF_TOKEN")', self.code)
        self.assertNotIn('HF_TOKEN = "hf_', self.code)
        self.assertNotIn("print(HF_TOKEN)", self.code)

    def test_pins_repository_revision_before_config_and_row_reads(self):
        self.assertIn("api.dataset_info", self.code)
        self.assertIn("re.fullmatch(r\"[0-9a-f]{40}\", REVISION)", self.code)
        self.assertIn("revision=REVISION", self.code)

    def test_never_loads_publisher_test_split_or_starts_training(self):
        self.assertIn('"publisher_test_split_accessed": False', self.code)
        self.assertIn('"training_started": False', self.code)
        self.assertNotIn('split="test"', self.code)
        self.assertNotIn('split=\'test\'', self.code)
        self.assertNotIn("--execute", self.code)

    def test_audio_feature_is_not_decoded_and_no_raw_row_values_are_printed(self):
        self.assertIn("Audio(decode=False)", self.code)
        self.assertIn('"audio_decoding_performed": False', self.code)
        self.assertNotIn("print(row)", self.code)
        self.assertNotIn("print(HF_TOKEN)", self.code)

    def test_sample_is_bounded_and_only_four_target_languages_are_configured(self):
        self.assertIn("ROWS_PER_SPLIT = 16", self.code)
        self.assertIn('TARGET_LANGUAGES = ("assamese", "bengali", "hindi", "odia")', self.code)
        self.assertIn("streaming=True", self.code)


if __name__ == "__main__":
    unittest.main(verbosity=2)
