from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "experiments" / "kaggle_indicvoices_raw_archive_preflight.ipynb"


class IndicVoicesRawArchiveNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.cells = [
            "".join(cell.get("source", []))
            for cell in cls.notebook.get("cells", [])
            if cell.get("cell_type") == "code"
        ]
        cls.code = "\n\n".join(cls.cells)
        cls.all_source = "\n\n".join(
            "".join(cell.get("source", [])) for cell in cls.notebook.get("cells", [])
        )

    def test_notebook_and_code_cells_compile(self):
        self.assertEqual(self.notebook.get("nbformat"), 4)
        self.assertGreaterEqual(len(self.cells), 3)
        for index, cell in enumerate(self.cells):
            compile(cell, f"raw_archive_preflight_cell_{index}", "exec")

    def test_notebook_is_limited_to_v1_valid_archives(self):
        self.assertIn("v1 VALID", self.all_source)
        self.assertIn("--download", self.code)
        self.assertIn("--sample-audio-per-archive', '8", self.code)
        self.assertNotIn("HF_TOKEN", self.code)

    def test_no_gpu_and_no_training_are_requested(self):
        self.assertIn("CPU only", self.all_source)
        self.assertIn("no GPU requested", self.code)
        self.assertNotIn("accelerator='gpu'", self.code)
        self.assertNotIn("split='test'", self.code)
        self.assertNotIn('split="test"', self.code)

    def test_loads_preflight_script_from_project_branch_and_reports_aggregate(self):
        self.assertIn("preflight_indicvoices_raw_archives.py", self.code)
        self.assertIn("indicvoices_v1_valid_preflight.json", self.code)
        self.assertIn("raw speaker identifiers", self.all_source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
