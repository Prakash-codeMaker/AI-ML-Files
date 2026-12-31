from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "experiments/kaggle_free_gpu_tinyasr_micro_v0_t4_smoke.ipynb"
T4_RECIPE = ROOT / "experiments/configs/sovereign_tinyasr_micro_v0_kaggle_t4_recipe.json"


class KaggleMicroV0T4NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.code = "\n".join(
            "".join(cell.get("source", []))
            for cell in cls.nb.get("cells", [])
            if cell.get("cell_type") == "code"
        )

    def test_notebook_json_and_code_cells_compile(self):
        self.assertEqual(self.nb["nbformat"], 4)
        self.assertGreaterEqual(len(self.nb["cells"]), 10)
        for index, cell in enumerate(self.nb["cells"]):
            if cell.get("cell_type") == "code":
                source = "".join(cell.get("source", []))
                compile(source, f"kaggle_micro_v0_cell_{index}", "exec")

    def test_free_t4_preflight_is_fail_closed(self):
        self.assertIn("torch.cuda.is_available()", self.code)
        self.assertIn("gpu_mem_gib >= 14.0", self.code)
        self.assertIn("'T4' in gpu_name", self.code)
        self.assertIn("CUDA_VISIBLE_DEVICES'] = '0'", self.code)

    def test_four_language_fleurs_only_bundle_is_pinned(self):
        self.assertIn("70bb2e84b976b7e960aa89f1c648e09c59f894dd", self.code)
        self.assertIn("512','--dev-per-language','128", self.code)
        self.assertIn("fleurs14_exclusion_ledger_2026-12-29.json", self.code)
        self.assertIn("publisher_test_split_accessed", self.code)

    def test_sovereign_data_preparation_code_revision_is_pinned(self):
        self.assertIn("b2b3f159cbfa0bd3751c06137455e6dab95a0caf", self.code)
        self.assertIn("SOVEREIGN_CODE_REVISION", self.code)

    def test_upstream_source_and_icefall_revisions_are_immutable(self):
        self.assertIn("0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239", self.code)
        self.assertIn("e22bc78f9827ce4059cd4598c19ad08415802c0a", self.code)

    def test_training_is_from_scratch_fp16_and_bounded(self):
        self.assertIn("'--start-step','0'", self.code)
        self.assertIn("'--end-step','1'", self.code)
        self.assertIn("'--cooldown','1'", self.code)
        self.assertIn("'--max-duration','6'", self.code)
        self.assertIn("argv.index('--use-bf16')+1] == '0'", self.code)
        self.assertIn("argv.index('--use-fp16')+1] == '1'", self.code)
        self.assertIn("assert '--init' not in argv and '--v5-init' not in argv", self.code)
        self.assertIn("smoke_recipe['args']['average-period'] = 1", self.code)
        self.assertIn("argv.index('--average-period')+1] == '1'", self.code)
        self.assertIn("argv.index('--save-every-n')+1] == '1'", self.code)
        self.assertIn("argv.index('--v5-max-steps')+1] == '1'", self.code)
        self.assertIn("completed_updates == 1", self.code)
        self.assertIn("tdt_kernel is not None", self.code)
        self.assertIn("import pruned_tdt", self.code)

    def test_outputs_omit_audio_and_transcript_rows(self):
        self.assertIn("audio_or_transcript_in_package", self.code)
        self.assertIn("optimizer_steps_completed", self.code)
        self.assertIn("False,", self.code)
        markdown = "\\n".join(
            "".join(cell.get("source", []))
            for cell in self.nb["cells"]
            if cell.get("cell_type") == "markdown"
        ).lower()
        self.assertIn("no audio or transcripts are included", markdown)

    def test_t4_recipe_uses_fp16_and_preserves_tdt(self):
        recipe = json.loads(T4_RECIPE.read_text(encoding="utf-8"))
        args = recipe["args"]
        self.assertEqual(args["use-bf16"], 0)
        self.assertEqual(args["use-fp16"], 1)
        self.assertEqual(args["tdt-durations"], "0,1,2,3,4")
        self.assertEqual(args["use-transducer"], 1)
        self.assertEqual(args["use-ctc"], 0)


if __name__ == "__main__":
    unittest.main()
