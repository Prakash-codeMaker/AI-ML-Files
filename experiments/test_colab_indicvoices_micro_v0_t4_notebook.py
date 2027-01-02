from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "experiments/colab_indicvoices_micro_v0_t4_tdt_smoke.ipynb"


class ColabIndicVoicesMicroV0T4NotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cls.cells = cls.nb.get("cells", [])
        cls.code = "\n".join(
            "".join(cell.get("source", []))
            for cell in cls.cells
            if cell.get("cell_type") == "code"
        )
        cls.markdown = "\n".join(
            "".join(cell.get("source", []))
            for cell in cls.cells
            if cell.get("cell_type") == "markdown"
        ).lower()

    def test_notebook_json_and_every_code_cell_compile(self):
        self.assertEqual(self.nb["nbformat"], 4)
        self.assertGreaterEqual(len(self.cells), 16)
        for index, cell in enumerate(self.cells):
            if cell.get("cell_type") == "code":
                compile("".join(cell.get("source", [])), f"colab_indicvoices_cell_{index}", "exec")

    def test_colab_runtime_and_free_t4_guard_are_fail_closed(self):
        self.assertIn("import google.colab", self.code)
        self.assertIn('Path("/content")', self.code)
        self.assertNotIn("/kaggle/", self.code)
        self.assertIn("torch.cuda.is_available()", self.code)
        self.assertIn('"T4" in gpu_name', self.code)
        self.assertIn("gpu_mem_gib >= 14.0", self.code)
        self.assertIn('os.environ["CUDA_VISIBLE_DEVICES"] = "0"', self.code)
        self.assertIn('shutil.disk_usage("/content")', self.code)
        self.assertIn('if shutil.which("ffmpeg") is None', self.code)
        self.assertIn("free tier", self.markdown)
        self.assertIn("do not enable colab pro", self.markdown)
        self.assertIn("12 hours", self.markdown)

    def test_pins_same_training_and_data_sources(self):
        self.assertIn("84a6a9f9ccc80f7c52a4cda216d6a4d3c5485593", self.code)
        self.assertIn("b2b3f159cbfa0bd3751c06137455e6dab95a0caf", self.code)
        self.assertIn("0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239", self.code)
        self.assertIn("e22bc78f9827ce4059cd4598c19ad08415802c0a", self.code)
        self.assertIn("DATA_PIPELINE_REVISION", self.code)

    def test_bounded_whole_speaker_natural_speech_split_and_test_exclusion(self):
        self.assertIn("assamese=384,bengali=384,hindi=256,odia=5120", self.code)
        self.assertIn('"--max-total-mib","6144"', self.code)
        self.assertIn('"--target-speakers-per-language","192"', self.code)
        self.assertIn('"--max-recordings-per-speaker","8"', self.code)
        self.assertIn('"--max-segments-per-language","10000"', self.code)
        self.assertIn('"--max-output-mib","4096"', self.code)
        self.assertIn('"--dev-fraction","0.20"', self.code)
        self.assertIn('"publisher_test_accessed"] is False', self.code)
        self.assertIn('"publisher_valid_accessed"] is False', self.code)

    def test_hmac_is_ephemeral_and_data_stays_out_of_package(self):
        self.assertIn("secrets.token_hex(32)", self.code)
        self.assertIn('os.environ["SOVEREIGN_SPEAKER_HMAC_KEY"] = hmac_key', self.code)
        self.assertIn('os.environ.pop("SOVEREIGN_SPEAKER_HMAC_KEY",None)', self.code)
        self.assertIn('"audio_or_transcripts_in_package":False', self.code)
        self.assertIn('"speaker_ids_or_hmacs_in_package":False', self.code)
        self.assertIn('shutil.copy2(latest,OUT/latest.name)', self.code)
        self.assertIn('shutil.copytree(TOK,OUT/"tokenizers")', self.code)
        self.assertNotIn('shutil.copytree(DATA', self.code)
        self.assertNotIn('shutil.copytree(CUTS', self.code)
        self.assertIn("files.download(str(archive))", self.code)
        self.assertIn("package deliberately excludes all audio, transcripts", self.markdown)

    def test_training_is_scratch_fp16_tdt_and_bounded(self):
        self.assertIn('"--start-step","0"', self.code)
        self.assertIn('"--end-step","100"', self.code)
        self.assertIn('"--cooldown","20"', self.code)
        self.assertIn('"--max-duration","120"', self.code)
        self.assertIn('"--dry-run"', self.code)
        self.assertIn('argv.index("--use-fp16")+1] == "1"', self.code)
        self.assertIn('argv.index("--use-bf16")+1] == "0"', self.code)
        self.assertIn('"--init" not in argv and "--v5-init" not in argv', self.code)
        self.assertIn("from tdt_loss import numba_tdt", self.code)
        self.assertIn("import pruned_tdt", self.code)
        self.assertIn("assert tdt_kernel is not None", self.code)
        self.assertIn("assert updates == 100", self.code)


if __name__ == "__main__":
    unittest.main()
