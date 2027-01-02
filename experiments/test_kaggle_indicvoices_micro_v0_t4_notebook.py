from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "experiments/kaggle_indicvoices_micro_v0_t4_tdt_smoke.ipynb"
T4_RECIPE = ROOT / "experiments/configs/sovereign_tinyasr_micro_v0_kaggle_t4_recipe.json"


class KaggleIndicVoicesMicroV0T4NotebookTests(unittest.TestCase):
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
                compile(
                    "".join(cell.get("source", [])),
                    f"kaggle_indicvoices_micro_v0_cell_{index}",
                    "exec",
                )

    def test_free_t4_gate_is_fail_closed_and_uses_only_gpu_zero(self):
        self.assertIn("torch.cuda.is_available()", self.code)
        self.assertIn('"T4" in gpu_name', self.code)
        self.assertIn("gpu_mem_gib >= 14.0", self.code)
        self.assertIn('os.environ["CUDA_VISIBLE_DEVICES"] = "0"', self.code)
        self.assertIn("free_disk_gib >= 8.0", self.code)
        self.assertIn('if shutil.which("ffmpeg") is None', self.code)
        self.assertIn("no paid fallback", self.markdown)

    def test_pins_data_pipeline_and_upstream_training_sources(self):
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

    def test_ephemeral_hmac_and_private_data_handling(self):
        self.assertIn("secrets.token_hex(32)", self.code)
        self.assertIn('os.environ["SOVEREIGN_SPEAKER_HMAC_KEY"] = hmac_key', self.code)
        self.assertIn('os.environ.pop("SOVEREIGN_SPEAKER_HMAC_KEY",None)', self.code)
        self.assertIn("manifest_audited.jsonl", self.code)
        self.assertIn("source_train_manifest.jsonl", self.code)
        self.assertIn("audit_summary.json", self.code)
        self.assertIn("readiness_report.json", self.code)

    def test_lhotse_and_tokenizer_handoff_is_four_language_train_dev(self):
        self.assertIn('"train_{language}.jsonl"', self.code)
        self.assertIn('"dev_{language}.jsonl"', self.code)
        self.assertIn('"--size","1024"', self.code)
        self.assertIn('"mix.json"', self.code)
        self.assertIn('"dev_all.jsonl.gz"', self.code)
        self.assertIn("processor.get_piece_size() == 1024", self.code)
        self.assertIn("""processor.piece_to_id('"') > 0""", self.code)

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

    def test_output_package_contains_no_audio_or_training_text(self):
        self.assertIn('"audio_or_transcripts_in_package":False', self.code)
        self.assertIn('"speaker_ids_or_hmacs_in_package":False', self.code)
        self.assertIn('"publisher_valid_accessed":False', self.code)
        self.assertIn('"publisher_test_accessed":False', self.code)
        self.assertIn('shutil.copy2(latest,OUT/latest.name)', self.code)
        self.assertIn('shutil.copytree(TOK,OUT/"tokenizers")', self.code)
        self.assertNotIn('shutil.copytree(DATA', self.code)
        self.assertNotIn('shutil.copytree(CUTS', self.code)
        self.assertNotIn('shutil.copytree(WORK', self.code)
        self.assertIn("package deliberately excludes all audio, transcripts", self.markdown)
        self.assertIn("not** prove recognition quality, deployment readiness", self.markdown)

    def test_t4_recipe_preserves_transducer_and_fp16(self):
        recipe = json.loads(T4_RECIPE.read_text(encoding="utf-8"))
        args = recipe["args"]
        self.assertEqual(args["use-bf16"], 0)
        self.assertEqual(args["use-fp16"], 1)
        self.assertEqual(args["tdt-durations"], "0,1,2,3,4")
        self.assertEqual(args["use-transducer"], 1)
        self.assertEqual(args["use-ctc"], 0)
        self.assertEqual(args["encoder-dim"], "192,256,384,256")


if __name__ == "__main__":
    unittest.main()
