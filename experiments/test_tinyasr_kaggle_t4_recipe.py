from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "experiments/configs/sovereign_tinyasr_micro_v0_recipe.json"
T4 = ROOT / "experiments/configs/sovereign_tinyasr_micro_v0_kaggle_t4_recipe.json"


class TinyASRKaggleT4RecipeTests(unittest.TestCase):
    def test_t4_overlay_preserves_model_architecture_and_tdt_recipe(self):
        base = json.loads(BASE.read_text(encoding="utf-8"))
        t4 = json.loads(T4.read_text(encoding="utf-8"))
        self.assertEqual(base["recipe"], t4["recipe"])
        self.assertEqual(base["tokenizer_size"], t4["tokenizer_size"])
        self.assertEqual(base["env"], t4["env"])
        for key in (
            "num-encoder-layers", "encoder-dim", "encoder-unmasked-dim",
            "feedforward-dim", "num-heads", "downsampling-factor",
            "tdt-durations", "chunk-size", "left-context-frames",
            "causal", "use-zapformer", "use-transducer", "use-ctc",
            "use-attention-decoder", "lang-dec", "tdt-prune-range",
            "tdt-sigma", "tdt-simple-scale",
        ):
            self.assertEqual(base["args"][key], t4["args"][key], key)

    def test_t4_uses_fp16_not_bf16(self):
        args = json.loads(T4.read_text(encoding="utf-8"))["args"]
        self.assertEqual(args["use-bf16"], 0)
        self.assertEqual(args["use-fp16"], 1)

    def test_tdt_remains_causal_transducer_and_no_ctc(self):
        args = json.loads(T4.read_text(encoding="utf-8"))["args"]
        self.assertEqual(args["causal"], 1)
        self.assertEqual(args["use-transducer"], 1)
        self.assertEqual(args["use-ctc"], 0)
        self.assertEqual(args["tdt-durations"], "0,1,2,3,4")


if __name__ == "__main__":
    unittest.main()
