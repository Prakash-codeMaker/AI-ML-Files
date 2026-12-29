import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from omnisasr_adapter_injection import (
    expected_trainable_parameters,
    layer_rank,
)


class OmniASRMatchedAdapterPlanTests(unittest.TestCase):
    def test_uniform_sumra_rank16_matches_lora_rank8(self):
        sumra = expected_trainable_parameters("sumra", "uniform_matched")
        lora = expected_trainable_parameters("lora", "uniform_matched")
        self.assertEqual(sumra, 3_244_032)
        self.assertEqual(lora, 3_244_032)
        self.assertEqual(sumra, lora)

    def test_u_schedule_sumra_rank16_8_matches_lora_rank8_4(self):
        sumra = expected_trainable_parameters("sumra", "dama_inspired_u")
        lora = expected_trainable_parameters("lora", "dama_inspired_u")
        self.assertEqual(sumra, 3_170_304)
        self.assertEqual(lora, 3_170_304)
        self.assertEqual(sumra, lora)

    def test_uniform_control_freezes_only_middle_two_layers(self):
        ranks = {layer: layer_rank("sumra", "uniform_matched", layer) for layer in range(24)}
        self.assertEqual([i for i, rank in ranks.items() if rank is None], [11, 12])
        self.assertTrue(all(rank == 16 for i, rank in ranks.items() if rank is not None))
        lora_ranks = {
            layer: layer_rank("lora", "uniform_matched", layer)
            for layer in range(24)
        }
        self.assertEqual(
            [i for i, rank in lora_ranks.items() if rank is None], [11, 12]
        )
        self.assertTrue(all(rank == 8 for rank in lora_ranks.values() if rank is not None))

    def test_u_schedule_is_low_in_middle_and_high_at_edges(self):
        sumra = {i: layer_rank("sumra", "dama_inspired_u", i) for i in range(24)}
        lora = {i: layer_rank("lora", "dama_inspired_u", i) for i in range(24)}
        self.assertTrue(all(sumra[i] == 8 for i in range(9, 14)))
        self.assertTrue(all(sumra[i] == 16 for i in list(range(9)) + list(range(14, 24))))
        self.assertTrue(all(lora[i] == 4 for i in range(9, 14)))
        self.assertTrue(all(lora[i] == 8 for i in list(range(9)) + list(range(14, 24))))

    def test_budget_targets_are_below_one_percent(self):
        model_parameters = 325_982_768
        for schedule in ("uniform_matched", "dama_inspired_u"):
            count = expected_trainable_parameters("sumra", schedule)
            percentage = count / model_parameters * 100
            self.assertGreater(percentage, 0.95)
            self.assertLess(percentage, 1.05)

    def test_invalid_method_and_schedule_are_rejected(self):
        with self.assertRaises(ValueError):
            expected_trainable_parameters("prism", "uniform_matched")
        with self.assertRaises(ValueError):
            expected_trainable_parameters("sumra", "uniform")
        with self.assertRaises(ValueError):
            layer_rank("sumra", "dama_inspired_u", 24)


if __name__ == "__main__":
    unittest.main()
