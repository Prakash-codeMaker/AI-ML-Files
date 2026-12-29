import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCRIPT = ROOT / "scripts" / "omniasr_odia_adapter_training_pilot.py"


def load_training_module():
    spec = importlib.util.spec_from_file_location("sovereign_odia_training_pilot", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not create import specification for Odia training pilot")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OdiaTrainingPilotContractTests(unittest.TestCase):
    def test_adapter_injection_helper_is_available_for_training_and_reload(self):
        module = load_training_module()
        self.assertTrue(callable(module.inject_omniasr_adapters))

    def test_test_sample_seed_matches_fixed_four_language_baseline(self):
        module = load_training_module()
        expected_odia_seed = 20261229 + 3 * 1009
        self.assertEqual(module.TEST_SAMPLE_SEED, expected_odia_seed)

    def test_both_adapter_arms_have_identical_fixed_update_budget(self):
        module = load_training_module()
        self.assertEqual(module.TRAIN_STEPS, 40)
        self.assertEqual(module.TRAIN_SAMPLE_SEED, module.TRAINING_SEED + 20261216)
        self.assertEqual(module.DEV_SAMPLE_SEED, module.TRAIN_SAMPLE_SEED + 29)


if __name__ == "__main__":
    unittest.main()
