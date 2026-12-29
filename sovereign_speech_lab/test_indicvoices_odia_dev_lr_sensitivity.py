import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "omniasr_odia_dev_lr_sensitivity.py"


def load_module():
    spec = importlib.util.spec_from_file_location("odia_dev_lr_sensitivity", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load DEV sensitivity script")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OdiaDevLearningRateSensitivityTests(unittest.TestCase):
    def test_sumra_rates_and_lora_reference_are_frozen(self):
        module = load_module()
        self.assertEqual(module.SUMRA_RATES, (1e-4, 5e-5, 2e-5))
        self.assertEqual(module.LORA_REFERENCE_RATE, 1e-4)

    def test_script_does_not_reference_test_loader_or_test_split(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("sample_test_recordings", source)
        self.assertNotIn('split="test"', source)
        self.assertNotIn('"test", TEST_', source)

    def test_script_has_separate_output_report(self):
        module = load_module()
        self.assertNotEqual(module.OUTPUT, Path("reports/omniasr_odia_adapter_training_pilot/report.json"))


if __name__ == "__main__":
    unittest.main()
