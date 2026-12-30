from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from merge_indicconformer_600m_adapter import (
    ADAPTER_FORMAT,
    EXPECTED_BASE_SHA256,
    apply_adapter_payload,
    validate_adapter_payload,
    validate_run_summary,
    verify_reloaded_adapter,
)


class DummyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Module()
        self.encoder.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])
        self.ctc_decoder = torch.nn.Linear(2, 3)


class Merge600MAdapterTests(unittest.TestCase):
    def make_payload(self, model):
        return {
            "format": ADAPTER_FORMAT,
            "base_checkpoint_sha256": EXPECTED_BASE_SHA256,
            "encoder_layer_index": 1,
            "encoder_layer_count": len(model.encoder.layers),
            "ctc_decoder": {k: v.detach().clone() for k, v in model.ctc_decoder.state_dict().items()},
            "encoder_final_block": {k: v.detach().clone() for k, v in model.encoder.layers[1].state_dict().items()},
        }

    def test_adapter_loads_only_requested_blocks_strictly(self):
        model = DummyModel()
        before_first_layer = {k: v.clone() for k, v in model.encoder.layers[0].state_dict().items()}
        payload = self.make_payload(model)
        report = apply_adapter_payload(model, payload, base_sha256=EXPECTED_BASE_SHA256)
        self.assertTrue(report["strict_state_load"])
        for name, value in model.encoder.layers[0].state_dict().items():
            self.assertTrue(torch.equal(value, before_first_layer[name]))

    def test_adapter_format_and_base_hash_are_enforced(self):
        model = DummyModel()
        payload = self.make_payload(model)
        payload["format"] = "wrong-format"
        with self.assertRaises(ValueError):
            validate_adapter_payload(payload, base_sha256=EXPECTED_BASE_SHA256, layer_count=2)

    def test_layer_count_must_match(self):
        model = DummyModel()
        payload = self.make_payload(model)
        with self.assertRaises(ValueError):
            validate_adapter_payload(payload, base_sha256=EXPECTED_BASE_SHA256, layer_count=3)

    def test_reloaded_tensors_match_exactly(self):
        model = DummyModel()
        payload = self.make_payload(model)
        apply_adapter_payload(model, payload, base_sha256=EXPECTED_BASE_SHA256)
        verify_reloaded_adapter(model, payload, layer_index=1)

    def test_training_summary_rejects_publisher_test_exposure(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter.pt"
            adapter.write_bytes(b"adapter")
            digest = hashlib.sha256(adapter.read_bytes()).hexdigest()
            summary = {
                "status": "completed",
                "base_checkpoint_sha256": EXPECTED_BASE_SHA256,
                "adapter_sha256": digest,
                "publisher_test_split_accessed": True,
                "dataset": {"publisher_test_split_accessed": False},
                "training_device": "cpu",
                "optimizer_updates_completed": 500,
            }
            with self.assertRaises(ValueError):
                validate_run_summary(summary, adapter)

    def test_adapter_checksum_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter.pt"
            adapter.write_bytes(b"adapter")
            summary = {
                "status": "completed",
                "base_checkpoint_sha256": EXPECTED_BASE_SHA256,
                "adapter_sha256": "0" * 64,
                "publisher_test_split_accessed": False,
                "dataset": {"publisher_test_split_accessed": False},
                "training_device": "cpu",
                "optimizer_updates_completed": 500,
            }
            with self.assertRaises(ValueError):
                validate_run_summary(summary, adapter)


if __name__ == "__main__":
    unittest.main()
