#!/usr/bin/env python3
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from tinyasr_tdt_greedy_decode_smoke import _load_selected_checkpoint_model  # noqa: E402


class StateHolder:
    def __init__(self):
        self.values = {}

    def load_state_dict(self, values, strict=False):
        self.values = {key: value.clone() for key, value in values.items()}


def fake_icefall_loader(path, model, model_avg):
    # Mirrors the pinned loader's important behavior: it consumes both
    # model keys from the return dictionary after loading their modules.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    checkpoint.pop("model")
    if model_avg is not None and "model_avg" in checkpoint:
        model_avg.load_state_dict(checkpoint["model_avg"])
        checkpoint.pop("model_avg")
    return checkpoint


class TestTinyASREMACheckpointSelection(unittest.TestCase):
    def test_selects_ema_even_when_loader_removes_model_avg_from_return(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "with-ema.pt"
            torch.save({
                "model": {"weight": torch.tensor([1.0])},
                "model_avg": {"weight": torch.tensor([2.0])},
            }, path)
            live, averaged = StateHolder(), StateHolder()

            selected = _load_selected_checkpoint_model(
                path, live, averaged, fake_icefall_loader
            )

            self.assertIs(selected, averaged)
            self.assertEqual(float(selected.values["weight"].item()), 2.0)

    def test_model_only_checkpoint_falls_back_to_live_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model-only.pt"
            torch.save({"model": {"weight": torch.tensor([3.0])}}, path)
            live, averaged = StateHolder(), StateHolder()

            selected = _load_selected_checkpoint_model(
                path, live, averaged, fake_icefall_loader
            )

            self.assertIs(selected, live)
            self.assertEqual(float(selected.values["weight"].item()), 3.0)

    def test_rejects_incompatible_live_and_ema_tensor_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad-ema.pt"
            torch.save({
                "model": {"weight": torch.tensor([1.0])},
                "model_avg": {"other_weight": torch.tensor([2.0])},
            }, path)

            with self.assertRaisesRegex(RuntimeError, "keys do not match"):
                _load_selected_checkpoint_model(
                    path, StateHolder(), StateHolder(), fake_icefall_loader
                )


if __name__ == "__main__":
    unittest.main()
