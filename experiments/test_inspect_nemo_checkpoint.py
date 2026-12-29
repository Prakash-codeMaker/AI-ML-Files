import io
import tarfile
import tempfile
import unittest
from pathlib import Path
import yaml
from inspect_nemo_checkpoint import inspect_checkpoint

class InspectNemoCheckpointTests(unittest.TestCase):
    def _archive(self, root: Path, config: dict) -> Path:
        path = root / "synthetic.nemo"
        data = yaml.safe_dump(config).encode("utf-8")
        with tarfile.open(path, "w") as archive:
            info = tarfile.TarInfo("model_config.yaml")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
            weights = b"weights-placeholder"
            weight_info = tarfile.TarInfo("model_weights.ckpt")
            weight_info.size = len(weights)
            archive.addfile(weight_info, io.BytesIO(weights))
        return path

    def test_extracts_metadata_without_loading_weights(self):
        config = {"model": {
            "encoder": {"_target_": "nemo.ConformerEncoder", "n_layers": 24, "d_model": 1024},
            "decoder": {"_target_": "nemo.RNNTDecoder", "multisoftmax": True},
            "joint": {"_target_": "nemo.RNNTJoint", "multilingual": True, "language_keys": ["as", "bn", "hi", "or"]},
            "aux_ctc": {"ctc_loss_weight": 0.3, "decoder": {"_target_": "nemo.ConvASRDecoder"}},
            "tokenizer": {"type": "multilingual"},
        }}
        with tempfile.TemporaryDirectory() as tmp:
            report = inspect_checkpoint(self._archive(Path(tmp), config))
        self.assertEqual(report["encoder"]["layers"], 24)
        self.assertEqual(report["encoder"]["dimension"], 1024)
        self.assertTrue(report["decoder"]["multisoftmax"])
        self.assertEqual(report["joint"]["language_keys"], ["as", "bn", "hi", "or"])
        self.assertEqual(report["aux_ctc"]["loss_weight"], 0.3)
        self.assertEqual(len(report["checkpoint_sha256"]), 64)
        self.assertIn("no model weights loaded", report["inspection_scope"])

    def test_rejects_archive_without_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "no-weights.nemo"
            data = yaml.safe_dump({"model": {}}).encode("utf-8")
            with tarfile.open(path, "w") as archive:
                info = tarfile.TarInfo("model_config.yaml")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
            with self.assertRaisesRegex(ValueError, "no model weight"):
                inspect_checkpoint(path)

    def test_rejects_non_tar_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "not-a-checkpoint.nemo"
            path.write_bytes(b"not a tar file")
            with self.assertRaisesRegex(ValueError, "not a readable NeMo"):
                inspect_checkpoint(path)

if __name__ == "__main__":
    unittest.main()
