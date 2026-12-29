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
            for name, payload in (
                ("tokenizers/as/tokenizer.model", b"assamese-tokenizer"),
                ("tokenizers/hi/tokenizer.model", b"hindi-tokenizer"),
            ):
                asset_info = tarfile.TarInfo(name)
                asset_info.size = len(payload)
                archive.addfile(asset_info, io.BytesIO(payload))
        return path

    def test_extracts_metadata_without_loading_weights(self):
        config = {"model": {
            "encoder": {"_target_": "nemo.ConformerEncoder", "n_layers": 24, "d_model": 1024},
            "decoder": {"_target_": "nemo.RNNTDecoder", "multisoftmax": True},
            "joint": {"_target_": "nemo.RNNTJoint", "multilingual": True, "language_keys": ["as", "bn", "hi", "or"]},
            "aux_ctc": {"ctc_loss_weight": 0.3, "decoder": {"_target_": "nemo.ConvASRDecoder", "multisoftmax": True}},
            "tokenizer": {"type": "multilingual", "langs": {
                "as": {"type": "bpe", "dir": "/tmp/tokenizers/as_256"},
                "hi": {"type": "bpe", "dir": "/tmp/tokenizers/hi_256"},
            }},
            "preprocessor": {"_target_": "nemo.AudioToMelSpectrogramPreprocessor", "sample_rate": 16000, "features": 80, "n_fft": 512, "normalize": "per_feature"},
            "labels": ["a", "b", "c"],
            "optim": {"name": "adamw"},
        }}
        with tempfile.TemporaryDirectory() as tmp:
            report = inspect_checkpoint(self._archive(Path(tmp), config))
        self.assertEqual(report["encoder"]["layers"], 24)
        self.assertEqual(report["encoder"]["dimension"], 1024)
        self.assertTrue(report["decoder"]["multisoftmax"])
        self.assertEqual(report["joint"]["language_keys"], ["as", "bn", "hi", "or"])
        self.assertEqual(report["aux_ctc"]["loss_weight"], 0.3)
        self.assertTrue(report["aux_ctc"]["multisoftmax"])
        self.assertEqual(report["tokenizer"]["type"], "multilingual")
        self.assertEqual(report["tokenizer"]["languages"], ["as", "hi"])
        self.assertEqual(report["tokenizer"]["language_tokenizers"]["as"]["asset_dir_name"], "as_256")
        self.assertEqual(report["preprocessor"]["sample_rate"], 16000)
        self.assertEqual(report["preprocessor"]["features"], 80)
        self.assertEqual(report["aux_ctc"]["vocabulary_count"], 3)
        self.assertEqual(report["optimizer"]["name"], "adamw")
        self.assertIsNone(report["model_name"])
        asset_names = {item["name"] for item in report["archive_assets"]}
        self.assertIn("tokenizers/as/tokenizer.model", asset_names)
        self.assertIn("tokenizers/hi/tokenizer.model", asset_names)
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
