import json
import tempfile
import unittest
from pathlib import Path

from fleurs14_manifest_contract import DATASET_ID, DATASET_LICENSE, DATASET_REVISION, FLEURS14_CONFIGS
from train_fleurs14_hybrid_pilot import validate_pilot_manifests


def write_manifest(root: Path, split: str, lang: str, digest: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    row = {
        "audio_filepath": "/tmp/synthetic.wav",
        "duration": 1.0,
        "text": "synthetic transcript",
        "lang": lang,
        "id": f"{split}-{lang}",
        "audio_sha256": digest,
        "dataset": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "source_split": split,
        "license": DATASET_LICENSE,
    }
    (root / f"{lang}.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")


class Fleurs14TrainingPreflightTests(unittest.TestCase):
    def _dirs(self, base: Path, same_hash: bool = False):
        train = base / "train"
        dev = base / "validation"
        for i, lang in enumerate(FLEURS14_CONFIGS.values()):
            write_manifest(train, "train", lang, f"{i + 1:064x}")
            digest = f"{i + 1:064x}" if same_hash else f"{i + 101:064x}"
            write_manifest(dev, "validation", lang, digest)
        return train, dev

    def test_accepts_all_fourteen_language_train_and_dev_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev = self._dirs(Path(tmp))
            report = validate_pilot_manifests(train, dev, require_audio=False)
        self.assertEqual(len(report["languages"]), 14)
        self.assertEqual(report["train_examples"], 14)
        self.assertEqual(report["validation_examples"], 14)
        self.assertFalse(report["test_split_accessed"])

    def test_rejects_train_dev_audio_hash_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev = self._dirs(Path(tmp), same_hash=True)
            with self.assertRaisesRegex(ValueError, "Audio leakage"):
                validate_pilot_manifests(train, dev, require_audio=False)

    def test_rejects_wrong_source_split_and_missing_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev = self._dirs(Path(tmp))
            p = train / "as.jsonl"
            row = json.loads(p.read_text())
            row["source_split"] = "test"
            p.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "Split leakage"):
                validate_pilot_manifests(train, dev, require_audio=False)

        with tempfile.TemporaryDirectory() as tmp:
            train, dev = self._dirs(Path(tmp))
            (train / "as.jsonl").unlink()
            with self.assertRaises(FileNotFoundError):
                validate_pilot_manifests(train, dev, require_audio=False)


if __name__ == "__main__":
    unittest.main()
