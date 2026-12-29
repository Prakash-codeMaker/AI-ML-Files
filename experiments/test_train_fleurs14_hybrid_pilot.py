import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from fleurs14_manifest_contract import DATASET_ID, DATASET_LICENSE, DATASET_REVISION, FLEURS14_CONFIGS
from train_fleurs14_hybrid_pilot import sha256_file, validate_pilot_manifests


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
    def test_checkpoint_hash_helper_reads_large_files_in_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "large-checkpoint.bin"
            payload = b"SOVEREIGN" * (1024 * 1024)
            path.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()
            self.assertEqual(sha256_file(path), expected)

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

    def test_recomputes_audio_hash_and_rejects_paths_outside_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            train, dev = self._dirs(base)
            audio_root = base / "audio"
            for split, manifest_dir in (("train", train), ("validation", dev)):
                for manifest_path in manifest_dir.glob("*.jsonl"):
                    row = json.loads(manifest_path.read_text(encoding="utf-8"))
                    audio_path = audio_root / split / f"{row['lang']}.wav"
                    audio_path.parent.mkdir(parents=True, exist_ok=True)
                    payload = f"{split}-{row['lang']}".encode("utf-8")
                    audio_path.write_bytes(payload)
                    row["audio_filepath"] = str(audio_path)
                    row["audio_sha256"] = hashlib.sha256(payload).hexdigest()
                    manifest_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            report = validate_pilot_manifests(
                train, dev, require_audio=True, audio_root=audio_root
            )
            self.assertEqual(report["train_examples"], 14)
            self.assertEqual(report["validation_examples"], 14)

            first = train / "as.jsonl"
            row = json.loads(first.read_text(encoding="utf-8"))
            row["audio_sha256"] = "0" * 64
            first.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Audio SHA-256 mismatch"):
                validate_pilot_manifests(
                    train, dev, require_audio=True, audio_root=audio_root
                )

    def test_rejects_audio_outside_staged_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            train, dev = self._dirs(base)
            outside = base / "outside.wav"
            outside.write_bytes(b"payload")
            first = train / "as.jsonl"
            row = json.loads(first.read_text(encoding="utf-8"))
            row["audio_filepath"] = str(outside)
            row["audio_sha256"] = hashlib.sha256(b"payload").hexdigest()
            first.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Audio path escapes staged audio root"):
                validate_pilot_manifests(
                    train, dev, require_audio=True, audio_root=base / "audio"
                )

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
