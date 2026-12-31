#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from pack_sravaani_nemo_data import BundleError, pack_bundle  # noqa: E402


def write_wav(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16000)
        frames = bytearray(b"\x00\x00" * 16000)
        marker = int(hashlib.sha256(path.name.encode()).hexdigest()[:4], 16)
        frames[:2] = marker.to_bytes(2, byteorder="little", signed=False)
        output.writeframes(bytes(frames))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_manifests(root: Path, overlap_speaker: bool = False, test_split: bool = False):
    audio_root = root / "audio"
    train = []
    validation = []
    for language in ("as", "bn", "hi", "or"):
        train_audio = audio_root / f"{language}-train.wav"
        validation_audio = audio_root / f"{language}-validation.wav"
        train_hash = write_wav(train_audio)
        validation_hash = write_wav(validation_audio)
        speaker_train = hashlib.sha256(f"{language}-train-speaker".encode()).hexdigest()
        speaker_validation = speaker_train if overlap_speaker else hashlib.sha256(
            f"{language}-validation-speaker".encode()
        ).hexdigest()
        train.append({
            "audio_path": train_audio.name,
            "audio_sha256": train_hash,
            "speaker_hmac": speaker_train,
            "language": language,
            "split": "train",
            "text": "gold transcript",
            "duration_seconds": 1.0,
            "dataset_id": "synthetic/unit-test",
            "dataset_revision": "archive-v1",
            "license": "CC-BY-4.0",
            "license_source": "https://example.invalid/license",
            "label_type": "gold",
        })
        validation.append({
            "audio_path": validation_audio.name,
            "audio_sha256": validation_hash,
            "speaker_hmac": speaker_validation,
            "language": language,
            "split": "test" if test_split else "validation",
            "text": "gold transcript",
            "duration_seconds": 1.0,
            "dataset_id": "synthetic/unit-test",
            "dataset_revision": "archive-v1",
            "license": "CC-BY-4.0",
            "license_source": "https://example.invalid/license",
            "label_type": "gold",
        })
    train_path = root / "train.jsonl"
    validation_path = root / "validation.jsonl"
    train_path.write_text("\n".join(json.dumps(row) for row in train) + "\n", encoding="utf-8")
    validation_path.write_text("\n".join(json.dumps(row) for row in validation) + "\n", encoding="utf-8")
    return train_path, validation_path, audio_root


class TestSraVaaniNemoPacker(unittest.TestCase):
    def test_gold_only_speaker_disjoint_bundle_is_created(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, audio = make_manifests(root)
            output = root / "nemo-data"
            summary = pack_bundle(train, validation, audio, output)
            self.assertEqual(summary["train"]["examples"], 4)
            self.assertEqual(summary["validation"]["examples"], 4)
            self.assertFalse(summary["privacy"]["train_validation_speaker_overlap"])
            self.assertTrue((output / "train" / "shard_0000.tar").is_file())
            self.assertTrue((output / "validation" / "shard_0000.json").is_file())
            self.assertNotIn("gold transcript", (output / "summary.json").read_text(encoding="utf-8"))

    def test_speaker_overlap_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, audio = make_manifests(root, overlap_speaker=True)
            with self.assertRaises(BundleError):
                pack_bundle(train, validation, audio, root / "nemo-data")

    def test_test_split_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, audio = make_manifests(root, test_split=True)
            with self.assertRaises(BundleError):
                pack_bundle(train, validation, audio, root / "nemo-data")

    def test_pseudo_labels_are_refused_for_first_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, audio = make_manifests(root)
            rows = [json.loads(line) for line in train.read_text(encoding="utf-8").splitlines()]
            rows[0]["label_type"] = "pseudo"
            train.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
            with self.assertRaises(BundleError):
                pack_bundle(train, validation, audio, root / "nemo-data")


if __name__ == "__main__":
    unittest.main()
