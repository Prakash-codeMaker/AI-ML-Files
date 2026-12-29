import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from export_teacher_reliability import build_reliability
from run_teacher_inference_manifest import (
    generate_predictions,
    resolve_audio,
    validate_manifest,
)


class TeacherInferenceManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.train_audio = self.root / "train.mp3"
        self.dev_audio = self.root / "dev.mp3"
        self.train_audio.write_bytes(b"unlabelled-train-audio")
        self.dev_audio.write_bytes(b"labelled-dev-audio")
        self.base = {
            "language": "Tamil", "license": "CC0-1.0",
            "license_source": "https://example.invalid/cv28",
            "dataset_id": "mozilla/cv28-ta", "dataset_revision": "cv-corpus-28.0-2026-12-04",
        }
        self.train = dict(self.base, audio_sha256=hashlib.sha256(self.train_audio.read_bytes()).hexdigest(),
                          audio_path="train.mp3", speaker_hmac="1"*64, split="train")
        self.dev = dict(self.base, audio_sha256=hashlib.sha256(self.dev_audio.read_bytes()).hexdigest(),
                        audio_path="dev.mp3", speaker_hmac="2"*64, split="dev", transcript="வணக்கம் உலகம்")

    def tearDown(self):
        self.tmp.cleanup()

    def test_validates_speaker_disjoint_train_and_labelled_dev(self):
        result = validate_manifest([self.train, self.dev])
        self.assertEqual(len(result["train"]), 1)
        self.assertEqual(len(result["dev"]), 1)
        self.assertEqual(result["train"][0]["language"], "Tamil")
        self.assertEqual(result["train"][0]["_normalized_language"], "tamil")

    def test_rejects_test_split_without_reading_it(self):
        test_row = dict(self.dev, split="test")
        with self.assertRaisesRegex(ValueError, "TEST rows are forbidden"):
            validate_manifest([self.train, test_row])

    def test_rejects_speaker_overlap(self):
        dev = dict(self.dev, speaker_hmac=self.train["speaker_hmac"])
        with self.assertRaisesRegex(ValueError, "speaker HMAC leakage"):
            validate_manifest([self.train, dev])

    def test_resolve_audio_checks_containment_and_hash(self):
        path = resolve_audio(self.root, "train.mp3", self.train["audio_sha256"])
        self.assertEqual(path, self.train_audio.resolve())
        with self.assertRaisesRegex(ValueError, "escapes --audio-root"):
            resolve_audio(self.root, "../outside.mp3", self.train["audio_sha256"])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            resolve_audio(self.root, "train.mp3", "f"*64)

    def test_writes_separate_train_and_dev_predictions_without_private_fields(self):
        output = self.root / "predictions"
        fake_model = object()
        with patch("run_teacher_inference_manifest.load_teacher",
                   return_value=(fake_model, "/models/fake", {"backend": "pravega", "decoder": "beam", "language": "tamil"}, "model-revision")) as loader, \
             patch("run_teacher_inference_manifest.read_audio", return_value=([0.0]*16000, 1.0, {})), \
             patch("run_teacher_inference_manifest.transcribe_one", return_value=("வணக்கம்", 0.1, None)):
            summary = generate_predictions([self.train, self.dev], self.root, output,
                                           ["pravega_beam", "pravega_greedy"], ["train", "dev"])
        train_path = output / "teacher_predictions_train.jsonl"
        dev_path = output / "teacher_predictions_dev.jsonl"
        train_rows = [json.loads(x) for x in train_path.read_text(encoding="utf-8").splitlines()]
        dev_rows = [json.loads(x) for x in dev_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(train_rows), 2)
        self.assertEqual(len(dev_rows), 2)
        self.assertEqual(train_rows[0]["split"], "train")
        self.assertEqual(dev_rows[0]["split"], "dev")
        for row in train_rows + dev_rows:
            self.assertTrue(set(row) == {"audio_sha256", "language", "split", "model",
                                         "hypothesis", "latency_seconds", "model_revision", "decoder"})
            self.assertNotIn("transcript", row)
            self.assertNotIn("speaker_hmac", row)
            self.assertNotIn("audio_path", row)
        self.assertFalse(summary["test_accessed"])
        self.assertTrue(all(row["language"] == "Tamil" for row in train_rows + dev_rows))
        reliability = build_reliability([self.train, self.dev], dev_rows, min_dev_clips=1)
        self.assertIn("Tamil", reliability["by_language"])
        self.assertEqual(set(reliability["by_language"]["Tamil"]), {"pravega_beam", "pravega_greedy"})
        self.assertEqual(loader.call_count, 2)

    def test_does_not_overwrite_prediction_files(self):
        output = self.root / "predictions"
        output.mkdir()
        (output / "teacher_predictions_train.jsonl").write_text("keep", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
            generate_predictions([self.train, self.dev], self.root, output,
                                 ["pravega_beam"], ["train", "dev"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
