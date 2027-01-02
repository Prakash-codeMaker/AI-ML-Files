import tempfile
import unittest
from pathlib import Path
import importlib.util
import json
import wave
import hashlib

SCRIPT = Path(__file__).resolve().parents[1] / "sra_vaani_15_bhojpuri_eval.py"
spec = importlib.util.spec_from_file_location("sra_vaani_15_bhojpuri_eval", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class SraVaani15EvalTests(unittest.TestCase):
    def _make_wav(self, path: Path, seconds=1, rate=16000):
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            handle.writeframes(b"\x00\x00" * seconds * rate)

    def test_validates_test_manifest_and_speaker_disjoint_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "audio").mkdir()
            audio = root / "audio" / "sample.wav"
            self._make_wav(audio)
            digest = hashlib.sha256(audio.read_bytes()).hexdigest()
            row = {
                "id": "bhojpuri-" + digest[:20],
                "lang": "bho",
                "split": "test",
                "speaker_id": "speaker-test",
                "text": "हम ठीक बानी",
                "audio_filepath": "audio/sample.wav",
                "duration": 1.0,
            }
            manifest = root / "splits"
            manifest.mkdir()
            test_path = manifest / "test.jsonl"
            test_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            # Duplicate test speakers in train must be rejected.
            train_row = dict(row, id="train-row")
            (manifest / "train.jsonl").write_text(json.dumps(train_row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "speaker overlap"):
                mod.validate_rows(root, test_path)
            (manifest / "train.jsonl").unlink()
            rows, total = mod.validate_rows(root, test_path)
            self.assertEqual(len(rows), 1)
            self.assertAlmostEqual(total, 1.0)

    def test_rejects_wrong_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "audio").mkdir()
            audio = root / "audio" / "sample.wav"
            self._make_wav(audio)
            digest = hashlib.sha256(audio.read_bytes()).hexdigest()
            row = {
                "id": "bhojpuri-" + digest[:20],
                "lang": "hi",
                "split": "test",
                "speaker_id": "speaker-test",
                "text": "नमस्ते",
                "audio_filepath": "audio/sample.wav",
                "duration": 1.0,
            }
            manifest = root / "splits"
            manifest.mkdir()
            test_path = manifest / "test.jsonl"
            test_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unexpected language"):
                mod.validate_rows(root, test_path)

    def test_rejects_unsafe_audio_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "audio").mkdir()
            outside = root.parent / "outside.wav"
            self._make_wav(outside)
            digest = hashlib.sha256(outside.read_bytes()).hexdigest()
            row = {
                "id": "bhojpuri-" + digest[:20],
                "lang": "bho",
                "split": "test",
                "speaker_id": "speaker-test",
                "text": "हम ठीक बानी",
                "audio_filepath": "../outside.wav",
                "duration": 1.0,
            }
            manifest = root / "splits"
            manifest.mkdir()
            test_path = manifest / "test.jsonl"
            test_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsafe WAV"):
                mod.validate_rows(root, test_path)


if __name__ == "__main__":
    unittest.main()
