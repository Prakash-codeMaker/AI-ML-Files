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
    def _make_wav(self, path: Path, seconds=1, rate=16000, amplitude=0):
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(rate)
            sample = int(amplitude).to_bytes(2, "little", signed=True)
            handle.writeframes(sample * seconds * rate)

    def _write_manifest(self, root: Path, languages=("bho", "bho")):
        (root / "audio").mkdir(exist_ok=True)
        manifest = root / "splits"
        manifest.mkdir(exist_ok=True)
        rows=[]
        for i, language in enumerate(languages):
            audio = root / "audio" / f"sample{i}.wav"
            seconds = i + 1
            self._make_wav(audio, seconds=seconds, amplitude=i)
            digest = hashlib.sha256(audio.read_bytes()).hexdigest()
            rows.append({
                "id": "bhojpuri-" + digest[:20],
                "lang": language,
                "split": "test",
                "speaker_id": f"speaker-{i}",
                "text": "हम ठीक बानी",
                "audio_filepath": f"audio/sample{i}.wav",
                "duration": float(seconds),
            })
        test_path = manifest / "test.jsonl"
        test_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return manifest, test_path, rows

    def test_validates_test_manifest_and_speaker_disjoint_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, test_path, rows = self._write_manifest(root)
            (manifest / "train.jsonl").write_text(json.dumps(dict(rows[0], id="train-row")) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "speaker overlap"):
                mod.validate_rows(root, test_path)
            (manifest / "train.jsonl").unlink()
            validated, total = mod.validate_rows(root, test_path)
            self.assertEqual(len(validated), 2)
            self.assertAlmostEqual(total, 3.0)

    def test_rejects_wrong_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, test_path, _ = self._write_manifest(root, languages=("hi", "hi"))
            with self.assertRaisesRegex(ValueError, "unexpected language"):
                mod.validate_rows(root, test_path)

    def test_rejects_unsafe_audio_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, test_path, rows = self._write_manifest(root)
            row = dict(rows[0], audio_filepath="../outside.wav")
            outside = root.parent / "outside.wav"
            self._make_wav(outside, seconds=1, amplitude=10)
            digest = hashlib.sha256(outside.read_bytes()).hexdigest()
            row["id"] = "bhojpuri-" + digest[:20]
            rows[0] = row
            test_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsafe WAV"):
                mod.validate_rows(root, test_path)


if __name__ == "__main__":
    unittest.main()
