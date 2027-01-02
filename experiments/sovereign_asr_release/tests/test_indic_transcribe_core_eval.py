from __future__ import annotations

import csv
import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "indic_transcribe_core_eval.py"
SPEC = importlib.util.spec_from_file_location("indic_transcribe_core_eval", SCRIPT)
assert SPEC and SPEC.loader
core = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(core)


class CoreEvaluatorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.manifest = self.root / "manifest.csv"
        self.predictions = self.root / "predictions.csv"
        self.audio_dir = self.root / "audio"
        self.audio_dir.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write_manifest(self) -> list[dict[str, str]]:
        fields = list(core.MANIFEST_REQUIRED)
        rows = []
        for language in core.LANGUAGES:
            audio = self.audio_dir / f"{language}.wav"
            audio.write_bytes(f"fake-audio-{language}".encode())
            rows.append({
                "sample_id": f"fleurs-{language}-1",
                "language": language,
                "split": "test",
                "speaker_id": "unknown",
                "reference": "reference text",
                "audio_path": str(audio),
                "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
                "source": "google/fleurs",
                "dataset_version": "test-revision",
                "license": "CC-BY-4.0",
            })
        with self.manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return rows

    def test_manifest_hashes_and_language_counts(self) -> None:
        self.write_manifest()
        rows = core.read_and_validate_manifest(self.manifest, "test", 1)
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["language"] for row in rows}, set(core.LANGUAGES))

    def test_audio_hash_mismatch_is_rejected(self) -> None:
        rows = self.write_manifest()
        rows[0]["audio_sha256"] = "0" * 64
        with self.manifest.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(core.MANIFEST_REQUIRED))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            core.read_and_validate_manifest(self.manifest, "test", 1)

    def test_append_prediction_and_resume_detection(self) -> None:
        self.write_manifest()
        core.append_prediction(self.predictions, "fleurs-as-1", "hello")
        completed = core.read_completed_predictions(self.predictions)
        self.assertIn((core.PREDICTION_MODEL_KEY, "fleurs-as-1"), completed)

    def test_duplicate_prediction_is_rejected(self) -> None:
        self.write_manifest()
        core.append_prediction(self.predictions, "fleurs-as-1", "hello")
        core.append_prediction(self.predictions, "fleurs-as-1", "hello again")
        with self.assertRaisesRegex(ValueError, "Duplicate prediction"):
            core.read_completed_predictions(self.predictions)


if __name__ == "__main__":
    unittest.main()
