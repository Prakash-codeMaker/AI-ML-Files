import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from fleurs14_manifest_contract import DATASET_ID, DATASET_LICENSE, DATASET_REVISION, FLEURS14_CONFIGS
from train_fleurs14_hybrid_pilot import sha256_file, validate_pilot_manifests

EXPECTED_LEDGER_LANGS = ("as", "bn", "hi", "or")


def write_ledger(path: Path) -> str:
    document = {
        "schema_version": "1.0",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "validation_exposed_audio_hashes_by_language": {
            lang: [hashlib.sha256(f"validation-{lang}".encode()).hexdigest()]
            for lang in EXPECTED_LEDGER_LANGS
        },
        "publisher_test_exposed_audio_sha256_by_language": {
            lang: [hashlib.sha256(f"test-{lang}".encode()).hexdigest()]
            for lang in EXPECTED_LEDGER_LANGS
        },
        "validation_exposed_audio_hashes_global": [
            hashlib.sha256(f"validation-{lang}".encode()).hexdigest()
            for lang in EXPECTED_LEDGER_LANGS
        ],
        "publisher_test_exposed_audio_sha256_global": [
            hashlib.sha256(f"test-{lang}".encode()).hexdigest()
            for lang in EXPECTED_LEDGER_LANGS
        ],
    }
    path.write_text(json.dumps(document, sort_keys=True) + "\n", encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(
    root: Path,
    split: str,
    lang: str,
    digest: str,
    ledger_digest: str,
    *,
    source_digest: str | None = None,
    waveform_digest: str | None = None,
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    row = {
        "audio_filepath": "/tmp/synthetic.wav",
        "duration": 1.0,
        "text": "synthetic transcript",
        "lang": lang,
        "id": f"{split}-{lang}",
        "audio_sha256": digest,
        "source_audio_sha256": source_digest or hashlib.sha256(f"source-{split}-{lang}".encode()).hexdigest(),
        "source_audio_hash_kind": "source_file_bytes",
        "source_waveform_sha256": waveform_digest or hashlib.sha256(f"wave-{split}-{lang}".encode()).hexdigest(),
        "exclusion_ledger_sha256": ledger_digest,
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

    def _dirs(self, base: Path, same_wav_hash: bool = False):
        train = base / "train"
        dev = base / "validation"
        ledger_path = base / "exclusion-ledger.json"
        ledger_digest = write_ledger(ledger_path)
        for i, lang in enumerate(FLEURS14_CONFIGS.values()):
            train_digest = f"{i + 1:064x}"
            dev_digest = train_digest if same_wav_hash else f"{i + 101:064x}"
            write_manifest(train, "train", lang, train_digest, ledger_digest)
            write_manifest(dev, "validation", lang, dev_digest, ledger_digest)
        return train, dev, ledger_path

    def _validate(self, train: Path, dev: Path, ledger: Path, **kwargs):
        return validate_pilot_manifests(
            train, dev, require_audio=kwargs.get("require_audio", False),
            audio_root=kwargs.get("audio_root"), exclusion_ledger_path=ledger
        )

    def test_accepts_all_fourteen_language_train_and_dev_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp))
            report = self._validate(train, dev, ledger)
        self.assertEqual(len(report["languages"]), 14)
        self.assertEqual(report["train_examples"], 14)
        self.assertEqual(report["validation_examples"], 14)
        self.assertFalse(report["test_split_accessed"])
        self.assertEqual(report["train_validation_audio_hash_overlap"], 0)
        self.assertEqual(report["train_validation_source_hash_overlap"], 0)
        self.assertEqual(report["train_validation_waveform_hash_overlap"], 0)
        self.assertTrue(report["exclusion_ledger_file_verified"])

    def test_rejects_missing_source_hash_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp))
            row = json.loads((train / "as.jsonl").read_text())
            del row["source_audio_hash_kind"]
            (train / "as.jsonl").write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "source-audio hash provenance"):
                self._validate(train, dev, ledger)

    def test_normalized_waveform_fallback_must_match_waveform_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp))
            row = json.loads((train / "as.jsonl").read_text())
            row["source_audio_hash_kind"] = "normalized_16khz_waveform"
            row["source_audio_sha256"] = "f" * 64
            (train / "as.jsonl").write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "fallback hash must match source_waveform"):
                self._validate(train, dev, ledger)

    def test_rejects_staged_wav_hash_overlap_between_train_and_dev(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp), same_wav_hash=True)
            with self.assertRaisesRegex(ValueError, "Audio leakage"):
                self._validate(train, dev, ledger)

    def test_rejects_source_file_hash_overlap_when_staged_wav_differs(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp))
            train_row = json.loads((train / "as.jsonl").read_text())
            dev_row = json.loads((dev / "as.jsonl").read_text())
            dev_row["source_audio_sha256"] = train_row["source_audio_sha256"]
            (dev / "as.jsonl").write_text(json.dumps(dev_row) + "\n")
            with self.assertRaisesRegex(ValueError, "Audio leakage"):
                self._validate(train, dev, ledger)

    def test_rejects_waveform_hash_overlap_when_other_hashes_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp))
            train_row = json.loads((train / "as.jsonl").read_text())
            dev_row = json.loads((dev / "as.jsonl").read_text())
            dev_row["source_waveform_sha256"] = train_row["source_waveform_sha256"]
            (dev / "as.jsonl").write_text(json.dumps(dev_row) + "\n")
            with self.assertRaisesRegex(ValueError, "Audio leakage"):
                self._validate(train, dev, ledger)

    def test_rejects_historical_validation_hash_even_if_manifest_is_hand_edited(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp))
            row = json.loads((train / "as.jsonl").read_text())
            row["source_audio_sha256"] = hashlib.sha256(b"validation-as").hexdigest()
            (train / "as.jsonl").write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "historically exposed validation"):
                self._validate(train, dev, ledger)

    def test_rejects_publisher_test_hash_even_if_manifest_is_hand_edited(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp))
            row = json.loads((dev / "as.jsonl").read_text())
            row["source_waveform_sha256"] = hashlib.sha256(b"test-as").hexdigest()
            (dev / "as.jsonl").write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "historical publisher TEST exposure"):
                self._validate(train, dev, ledger)

    def test_rejects_different_exclusion_ledgers_between_train_and_dev(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp))
            for manifest_path in dev.glob("*.jsonl"):
                row = json.loads(manifest_path.read_text())
                row["exclusion_ledger_sha256"] = "a" * 64
                manifest_path.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "different exclusion ledgers"):
                self._validate(train, dev, ledger)

    def test_rejects_tampered_exclusion_ledger_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp))
            ledger.write_text(ledger.read_text() + " ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match the supplied ledger"):
                self._validate(train, dev, ledger)

    def test_requires_all_three_hash_representations(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp))
            row = json.loads((train / "as.jsonl").read_text())
            del row["source_waveform_sha256"]
            (train / "as.jsonl").write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "source_waveform SHA-256"):
                self._validate(train, dev, ledger)

    def test_recomputes_audio_hash_and_rejects_paths_outside_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            train, dev, ledger = self._dirs(base)
            audio_root = base / "audio"
            for split, manifest_dir in (("train", train), ("validation", dev)):
                for manifest_path in manifest_dir.glob("*.jsonl"):
                    row = json.loads(manifest_path.read_text(encoding="utf-8"))
                    audio_path = audio_root / split / f"{row['lang']}.wav"
                    audio_path.parent.mkdir(parents=True, exist_ok=True)
                    payload = f"SOVEREIGN_FRESH_FIXTURE_V2::{split}-{row['lang']}".encode()
                    audio_path.write_bytes(payload)
                    row["audio_filepath"] = str(audio_path)
                    row["audio_sha256"] = hashlib.sha256(payload).hexdigest()
                    manifest_path.write_text(json.dumps(row) + "\n", encoding="utf-8")

            report = self._validate(train, dev, ledger, require_audio=True, audio_root=audio_root)
            self.assertEqual(report["train_examples"], 14)
            self.assertEqual(report["validation_examples"], 14)

            first = train / "as.jsonl"
            row = json.loads(first.read_text(encoding="utf-8"))
            row["audio_sha256"] = "0" * 64
            first.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Audio SHA-256 mismatch"):
                self._validate(train, dev, ledger, require_audio=True, audio_root=audio_root)

    def test_rejects_audio_outside_staged_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            train, dev, ledger = self._dirs(base)
            outside = base / "outside.wav"
            outside.write_bytes(b"payload")
            first = train / "as.jsonl"
            row = json.loads(first.read_text(encoding="utf-8"))
            row["audio_filepath"] = str(outside)
            row["audio_sha256"] = hashlib.sha256(b"payload").hexdigest()
            first.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Audio path escapes staged audio root"):
                self._validate(train, dev, ledger, require_audio=True, audio_root=base / "audio")

    def test_rejects_wrong_source_split_and_missing_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp))
            p = train / "as.jsonl"
            row = json.loads(p.read_text())
            row["source_split"] = "test"
            p.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "Split leakage"):
                self._validate(train, dev, ledger)

        with tempfile.TemporaryDirectory() as tmp:
            train, dev, ledger = self._dirs(Path(tmp))
            (train / "as.jsonl").unlink()
            with self.assertRaises(FileNotFoundError):
                self._validate(train, dev, ledger)


    def test_training_records_matched_baseline_before_optimizer_updates(self):
        script_path = Path(__file__).with_name("train_fleurs14_hybrid_pilot.py")
        code = script_path.read_text(encoding="utf-8")
        self.assertIn("baseline_rows = trainer.validate(model, verbose=False)", code)
        self.assertIn('"baseline_val_wer": baseline_val_wer', code)
        self.assertIn('"best_minus_baseline_val_wer": (', code)
        self.assertLess(code.index("baseline_rows = trainer.validate"), code.index("trainer.fit(model)"))

    def test_kaggle_notebook_reinstalls_and_verifies_pyarrow_hotfix(self):
        for notebook_name in (
            "kaggle_free_gpu_fleurs14_600m_smoke.ipynb",
            "portable_gpu_fleurs14_600m_smoke.ipynb",
        ):
            notebook_path = Path(__file__).with_name(notebook_name)
            notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
            code = "\\n".join(
                "".join(cell.get("source", []))
                for cell in notebook.get("cells", [])
                if cell.get("cell_type") == "code"
            )
            reinstall = 'pip_install("pyarrow-hotfix==0.7", extra_args=["--no-deps", "--force-reinstall"])'
            self.assertIn(reinstall, code, notebook_name)
            self.assertIn("import pyarrow_hotfix", code, notebook_name)
            self.assertIn('importlib.metadata.version("pyarrow-hotfix") == "0.7"', code, notebook_name)
            self.assertIn('assert hasattr(pyarrow, "PyExtensionType")', code, notebook_name)
            self.assertLess(code.index(reinstall), code.index("version_check = r'''"), notebook_name)


if __name__ == "__main__":
    unittest.main()
