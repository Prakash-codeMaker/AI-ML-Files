import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_common_voice_tinyasr_bundle import prepare_bundle, CV_RELEASE, CV_DATASET_IDS, FLEURS_ID, FLEURS_REVISION


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def write_rows(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


class CommonVoiceTinyASRBundleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cv = self.root / "cv"
        self.fleurs = self.root / "fleurs"
        self.out = self.root / "out"
        for split in ("train", "dev"):
            rows = []
            for lang in ("as", "or"):
                row_count = 10 if split == "train" else 4
                speakers = [f"{lang}-{split}-speaker-{i}" for i in range(row_count)]
                for i, speaker_id in enumerate(speakers):
                    speaker = speaker_id.encode().hex().ljust(64, "a")[:64]
                    payload = f"{lang}-{split}-{i}".encode()
                    audio = self.cv / "audio" / lang / f"{split}-{i}.wav"
                    audio.parent.mkdir(parents=True, exist_ok=True)
                    audio.write_bytes(payload)
                    rows.append({
                        "audio_filepath": str(audio),
                        "duration": 1.0 + i / 10,
                        "lang": lang,
                        "audio_sha256": sha(audio),
                        "text": f"sample words {lang} {split} {i}",
                        "source_dataset_id": CV_DATASET_IDS[lang],
                        "source_release": CV_RELEASE,
                        "source_license": "CC0-1.0",
                        "source_split": "train",
                        "speaker_group_hmac": speaker,
                        "split": split,
                    })
            write_rows(self.cv / "manifests" / f"common_voice_28_{split}.jsonl", rows)
        write_json(self.cv / "extraction_report.json", {
            "release": CV_RELEASE,
            "license": "CC0-1.0",
            "raw_client_ids_or_demographics_persisted": False,
            "source_dev_or_test_read": False,
        })

        tiny = self.fleurs / "tinyasr"
        train_rows, dev_rows = [], []
        for split, target in (("train", train_rows), ("dev", dev_rows)):
            for i in range(3 if split == "train" else 2):
                payload = f"fleurs-bn-{split}-{i}".encode()
                audio = self.fleurs / "audio" / "bn" / f"{split}-{i}.wav"
                audio.parent.mkdir(parents=True, exist_ok=True)
                audio.write_bytes(payload)
                target.append({
                    "audio": f"../audio/bn/{split}-{i}.wav",
                    "text": f"বাংলা বাক্য {split} {i}",
                    "duration": 1.2,
                    "id": f"bn-{sha(audio)[:32]}",
                    "lang": "bn",
                    "samples": 19200,
                    "dataset_id": FLEURS_ID,
                    "dataset_revision": FLEURS_REVISION,
                    "license": "CC-BY-4.0",
                    "source_split": "train" if split == "train" else "validation",
                })
        write_rows(tiny / "train_bengali.jsonl", train_rows)
        write_rows(tiny / "dev_bengali.jsonl", dev_rows)
        write_json(self.fleurs / "bundle_summary.json", {
            "dataset": FLEURS_ID,
            "revision": FLEURS_REVISION,
            "license": "CC-BY-4.0",
            "publisher_test_split_accessed": False,
            "publisher_test_audio_or_text_materialized": False,
            "training_performed": False,
        })
        (tiny / "test_bengali.jsonl").write_text("not json\n", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def run_prepare(self):
        return prepare_bundle(
            common_voice_root=self.cv,
            fleurs_bundle=self.fleurs,
            output_dir=self.out,
            cv_train_per_language=8,
            cv_dev_per_language=2,
        )

    def test_builds_train_dev_only_bundle_and_applies_odia_2x_weight(self):
        summary = self.run_prepare()
        self.assertEqual(summary["examples_by_language"], {
            "as": {"train": 8, "dev": 2},
            "bn": {"train": 3, "dev": 2},
            "or": {"train": 8, "dev": 2},
        })
        self.assertEqual(summary["training_mix_relative_weights"], {"as": 1.0, "bn": 1.0, "or": 2.0})
        self.assertFalse(summary["common_voice_source_dev_test_read"])
        self.assertFalse(summary["fleurs_publisher_test_accessed"])
        expected_train = {"assamese": 8, "bengali": 3, "odia": 8}
        for name in ("assamese", "bengali", "odia"):
            train = (self.out / "tinyasr" / f"train_{name}.jsonl").read_text(encoding="utf-8").splitlines()
            dev = (self.out / "tinyasr" / f"dev_{name}.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(train), expected_train[name])
            self.assertEqual(len(dev), 2)
            self.assertTrue(all(json.loads(row)["text"].endswith('"') for row in train + dev))
            self.assertTrue(all(Path(self.out / "tinyasr" / json.loads(row)["audio"]).is_file() for row in train + dev))

    def test_rejects_common_voice_source_dev_or_test_rows(self):
        path = self.cv / "manifests" / "common_voice_28_train.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        rows[0]["source_split"] = "test"
        write_rows(path, rows)
        with self.assertRaisesRegex(ValueError, "source/internal split mismatch"):
            self.run_prepare()

    def test_rejects_internal_speaker_leakage(self):
        train_path = self.cv / "manifests" / "common_voice_28_train.jsonl"
        dev_path = self.cv / "manifests" / "common_voice_28_dev.jsonl"
        train = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
        dev = [json.loads(line) for line in dev_path.read_text(encoding="utf-8").splitlines()]
        dev[0]["speaker_group_hmac"] = train[0]["speaker_group_hmac"]
        write_rows(dev_path, dev)
        with self.assertRaisesRegex(ValueError, "speaker HMAC leakage"):
            self.run_prepare()

    def test_rejects_corrupted_audio(self):
        path = self.cv / "audio" / "as" / "train-0.wav"
        path.write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "audio SHA-256 mismatch"):
            self.run_prepare()

    def test_rejects_fleurs_publisher_test_access(self):
        write_json(self.fleurs / "bundle_summary.json", {
            "dataset": FLEURS_ID,
            "revision": FLEURS_REVISION,
            "license": "CC-BY-4.0",
            "publisher_test_split_accessed": True,
            "publisher_test_audio_or_text_materialized": False,
            "training_performed": False,
        })
        with self.assertRaisesRegex(ValueError, "publisher TEST"):
            self.run_prepare()

    def test_refuses_existing_output(self):
        self.out.mkdir()
        (self.out / "keep.txt").write_text("preserve", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "overwrite"):
            self.run_prepare()


    def test_manual_training_workflow_is_secret_gated_and_dispatch_only(self):
        workflow = (
            Path(__file__).resolve().parents[1]
            / ".github"
            / "workflows"
            / "sovereign-tinyasr-cv28-odia-micro-adaptation.yml"
        ).read_text(encoding="utf-8")
        event_block = workflow.split("permissions:", 1)[0]
        self.assertIn("on:\\n  workflow_dispatch:", event_block)
        self.assertNotIn("\\n  push:", event_block)
        self.assertNotIn("\\n  pull_request:", event_block)
        self.assertIn("MDC_API_KEY: ${{ secrets.MDC_API_KEY }}", workflow)
        self.assertIn(
            "COMMON_VOICE_SPEAKER_HMAC_SALT: ${{ secrets.COMMON_VOICE_SPEAKER_HMAC_SALT }}",
            workflow,
        )
        self.assertIn("default: false", workflow)
        self.assertIn("if: ${{ success() && inputs.upload_checkpoint }}", workflow)
        for allowed_updates in ('"8"', '"16"', '"32"'):
            self.assertIn(allowed_updates, workflow)


if __name__ == "__main__":
    unittest.main(verbosity=2)
