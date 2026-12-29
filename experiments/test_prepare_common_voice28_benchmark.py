import json
import tempfile
import unittest
from pathlib import Path

from prepare_common_voice28_benchmark import convert


class CommonVoiceBenchmarkPreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "staged"
        (self.root / "manifests").mkdir(parents=True)
        (self.root / "staging_report.json").write_text(json.dumps({
            "status": "PASS",
            "dataset_version": "cv-corpus-28.0-2026-12-04",
            "operator_confirmed_current_mcd_terms_and_restrictions": True,
        }), encoding="utf-8")
        self.train, self.dev = [], []
        for locale in ("as", "bn", "hi", "or"):
            for split, target in (("train", self.train), ("dev", self.dev)):
                target.append({
                    "split": split,
                    "terms_reviewed_by_operator": True,
                    "license": "CC0-1.0",
                    "license_status": "operator_reviewed_cc0_and_dataset_restrictions",
                    "language": locale,
                    "audio": f"audio/{locale}/{split}.wav",
                    "audio_sha256": (locale + split).encode().hex().ljust(64, "0")[:64],
                    "speaker_key_hmac_sha256": (locale + split + "speaker").encode().hex().ljust(64, "0")[:64],
                    "text": "verified sample text",
                    "dataset_release_id": "release-" + locale,
                    "dataset_version": "cv-corpus-28.0-2026-12-04",
                    "license_source": "https://example.invalid/" + locale,
                })
        (self.root / "manifests" / "train.jsonl").write_text(
            "\n".join(json.dumps(x) for x in self.train) + "\n", encoding="utf-8")
        (self.root / "manifests" / "dev.jsonl").write_text(
            "\n".join(json.dumps(x) for x in self.dev) + "\n", encoding="utf-8")
        # A deliberately invalid TEST file proves the converter does not open it.
        (self.root / "manifests" / "test.jsonl").write_text("not valid json\n", encoding="utf-8")

    def test_converts_dev_and_train_speaker_denylist_without_reading_test(self):
        output = Path(self.temp.name) / "benchmark"
        result = convert(self.root, output)
        self.assertFalse(result["test_manifest_opened"])
        self.assertEqual(result["dev_rows"], 4)
        self.assertEqual(result["train_speaker_clusters"], 4)
        dev = [json.loads(x) for x in (output / "dev.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual({x["language"] for x in dev}, {"assamese", "bengali", "hindi", "odia"})
        self.assertTrue(all(x["split"] == "dev" for x in dev))
        speakers = [json.loads(x) for x in (output / "train_speakers.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertTrue(all(x["split"] == "train" for x in speakers))
        self.assertTrue(all("client_id" not in x for x in dev + speakers))

    def test_refuses_missing_operator_terms_attestation(self):
        report = json.loads((self.root / "staging_report.json").read_text(encoding="utf-8"))
        report["operator_confirmed_current_mcd_terms_and_restrictions"] = False
        (self.root / "staging_report.json").write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "terms confirmation"):
            convert(self.root, Path(self.temp.name) / "out")

    def test_refuses_mixed_language_or_unreviewed_license(self):
        bad = [dict(x) for x in self.dev]
        bad[0]["license_status"] = "not_reviewed"
        (self.root / "manifests" / "dev.jsonl").write_text(
            "\n".join(json.dumps(x) for x in bad) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "licence review status"):
            convert(self.root, Path(self.temp.name) / "out")

    def test_refuses_train_dev_speaker_leakage(self):
        bad_train = [dict(x) for x in self.train]
        bad_dev = [dict(x) for x in self.dev]
        bad_dev[0]["speaker_key_hmac_sha256"] = bad_train[0]["speaker_key_hmac_sha256"]
        (self.root / "manifests" / "dev.jsonl").write_text(
            "\n".join(json.dumps(x) for x in bad_dev) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "TRAIN/DEV speaker overlap"):
            convert(self.root, Path(self.temp.name) / "out")


if __name__ == "__main__":
    unittest.main(verbosity=2)
