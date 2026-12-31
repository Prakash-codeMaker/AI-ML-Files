import csv
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "sovereign_speech_lab"))

import build_common_voice19_exposure_ledger as builder
from stage_common_voice_v28 import hmac_hex, load_historical_exposure_ledger

SECRET = b"test-only-secret-never-use-for-real-common-voice-data-123"


class ExposureLedgerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_selection_is_deterministic_and_caps_two_clips_per_speaker(self):
        rows = []
        for speaker in range(35):
            for clip in range(3):
                rows.append({
                    "client_id": f"speaker-{speaker}",
                    "path": f"{speaker}-{clip}.mp3",
                    "sentence": "test only",
                })
        a = builder.select_balanced_rows(rows, "assamese")
        b = builder.select_balanced_rows(list(reversed(rows)), "assamese")
        self.assertEqual([x["_filename"] for x in a], [x["_filename"] for x in b])
        self.assertEqual(len({x["_speaker_id"] for x in a}), 35)
        self.assertEqual(len(a), 70)
        self.assertLessEqual(max(sum(x["_speaker_id"] == s for x in a) for s in {x["_speaker_id"] for x in a}), 2)

    def test_builds_hash_only_ledger_from_selected_test_tar_members(self):
        transcript = self.root / "test.tsv"
        audio_tar = self.root / "as_test_0.tar"
        rows = [
            {"client_id": f"speaker-{i}", "path": f"{i}.mp3", "sentence": f"private text {i}"}
            for i in range(30)
        ]
        with transcript.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["client_id", "path", "sentence"], delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        import io
        with tarfile.open(audio_tar, "w") as archive:
            for i in range(30):
                payload = f"audio-payload-{i}".encode()
                info = tarfile.TarInfo(name=f"clips/{i}.mp3")
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))

        def fake_download_fn(*, filename, **kwargs):
            return transcript if filename.endswith("test.tsv") else audio_tar

        output = self.root / "private" / "ledger.json"
        result = builder.build_ledger(
            SECRET,
            output,
            download_fn=fake_download_fn,
            languages={"as": "assamese"},
            expected_sample_counts={"as": (30, 30)},
        )
        self.assertEqual(result["selected_clip_count"], 30)
        ledger_text = output.read_text(encoding="utf-8")
        for i in range(30):
            self.assertNotIn(f"private text {i}", ledger_text)
            self.assertNotIn(f"speaker-{i}", ledger_text)
            self.assertNotIn(f"{i}.mp3", ledger_text)
        document = json.loads(ledger_text)
        self.assertEqual(document["split"], "test")
        self.assertFalse(document["audio_written"])
        self.assertEqual(len(document["selected_clip_sha256"]), 30)
        self.assertEqual(document["selected_clip_row_count"], 30)
        self.assertEqual(document["selected_unique_audio_hash_count"], 30)
        self.assertEqual(len(document["excluded_speaker_key_hmac_sha256"]), 30)
        validated = load_historical_exposure_ledger(output, SECRET)
        self.assertEqual(validated["selected_clip_row_count"], 30)
        self.assertEqual(validated["selected_unique_audio_hash_count"], 30)
        self.assertEqual(validated["excluded_speaker_count"], 30)

    def test_ledger_rejects_wrong_hmac_key(self):
        ledger = {
            "schema_version": "1.0",
            "ledger_type": "sovereign_historical_exposure_exclusion",
            "dataset_id": builder.DATASET_ID,
            "revision": builder.DATASET_REVISION,
            "split": "test",
            "selected_clip_sha256": ["a" * 64],
            "excluded_speaker_key_hmac_sha256": ["b" * 64],
            "hmac_key_check": hmac_hex(SECRET, "ledger-key-check", "sovereign-cv19-exposure-v1"),
        }
        path = self.root / "ledger.json"
        path.write_text(json.dumps(ledger), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different speaker HMAC key"):
            load_historical_exposure_ledger(path, b"another-test-secret-that-is-at-least-32-bytes")


if __name__ == "__main__":
    unittest.main(verbosity=2)
