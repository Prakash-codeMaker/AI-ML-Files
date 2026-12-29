import csv
import hashlib
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from stage_common_voice_v28 import (
    hmac_hex,
    opaque_speaker_key,
    safe_clip_path,
    select_rows,
    split_from_speaker_key,
    stage,
)

SECRET = b"test-secret-only-do-not-use-this-for-real-datasets"


def write_release(root: Path, locale: str, rows):
    release = root / locale
    clips = release / "clips"
    clips.mkdir(parents=True)
    for row in rows:
        (clips / row["path"]).write_bytes(("synthetic-audio:" + row["path"]).encode())
    with (release / "validated.tsv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["client_id", "path", "sentence"], delimiter="\t"
        )
        writer.writeheader()
        writer.writerows(rows)
    return release


def fake_ffmpeg(command, capture_output, text, check):
    source = Path(command[command.index("-i") + 1])
    destination = Path(command[-1])
    destination.parent.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(source.read_bytes()).digest()
    sample = (fingerprint * 1000)[:16_000 * 2]
    with wave.open(str(destination), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16_000)
        audio.writeframes(sample)
    return SimpleNamespace(returncode=0, stderr="")


class CommonVoiceStagerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_same_opaque_client_groups_across_languages(self):
        as_key = opaque_speaker_key("opaque-client-token-123", SECRET)
        bn_key = opaque_speaker_key("opaque-client-token-123", SECRET)
        self.assertEqual(as_key, bn_key)
        self.assertEqual(len(as_key), 64)
        self.assertNotIn("opaque-client-token-123", as_key)
        self.assertEqual(
            split_from_speaker_key(as_key, SECRET),
            split_from_speaker_key(bn_key, SECRET),
        )

    def test_split_is_stable_and_secret_dependent(self):
        speaker = opaque_speaker_key("opaque-client-a", SECRET)
        self.assertEqual(
            split_from_speaker_key(speaker, SECRET),
            split_from_speaker_key(speaker, SECRET),
        )
        other_secret = b"different-test-secret-never-use-for-production"
        other = opaque_speaker_key("opaque-client-a", other_secret)
        self.assertNotEqual(other, speaker)
        self.assertNotEqual(hmac_hex(SECRET, "test", "a"), hmac_hex(SECRET, "test", "b"))

    def test_safe_clip_path_rejects_parent_traversal(self):
        clips = self.root / "clips"
        clips.mkdir()
        with self.assertRaises(ValueError):
            safe_clip_path(clips, "../../etc/passwd")

    def test_safe_clip_path_rejects_symlink_escape(self):
        clips = self.root / "clips"
        clips.mkdir()
        outside = self.root / "outside.mp3"
        outside.write_bytes(b"x")
        link = clips / "escape.mp3"
        link.symlink_to(outside)
        with self.assertRaises(ValueError):
            safe_clip_path(clips, "escape.mp3")

    def test_deterministic_sampling_does_not_use_first_n_rows(self):
        rows = [
            {"client_id": "opaque-client-a", "path": f"{i:03}.mp3", "sentence": f"sentence {i}"}
            for i in range(20)
        ]
        first = select_rows(rows, locale="hi", secret=SECRET, max_clips=5, max_clips_per_speaker=0)
        second = select_rows(list(reversed(rows)), locale="hi", secret=SECRET, max_clips=5, max_clips_per_speaker=0)
        self.assertEqual([x["path"] for x in first], [x["path"] for x in second])
        self.assertEqual(len(first), 5)
        self.assertNotEqual({x["path"] for x in first}, {x["path"] for x in rows[:5]})

    def test_stage_requires_manual_terms_review(self):
        release = write_release(self.root, "as", [
            {"client_id": "opaque-a", "path": "a.mp3", "sentence": "অসমীয়া"},
        ])
        with self.assertRaisesRegex(ValueError, "terms"):
            stage([("as", release)], self.root / "out", secret=SECRET, terms_reviewed=False)

    def test_stage_merges_languages_and_never_writes_raw_client_ids(self):
        as_release = write_release(self.root, "as", [
            {"client_id": "opaque-shared-client", "path": "as_1.mp3", "sentence": "অসমীয়া বাক্য"},
            {"client_id": "opaque-as-only", "path": "as_2.mp3", "sentence": "আৰু এটা বাক্য"},
        ])
        bn_release = write_release(self.root, "bn", [
            {"client_id": "opaque-shared-client", "path": "bn_1.mp3", "sentence": "বাংলা বাক্য"},
            {"client_id": "opaque-bn-only", "path": "bn_2.mp3", "sentence": "আরেকটি বাক্য"},
        ])
        output = self.root / "out"
        with patch("shutil.which", return_value="/usr/bin/ffmpeg"), patch(
            "subprocess.run", side_effect=fake_ffmpeg
        ):
            report = stage(
                [("as", as_release), ("bn", bn_release)],
                output,
                secret=SECRET,
                terms_reviewed=True,
            )
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(sum(report["rows_by_split"].values()), 4)
        records = []
        for split in ("train", "dev", "test"):
            path = output / "manifests" / f"{split}.jsonl"
            self.assertTrue(path.is_file())
            for line in path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                records.append(record)
                self.assertNotIn("client_id", record)
                self.assertNotIn("source_row_id", record)
                self.assertNotIn("source_clip_path", record)
                self.assertEqual(record["license"], "CC0-1.0")
                self.assertEqual(
                    record["license_status"],
                    "operator_reviewed_cc0_and_dataset_restrictions",
                )
                self.assertEqual(len(record["speaker_key_hmac_sha256"]), 64)
                audio_path = output / record["audio"]
                self.assertTrue(audio_path.is_file())
                with wave.open(str(audio_path), "rb") as wav:
                    self.assertEqual(wav.getframerate(), 16_000)
                    self.assertEqual(wav.getnchannels(), 1)
                    self.assertEqual(wav.getsampwidth(), 2)
        shared_key = opaque_speaker_key("opaque-shared-client", SECRET)
        shared = [r for r in records if r["speaker_key_hmac_sha256"] == shared_key]
        self.assertEqual({r["language"] for r in shared}, {"as", "bn"})
        self.assertEqual(len({r["split"] for r in shared}), 1)
        self.assertFalse(report["raw_client_ids_written"])
        serialized = "\n".join(json.dumps(r) for r in records)
        self.assertNotIn("opaque-shared-client", serialized)
        self.assertNotIn("as_1.mp3", serialized)
        self.assertEqual(
            report["speaker_intersections"],
            {"train_dev": 0, "train_test": 0, "dev_test": 0},
        )


if __name__ == "__main__":
    unittest.main()
