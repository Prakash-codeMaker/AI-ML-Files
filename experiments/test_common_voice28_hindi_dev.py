import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from run_common_voice28_hindi_dev import (
    DATASET_ID,
    DATASET_REVISION,
    DATASET_LICENSE,
    decode_mp3_ffmpeg,
    paired_speaker_bootstrap,
    read_speaker_disjoint_manifest,
    score_pair_grapheme,
)


def make_record(root, split, speaker, n, transcript="यह एक परीक्षण वाक्य है।"):
    name = f"{split}-{speaker}-{n}.mp3"
    path = root / name
    path.write_bytes((name + "-audio").encode())
    return {
        "audio_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "language": "Hindi",
        "split": split,
        "speaker_hmac": hashlib.sha256(speaker.encode()).hexdigest(),
        "license": DATASET_LICENSE,
        "license_source": "https://example.invalid/cc0",
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "audio_path": name,
        "source_bucket": "publisher_" + split,
        **({"transcript": transcript} if transcript else {}),
    }


class CommonVoiceHindiDevTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.manifest = self.root / "canonical_manifest.jsonl"

    def write_rows(self, rows):
        self.manifest.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8",
        )

    def test_accepts_only_pinned_hindi_train_and_speaker_disjoint_dev(self):
        rows = []
        for i in range(4):
            rows.append(make_record(self.root, "train", f"train-speaker-{i}", i))
        for i in range(3):
            rows.append(make_record(self.root, "dev", f"dev-speaker-{i}", i))
        self.write_rows(rows)
        dev, stats = read_speaker_disjoint_manifest(
            self.manifest, self.root, minimum_dev_speakers=2
        )
        self.assertEqual(len(dev), 3)
        self.assertEqual(stats["train_dev_speaker_overlap"], 0)
        self.assertFalse(stats["test_manifest_opened"])

    def test_rejects_any_test_row_in_canonical_manifest(self):
        row = make_record(self.root, "test", "test-speaker", 1)
        self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "only TRAIN/DEV"):
            read_speaker_disjoint_manifest(
                self.manifest, self.root, minimum_dev_speakers=2
            )

    def test_rejects_train_dev_speaker_overlap(self):
        rows = [
            make_record(self.root, "train", "same-speaker", 1),
            make_record(self.root, "dev", "same-speaker", 2),
            make_record(self.root, "dev", "dev-speaker-2", 3),
        ]
        self.write_rows(rows)
        with self.assertRaisesRegex(ValueError, "speaker leakage"):
            read_speaker_disjoint_manifest(
                self.manifest, self.root, minimum_dev_speakers=2
            )

    def test_rejects_raw_contributor_identifier_fields(self):
        row = make_record(self.root, "dev", "dev-speaker", 1)
        row["client_id"] = "must-never-be-exported"
        self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "raw contributor"):
            read_speaker_disjoint_manifest(
                self.manifest, self.root, minimum_dev_speakers=2
            )

    def test_rejects_non_hindi_or_unpinned_license(self):
        row = make_record(self.root, "dev", "speaker-a", 1)
        row["language"] = "Tamil"
        self.write_rows([row])
        with self.assertRaisesRegex(ValueError, "Hindi only"):
            read_speaker_disjoint_manifest(
                self.manifest, self.root, minimum_dev_speakers=2
            )

    def test_grapheme_cer_counts_a_conjunct_as_one_unit(self):
        score = score_pair_grapheme("क्ष", "क")
        self.assertEqual(score["cer_units"], 1)
        self.assertEqual(score["cer_errors"], 1)

    def test_speaker_bootstrap_is_deterministic_and_keeps_clusters_paired(self):
        baseline, candidate = [], []
        for speaker in ("s1", "s2", "s3"):
            for i in range(2):
                base_hash = hashlib.sha256(f"{speaker}-{i}".encode()).hexdigest()
                baseline.append({
                    "speaker_hmac": speaker, "audio_sha256": base_hash,
                    "wer_errors": 2, "wer_units": 10,
                    "cer_errors": 3, "cer_units": 20,
                })
                candidate.append({
                    "speaker_hmac": speaker, "audio_sha256": base_hash,
                    "wer_errors": 1, "wer_units": 10,
                    "cer_errors": 2, "cer_units": 20,
                })
        first = paired_speaker_bootstrap(
            {"indicconformer_int8_ctc": baseline, "tinyasr_int4": candidate},
            replicates=1000, seed=55,
        )
        second = paired_speaker_bootstrap(
            {"indicconformer_int8_ctc": baseline, "tinyasr_int4": candidate},
            replicates=1000, seed=55,
        )
        self.assertEqual(first, second)
        result = first["comparisons"]["tinyasr_int4"]
        self.assertAlmostEqual(result["WER_improvement_percentage_points"], 10.0)
        self.assertEqual(result["speaker_clusters"], 3)

    @patch("run_common_voice28_hindi_dev.subprocess.run")
    def test_ffmpeg_decoder_returns_float32_and_rejects_empty_audio(self, mocked_run):
        class Response:
            returncode = 0
            stdout = np.zeros(1600, dtype="<f4").tobytes()
            stderr = b""
        mocked_run.return_value = Response()
        audio = decode_mp3_ffmpeg(self.root / "not-needed.mp3")
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.shape, (1600,))
        Response.stdout = np.zeros(1000, dtype="<f4").tobytes()
        with self.assertRaisesRegex(ValueError, "too short"):
            decode_mp3_ffmpeg(self.root / "not-needed.mp3")


if __name__ == "__main__":
    unittest.main(verbosity=2)
