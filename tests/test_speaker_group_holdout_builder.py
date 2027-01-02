from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from audit_indic_speech_manifest import audit_manifest
from build_speaker_group_holdout import ManifestError, build_holdout


class SpeakerGroupHoldoutBuilderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.source = self.root / "source-train.jsonl"
        self.output = self.root / "speaker-grouped.jsonl"
        self.summary = self.root / "summary.json"
        self.key = b"sovereign-private-hmac-key-for-tests-0001"

    def tearDown(self):
        self.tmp.cleanup()

    def rows(self, speakers_per_language=5):
        result = []
        for language in ("assamese", "bengali", "hindi", "odia"):
            for speaker_index in range(speakers_per_language):
                speaker = f"{language}-speaker-{speaker_index}"
                for clip_index in range(2):
                    clip = f"{language}-{speaker_index}-{clip_index}"
                    result.append({
                        "dataset_id": "ai4bharat/IndicVoices",
                        "dataset_revision": "a" * 40,
                        "license": "CC-BY-4.0",
                        "license_source": "https://huggingface.co/datasets/ai4bharat/IndicVoices",
                        "language": language,
                        "split": "train",
                        "audio_path": f"audio/{clip}.wav",
                        "recording_id": f"recording-{clip}",
                        "audio_sha256": hashlib.sha256(clip.encode()).hexdigest(),
                        "duration_seconds": 1.5,
                        "transcript": "নমস্কাৰ नमस्ते",
                        "transcript_source": "gold",
                        "speaker_id": speaker,
                    })
        return result

    def write(self, rows, path=None):
        target = path or self.source
        target.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def test_deterministic_holdout_is_whole_speaker_and_passes_manifest_auditor(self):
        self.write(self.rows())
        result = build_holdout(self.source, self.output, self.summary, key=self.key, dev_fraction=0.10)
        self.assertEqual(result["status"], "passed")

        cleaned_rows = [
            json.loads(line)
            for line in self.output.read_text(encoding="utf-8").splitlines()
        ]
        for language in ("assamese", "bengali", "hindi", "odia"):
            by_speaker = {}
            for row in cleaned_rows:
                if row["language"] == language:
                    by_speaker.setdefault(row["speaker_id"], set()).add(row["split"])
            self.assertTrue(all(len(splits) == 1 for splits in by_speaker.values()))
            self.assertEqual(result["languages"][language]["dev_speakers"], 1)
            self.assertEqual(result["languages"][language]["train_speakers"], 4)
            self.assertEqual(result["languages"][language]["train_dev_speaker_overlap"], 0)

        # The exact same HMAC key must make the resulting manifest pass the
        # existing privacy-preserving speaker/recording/hash auditor.
        audited_output = self.root / "audited.jsonl"
        audited_summary = self.root / "audited-summary.json"
        audited = audit_manifest(
            self.output, audited_output, audited_summary, key=self.key
        )
        self.assertEqual(audited["status"], "passed")
        for language in ("assamese", "bengali", "hindi", "odia"):
            self.assertEqual(audited["languages"][language]["train_dev_speaker_overlap"], 0)
        public_summary = self.summary.read_text(encoding="utf-8")
        self.assertNotIn("assamese-speaker-0", public_summary)

    def test_same_key_produces_same_assignment(self):
        self.write(self.rows())
        build_holdout(self.source, self.output, self.summary, key=self.key)
        first = self.output.read_text(encoding="utf-8")
        second_path = self.root / "second.jsonl"
        second_summary = self.root / "second-summary.json"
        build_holdout(self.source, second_path, second_summary, key=self.key)
        self.assertEqual(first, second_path.read_text(encoding="utf-8"))

    def test_valid_or_test_rows_are_rejected(self):
        rows = self.rows()
        rows[0]["split"] = "valid"
        self.write(rows)
        with self.assertRaisesRegex(ManifestError, "TRAIN rows only"):
            build_holdout(self.source, self.output, self.summary, key=self.key)
        rows[0]["split"] = "test"
        self.write(rows)
        with self.assertRaisesRegex(ManifestError, "TEST rows are forbidden"):
            build_holdout(self.source, self.output, self.summary, key=self.key)

    def test_one_speaker_in_a_language_cannot_form_train_and_dev(self):
        rows = self.rows(speakers_per_language=5)
        rows = [row for row in rows if row["language"] != "odia" or row["speaker_id"] == "odia-speaker-0"]
        self.write(rows)
        with self.assertRaisesRegex(ManifestError, "at least two distinct TRAIN speakers"):
            build_holdout(self.source, self.output, self.summary, key=self.key)

    def test_shared_trusted_namespace_keeps_same_speaker_together_across_datasets(self):
        rows = self.rows()
        # Add a second source row for one known identity in Assamese.
        shared = dict(rows[0])
        shared["dataset_id"] = "second/derived-corpus"
        shared["speaker_namespace"] = "trusted-shared-speaker-registry"
        rows[0]["speaker_namespace"] = "trusted-shared-speaker-registry"
        shared["speaker_id"] = rows[0]["speaker_id"]
        shared["audio_path"] = "derived/clip.wav"
        shared["recording_id"] = "derived-recording"
        shared["audio_sha256"] = hashlib.sha256(b"derived-clip").hexdigest()
        rows.append(shared)
        self.write(rows)
        result = build_holdout(self.source, self.output, self.summary, key=self.key)
        output = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        first_split = next(row["split"] for row in output if row["audio_path"] == rows[0]["audio_path"])
        derived_split = next(row["split"] for row in output if row["audio_path"] == "derived/clip.wav")
        self.assertEqual(first_split, derived_split)
        self.assertEqual(result["status"], "passed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
