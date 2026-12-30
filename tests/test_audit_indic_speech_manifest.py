from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from audit_indic_speech_manifest import ManifestError, audit_manifest


class IndicSpeechManifestAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.input = self.root / "source.jsonl"
        self.output = self.root / "clean" / "manifest.jsonl"
        self.summary = self.root / "clean" / "summary.json"
        self.key = b"sovereign-test-key-material-32-bytes-minimum"

    def tearDown(self):
        self.tmp.cleanup()

    def row(self, language, split, speaker, digest_seed):
        return {
            "dataset_id": "test/corpus",
            "dataset_revision": "1" * 40,
            "license": "CC-BY-4.0",
            "license_source": "https://example.org/license",
            "language": language,
            "split": split,
            "audio_path": f"audio/{digest_seed}.wav",
            "audio_sha256": hashlib.sha256(digest_seed.encode()).hexdigest(),
            "duration_seconds": 2.5,
            "transcript": "নমস্কাৰ नमस्ते",
            "transcript_source": "gold",
            "speaker_id": speaker,
            "gender": "must-not-be-exported",
            "district": "must-not-be-exported",
        }

    def write_rows(self, rows):
        self.input.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def complete_rows(self):
        rows = []
        for lang in ("assamese", "bengali", "hindi", "odia"):
            rows.append(self.row(lang, "train", f"{lang}-speaker-a", f"{lang}-train"))
            rows.append(self.row(lang, "valid", f"{lang}-speaker-b", f"{lang}-dev"))
        return rows

    def test_valid_four_language_manifest_hmacs_speakers_and_exports_no_demographics(self):
        self.write_rows(self.complete_rows())
        result = audit_manifest(self.input, self.output, self.summary, key=self.key)

        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["rows"], 8)
        self.assertEqual(result["languages"]["assamese"]["train_dev_speaker_overlap"], 0)
        rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 8)
        self.assertTrue(all("speaker_id" not in row for row in rows))
        self.assertTrue(all("gender" not in row and "district" not in row for row in rows))
        self.assertTrue(all(len(row["speaker_hmac"]) == 64 for row in rows))
        summary_text = self.summary.read_text(encoding="utf-8")
        self.assertNotIn("assamese-speaker-a", summary_text)

    def test_train_dev_speaker_overlap_fails_and_removes_partial_outputs(self):
        rows = self.complete_rows()
        rows[1]["speaker_id"] = rows[0]["speaker_id"]
        self.write_rows(rows)
        with self.assertRaisesRegex(ManifestError, "speaker leakage"):
            audit_manifest(self.input, self.output, self.summary, key=self.key)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.summary.exists())

    def test_test_split_is_rejected(self):
        rows = self.complete_rows()
        rows[0]["split"] = "test"
        self.write_rows(rows)
        with self.assertRaisesRegex(ManifestError, "TEST rows are forbidden"):
            audit_manifest(self.input, self.output, self.summary, key=self.key)
        self.assertFalse(self.output.exists())

    def test_duplicate_clip_hash_is_rejected(self):
        rows = self.complete_rows()
        rows[1]["audio_sha256"] = rows[0]["audio_sha256"]
        self.write_rows(rows)
        with self.assertRaisesRegex(ManifestError, "duplicate clip audio hash"):
            audit_manifest(self.input, self.output, self.summary, key=self.key)

    def test_shared_speaker_namespace_detects_cross_corpus_train_dev_leakage(self):
        rows = self.complete_rows()
        rows[1]["dataset_id"] = "test/second-corpus"
        rows[0]["speaker_namespace"] = "trusted-shared-speaker-registry"
        rows[1]["speaker_namespace"] = "trusted-shared-speaker-registry"
        rows[1]["speaker_id"] = rows[0]["speaker_id"]
        self.write_rows(rows)
        with self.assertRaisesRegex(ManifestError, "speaker leakage"):
            audit_manifest(self.input, self.output, self.summary, key=self.key)
        self.assertFalse(self.output.exists())
        self.assertFalse(self.summary.exists())

    def test_same_speaker_token_in_different_corpora_is_not_assumed_without_shared_namespace(self):
        rows = self.complete_rows()
        rows[1]["dataset_id"] = "test/second-corpus"
        rows[1]["speaker_id"] = rows[0]["speaker_id"]
        self.write_rows(rows)
        result = audit_manifest(self.input, self.output, self.summary, key=self.key)
        self.assertEqual(result["status"], "passed")

    def test_input_output_path_collision_is_rejected_without_deleting_source(self):
        self.write_rows(self.complete_rows())
        original = self.input.read_text(encoding="utf-8")
        with self.assertRaisesRegex(ManifestError, "three distinct files"):
            audit_manifest(self.input, self.input, self.summary, key=self.key)
        self.assertEqual(self.input.read_text(encoding="utf-8"), original)

    def test_output_summary_path_collision_is_rejected(self):
        self.write_rows(self.complete_rows())
        with self.assertRaisesRegex(ManifestError, "three distinct files"):
            audit_manifest(self.input, self.output, self.output, key=self.key)

    def test_duplicate_audio_is_rejected_across_different_corpora(self):
        rows = self.complete_rows()
        rows[1]["dataset_id"] = "test/second-corpus"
        rows[1]["audio_sha256"] = rows[0]["audio_sha256"]
        self.write_rows(rows)
        with self.assertRaisesRegex(ManifestError, "duplicate clip audio hash"):
            audit_manifest(self.input, self.output, self.summary, key=self.key)

    def test_failed_reaudit_preserves_previously_accepted_outputs(self):
        self.write_rows(self.complete_rows())
        audit_manifest(self.input, self.output, self.summary, key=self.key)
        accepted_manifest = self.output.read_text(encoding="utf-8")
        accepted_summary = self.summary.read_text(encoding="utf-8")

        rows = self.complete_rows()
        rows[1]["speaker_id"] = rows[0]["speaker_id"]
        self.write_rows(rows)
        with self.assertRaisesRegex(ManifestError, "speaker leakage"):
            audit_manifest(self.input, self.output, self.summary, key=self.key)

        self.assertEqual(self.output.read_text(encoding="utf-8"), accepted_manifest)
        self.assertEqual(self.summary.read_text(encoding="utf-8"), accepted_summary)

    def test_pseudo_transcript_in_dev_is_rejected(self):
        rows = self.complete_rows()
        rows[1]["transcript_source"] = "pseudo"
        rows[1]["teacher_id"] = "local-teacher"
        rows[1]["teacher_revision"] = "a" * 40
        self.write_rows(rows)
        with self.assertRaisesRegex(ManifestError, "pseudo transcripts are TRAIN-only"):
            audit_manifest(self.input, self.output, self.summary, key=self.key)
        self.assertFalse(self.output.exists())

    def test_pseudo_train_requires_pinned_teacher_metadata(self):
        rows = self.complete_rows()
        rows[0]["transcript_source"] = "pseudo"
        self.write_rows(rows)
        with self.assertRaisesRegex(ManifestError, "requires teacher_id"):
            audit_manifest(self.input, self.output, self.summary, key=self.key)

    def test_pseudo_train_records_teacher_and_provenance_counts(self):
        rows = self.complete_rows()
        rows[0]["transcript_source"] = "pseudo"
        rows[0]["teacher_id"] = "sovereign-pravega-teacher"
        rows[0]["teacher_revision"] = "b" * 64
        self.write_rows(rows)
        result = audit_manifest(self.input, self.output, self.summary, key=self.key)
        self.assertEqual(result["languages"]["assamese"]["transcript_sources"]["train"]["pseudo"], 1)
        self.assertEqual(result["languages"]["assamese"]["transcript_sources"]["train"]["gold"], 0)
        output_rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(output_rows[0]["transcript_source"], "pseudo")
        self.assertEqual(output_rows[0]["teacher_id"], "sovereign-pravega-teacher")
        self.assertEqual(output_rows[0]["teacher_revision"], "b" * 64)

    def test_revision_must_be_immutable_full_sha(self):
        rows = self.complete_rows()
        rows[0]["dataset_revision"] = "main"
        self.write_rows(rows)
        with self.assertRaisesRegex(ManifestError, "full 40-character commit SHA"):
            audit_manifest(self.input, self.output, self.summary, key=self.key)

    def test_path_traversal_is_rejected(self):
        rows = self.complete_rows()
        rows[0]["audio_path"] = "../../private.wav"
        self.write_rows(rows)
        with self.assertRaisesRegex(ManifestError, "must be relative"):
            audit_manifest(self.input, self.output, self.summary, key=self.key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
