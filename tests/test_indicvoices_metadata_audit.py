from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from audit_indicvoices_metadata import build_audit, speaker_hmac, summarize_metadata_rows


class IndicVoicesMetadataAuditTests(unittest.TestCase):
    SECRET = "0123456789abcdef0123456789abcdef"

    def test_speaker_hmac_is_stable_and_language_scoped(self):
        first = speaker_hmac("assamese", "speaker-1", self.SECRET)
        second = speaker_hmac("assamese", "speaker-1", self.SECRET)
        other_language = speaker_hmac("bengali", "speaker-1", self.SECRET)
        self.assertEqual(first, second)
        self.assertNotEqual(first, other_language)
        self.assertEqual(len(first), 64)

    def test_summary_never_contains_raw_speaker_id_or_transcript(self):
        rows = [
            {
                "text": "PRIVATE TRANSCRIPT",
                "duration": 8.0,
                "speaker_id": "RAW-SPEAKER-SECRET",
                "scenario": "extempore",
                "task_name": "travel",
            },
            {
                "text": "",
                "duration": 22.0,
                "speaker_id": "RAW-SPEAKER-SECRET-2",
                "scenario": "conversation",
                "task_name": "health",
            },
        ]
        stats, speakers = summarize_metadata_rows(
            rows, language="hindi", split="train", secret=self.SECRET
        )
        serialized = str(stats)
        self.assertNotIn("PRIVATE TRANSCRIPT", serialized)
        self.assertNotIn("RAW-SPEAKER-SECRET", serialized)
        self.assertEqual(stats["rows_scanned"], 2)
        self.assertEqual(stats["transcript_nonempty_rows"], 1)
        self.assertEqual(stats["unique_speaker_hmacs"], 2)
        self.assertEqual(len(speakers), 2)

    def test_valid_is_the_only_indicvoices_development_split(self):
        with self.assertRaises(ValueError):
            summarize_metadata_rows(
                [], language="hindi", split="validation", secret=self.SECRET
            )

    def test_gated_access_and_full_revision_are_mandatory(self):
        with self.assertRaises(ValueError):
            build_audit(revision="main", token="token", speaker_secret=self.SECRET)
        with self.assertRaises(ValueError):
            build_audit(
                revision="0123456789abcdef0123456789abcdef01234567",
                token="",
                speaker_secret=self.SECRET,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
