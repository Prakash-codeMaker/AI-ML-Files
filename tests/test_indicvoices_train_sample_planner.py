from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from plan_indicvoices_train_sample import plan_language_rows


class IndicVoicesTrainSamplePlannerTests(unittest.TestCase):
    SECRET = "0123456789abcdef0123456789abcdef"

    @staticmethod
    def rows():
        rows = []
        for speaker_index in range(9):
            for clip_index in range(5):
                rows.append({
                    "text": f"PRIVATE TRANSCRIPT {speaker_index}-{clip_index}",
                    "duration": 4.0 + clip_index,
                    "speaker_id": f"RAW-SPEAKER-{speaker_index}",
                    "scenario": "extempore",
                    "task_name": "travel",
                })
        return rows

    def test_caps_and_hmac_only_output(self):
        selected, stats = plan_language_rows(
            self.rows(),
            language="assamese",
            secret=self.SECRET,
            speakers_per_language=4,
            clips_per_speaker=2,
        )
        self.assertEqual(stats["rows_scanned"], 45)
        self.assertEqual(stats["selected_speakers"], 4)
        self.assertEqual(stats["selected_clips"], 8)
        counts = {}
        for item in selected:
            counts[item["speaker_hmac"]] = counts.get(item["speaker_hmac"], 0) + 1
            self.assertIn("row_index", item)
            self.assertNotIn("speaker_id", item)
            self.assertNotIn("text", item)
        self.assertEqual(len(counts), 4)
        self.assertTrue(all(count <= 2 for count in counts.values()))

        serialized = json.dumps({"stats": stats, "selected_rows": selected})
        for secret_value in ("PRIVATE TRANSCRIPT", "RAW-SPEAKER-"):
            self.assertNotIn(secret_value, serialized)

    def test_selection_is_repeatable_for_same_order_and_key(self):
        first = plan_language_rows(
            self.rows(), language="hindi", secret=self.SECRET,
            speakers_per_language=3, clips_per_speaker=2,
        )
        second = plan_language_rows(
            self.rows(), language="hindi", secret=self.SECRET,
            speakers_per_language=3, clips_per_speaker=2,
        )
        self.assertEqual(first, second)

    def test_empty_transcript_missing_speaker_and_bad_duration_are_skipped(self):
        rows = [
            {"text": "", "duration": 5, "speaker_id": "s1"},
            {"text": "ok", "duration": 5, "speaker_id": ""},
            {"text": "ok", "duration": float("nan"), "speaker_id": "s2"},
            {"text": "ok", "duration": 0, "speaker_id": "s3"},
            {"text": "ok", "duration": 31, "speaker_id": "s4"},
            {"text": "usable", "duration": 5, "speaker_id": "s5"},
        ]
        selected, stats = plan_language_rows(
            rows, language="odia", secret=self.SECRET,
            speakers_per_language=10, clips_per_speaker=10,
        )
        self.assertEqual(stats["empty_transcript_rows"], 1)
        self.assertEqual(stats["missing_speaker_rows"], 1)
        self.assertEqual(stats["invalid_duration_rows"], 2)
        self.assertEqual(stats["out_of_range_duration_rows"], 1)
        self.assertEqual(stats["selected_clips"], 1)
        self.assertEqual(selected[0]["row_index"], 5)

    def test_rejects_invalid_language_and_caps(self):
        with self.assertRaises(ValueError):
            plan_language_rows([], language="tamil", secret=self.SECRET)
        with self.assertRaises(ValueError):
            plan_language_rows(
                [], language="hindi", secret=self.SECRET,
                speakers_per_language=0,
            )
        with self.assertRaises(ValueError):
            plan_language_rows(
                [], language="hindi", secret="too-short",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
