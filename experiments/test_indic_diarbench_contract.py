import unittest

from indic_diarbench_contract import (
    DATASET_ID,
    DATASET_REVISION,
    DATASET_SPLIT,
    LANGUAGE_CODES,
    classify_segments,
    crop_bounds,
    language_code,
    privacy_safe_metric_row,
    recording_level_smoke_sample,
    validate_row,
)


def make_row(sample_id, recording_id, language="Assamese", condition="Near field",
             segments=None, duration=20.0):
    return {
        "sample_id": sample_id,
        "recording_id": recording_id,
        "language": language,
        "dataset_type": condition,
        "duration_seconds": duration,
        "audio": {"array": None, "sampling_rate": 16000},
        "annotated_transcript": segments or [
            {"speaker_id": "SPEAKER_01", "transcript": "hello", "start_time": 1.0, "end_time": 2.0}
        ],
    }


class IndicDiarBenchContractTests(unittest.TestCase):
    def test_dataset_is_pinned_and_covers_all_22_scheduled_languages(self):
        self.assertEqual(DATASET_ID, "sarvamai/indic-diarbench")
        self.assertEqual(DATASET_REVISION, "2edac741ebf5aa3b669dfef9a584ddb344d210e4")
        self.assertEqual(DATASET_SPLIT, "test")
        self.assertEqual(len(LANGUAGE_CODES), 22)
        self.assertEqual(language_code("Odia"), "or")
        self.assertEqual(language_code("brx"), "brx")

    def test_split_guard_rejects_any_non_test_data(self):
        with self.assertRaisesRegex(ValueError, "locked test-only"):
            validate_row(make_row("a", "r1"), split="train")
        with self.assertRaisesRegex(ValueError, "locked test-only"):
            validate_row(make_row("a", "r1"), split="validation")

    def test_row_schema_and_language_are_checked(self):
        desc = validate_row(make_row("a", "r1", "Bengali"))
        self.assertEqual(desc["language"], "bn")
        self.assertEqual(desc["segment_count"], 1)
        with self.assertRaises(ValueError):
            validate_row(make_row("a", "r1", "English"))
        bad = make_row("a", "r1")
        bad["recording_id"] = ""
        with self.assertRaises(ValueError):
            validate_row(bad)

    def test_segment_overlap_is_detected_across_different_speakers(self):
        segments = [
            {"index": 0, "speaker_id": "S1", "transcript": "a", "start_time": 0.0, "end_time": 2.0},
            {"index": 1, "speaker_id": "S2", "transcript": "b", "start_time": 1.5, "end_time": 3.0},
            {"index": 2, "speaker_id": "S1", "transcript": "c", "start_time": 3.0, "end_time": 4.0},
        ]
        result = classify_segments(segments)
        self.assertEqual(result["overlap"], [0, 1])
        self.assertEqual(result["non_overlap"], [2])

    def test_same_speaker_segments_do_not_mark_each_other_as_overlap(self):
        segments = [
            {"index": 0, "speaker_id": "S1", "transcript": "a", "start_time": 0.0, "end_time": 2.0},
            {"index": 1, "speaker_id": "S1", "transcript": "b", "start_time": 1.0, "end_time": 3.0},
        ]
        self.assertEqual(classify_segments(segments)["overlap"], [])

    def test_crop_bounds_are_padded_and_clipped(self):
        self.assertEqual(crop_bounds(0.05, 1.0, 2.0, 16000, 0.15), (0, 18400))
        self.assertEqual(crop_bounds(1.0, 1.5, 2.0, 16000, 0.15), (13600, 26400))
        with self.assertRaises(ValueError):
            crop_bounds(1.0, 1.0, 2.0)

    def test_smoke_sampling_is_deterministic_and_keeps_recording_groups(self):
        rows = [
            make_row("a1", "rec-a"),
            make_row("a2", "rec-a"),
            make_row("b1", "rec-b"),
            make_row("c1", "rec-c", "Bengali"),
        ]
        first = recording_level_smoke_sample(rows, per_language_recordings=1, seed="fixed")
        second = recording_level_smoke_sample(rows, per_language_recordings=1, seed="fixed")
        self.assertEqual([r["sample_id"] for r in first], [r["sample_id"] for r in second])
        grouped = {}
        for row in first:
            grouped.setdefault(row["recording_id"], []).append(row["sample_id"])
        self.assertTrue(all(len(values) == 2 for key, values in grouped.items() if key == "rec-a"))

    def test_metric_artifact_excludes_transcripts_and_speaker_identifiers(self):
        row = privacy_safe_metric_row(
            sample_id="sample-1",
            recording_id="recording-1",
            language="Hindi",
            condition="Near field",
            reference_words=10,
            substitutions=1,
            deletions=0,
            insertions=2,
            latency_seconds=0.25,
            audio_sha256="a" * 64,
        )
        self.assertEqual(row["language"], "hi")
        self.assertNotIn("speaker_id", row)
        self.assertNotIn("transcript", row)
        self.assertNotIn("hypothesis", row)
        self.assertNotIn("audio", row)


if __name__ == "__main__":
    unittest.main()
