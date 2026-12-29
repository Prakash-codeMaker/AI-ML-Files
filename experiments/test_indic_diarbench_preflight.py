import unittest
from indic_diarbench_preflight import LANGUAGES, PREFLIGHT_SPLIT, inspect_row

def make_row(**overrides):
    item = {
        "audio": {"path": "opaque.wav", "bytes": b"RIFF-test"},
        "recording_id": "hindi_nf_003",
        "language": "Hindi",
        "annotated_transcript": [
            {"speaker_id": "Speaker 1", "transcript": "नमस्ते", "start_time": 0.2, "end_time": 1.4},
            {"speaker_id": "Speaker 2", "transcript": "हाँ", "start_time": 1.5, "end_time": 2.1},
        ],
        "dataset_type": "Near field",
        "sample_id": "hindi_001",
        "num_speakers": 2,
        "num_segments": 2,
        "duration_seconds": 3.0,
    }
    item.update(overrides)
    return item

class IndicDiarBenchPreflightTests(unittest.TestCase):
    def test_preflight_covers_all_22_scheduled_languages_on_train_only(self):
        self.assertEqual(len(LANGUAGES), 22)
        self.assertEqual(PREFLIGHT_SPLIT, "train")
        self.assertIn("Bodo", LANGUAGES)
        self.assertIn("Dogri", LANGUAGES)
        self.assertIn("Sanskrit", LANGUAGES)
        self.assertIn("Santali", LANGUAGES)

    def test_inspector_returns_only_sanitized_diagnostics(self):
        result = inspect_row(make_row())
        for private in ("hindi_nf_003", "Speaker 1", "नमस्ते", "hindi_001"):
            self.assertNotIn(private, str(result))
        self.assertEqual(result["dataset_type"], "near field")
        self.assertEqual(result["segment_count"], 2)
        self.assertEqual(result["speaker_id_unique_local_count"], 2)
        self.assertEqual(result["valid_intervals"], 2)
        self.assertEqual(result["invalid_intervals"], 0)

    def test_overlapping_intervals_are_valid_annotations_not_automatic_errors(self):
        segments = [
            {"speaker_id":"Speaker 1","transcript":"alpha","start_time":0.0,"end_time":1.5},
            {"speaker_id":"Speaker 2","transcript":"beta","start_time":1.0,"end_time":2.0},
        ]
        result = inspect_row(make_row(annotated_transcript=segments))
        self.assertEqual(result["valid_intervals"], 2)

    def test_missing_speaker_ids_are_counted_not_fabricated(self):
        result = inspect_row(make_row(annotated_transcript=[
            {"transcript":"hello","start_time":0.2,"end_time":1.0}
        ]))
        self.assertEqual(result["speaker_id_present_count"], 0)
        self.assertEqual(result["speaker_id_missing_count"], 1)

    def test_invalid_interval_is_reported(self):
        result = inspect_row(make_row(annotated_transcript=[
            {"speaker_id":"s1","transcript":"hello","start_time":2.0,"end_time":1.0}
        ]))
        self.assertEqual(result["invalid_intervals"], 1)

    def test_unknown_condition_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "unrecognised condition"):
            inspect_row(make_row(dataset_type="Broadcast"))

    def test_missing_contract_field_fails_closed(self):
        item = make_row()
        item.pop("recording_id")
        with self.assertRaisesRegex(ValueError, "required row fields missing"):
            inspect_row(item)

if __name__ == "__main__":
    unittest.main(verbosity=2)
