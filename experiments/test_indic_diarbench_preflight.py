import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from indic_diarbench_preflight import (
    EXPECTED_ROW_FIELDS,
    LANGUAGES,
    SPLIT_POLICY,
    inspect_row,
    run_preflight,
)


def make_row(**overrides):
    row = {
        "audio": {"path": "opaque-audio-reference", "bytes": b"synthetic"},
        "recording_id": "opaque-recording",
        "language": "Hindi",
        "annotated_transcript": [
            {"speaker_id": "speaker-A", "transcript": "synthetic text", "start_time": 0.2, "end_time": 1.4},
            {"speaker_id": "speaker-B", "transcript": "synthetic reply", "start_time": 1.5, "end_time": 2.1},
        ],
        "dataset_type": "Near field",
        "sample_id": "opaque-sample",
        "num_speakers": 2,
        "num_segments": 2,
        "duration_seconds": 3.0,
    }
    row.update(overrides)
    return row


class FakeDatasetsModule(ModuleType):
    def __init__(self, configs, splits=None):
        super().__init__("datasets")
        self.configs = list(configs)
        self.splits = splits or {"test": object()}
        self.builder_calls = []

    def get_dataset_config_names(self, dataset_id, revision):
        self.dataset_id = dataset_id
        self.revision = revision
        return self.configs

    def load_dataset_builder(self, dataset_id, name, revision):
        self.builder_calls.append((dataset_id, name, revision))
        return SimpleNamespace(info=SimpleNamespace(splits=self.splits))


class IndicDiarBenchMetadataPreflightTests(unittest.TestCase):
    def test_preflight_covers_all_22_language_configs_without_reading_rows(self):
        fake = FakeDatasetsModule(LANGUAGES)
        with patch.dict(sys.modules, {"datasets": fake}):
            result = run_preflight()

        self.assertEqual(result["language_config_count"], 22)
        self.assertEqual(set(result["languages"]), set(LANGUAGES))
        self.assertEqual(len(fake.builder_calls), 22)
        self.assertIn("no train, validation or test split rows are read", result["split_policy"])
        self.assertFalse(result["publisher_test_split_rows_read"])
        self.assertFalse(result["audio_downloaded_or_decoded"])
        self.assertFalse(result["transcripts_read"])
        self.assertTrue(all(v["split_rows_read"] == 0 for v in result["languages"].values()))
        self.assertTrue(all(v["audio_bytes_read"] == 0 for v in result["languages"].values()))
        self.assertTrue(all(v["transcripts_read"] == 0 for v in result["languages"].values()))

    def test_missing_language_config_fails_closed(self):
        fake = FakeDatasetsModule(LANGUAGES[:-1])
        with patch.dict(sys.modules, {"datasets": fake}):
            with self.assertRaisesRegex(ValueError, "missing language configs"):
                run_preflight()

    def test_missing_locked_test_split_metadata_fails_closed(self):
        fake = FakeDatasetsModule(LANGUAGES, splits={"train": object()})
        with patch.dict(sys.modules, {"datasets": fake}):
            with self.assertRaisesRegex(ValueError, "does not expose the locked TEST split"):
                run_preflight()

    def test_inspector_returns_only_sanitized_diagnostics(self):
        result = inspect_row(make_row())
        for private in ("opaque-recording", "speaker-A", "synthetic text", "opaque-sample"):
            self.assertNotIn(private, str(result))
        self.assertEqual(result["dataset_type"], "near field")
        self.assertEqual(result["segment_count"], 2)
        self.assertEqual(result["speaker_id_unique_local_count"], 2)
        self.assertEqual(result["valid_intervals"], 2)
        self.assertEqual(result["invalid_intervals"], 0)
        self.assertEqual(set(EXPECTED_ROW_FIELDS).issubset(make_row()), True)

    def test_overlapping_intervals_are_valid_annotations_not_automatic_errors(self):
        segments = [
            {"speaker_id": "speaker-A", "transcript": "alpha", "start_time": 0.0, "end_time": 1.5},
            {"speaker_id": "speaker-B", "transcript": "beta", "start_time": 1.0, "end_time": 2.0},
        ]
        result = inspect_row(make_row(annotated_transcript=segments))
        self.assertEqual(result["valid_intervals"], 2)

    def test_missing_speaker_ids_are_counted_not_fabricated(self):
        result = inspect_row(make_row(annotated_transcript=[
            {"transcript": "synthetic", "start_time": 0.2, "end_time": 1.0}
        ]))
        self.assertEqual(result["speaker_id_present_count"], 0)
        self.assertEqual(result["speaker_id_missing_count"], 1)

    def test_invalid_interval_is_reported(self):
        result = inspect_row(make_row(annotated_transcript=[
            {"speaker_id": "speaker-A", "transcript": "synthetic", "start_time": 2.0, "end_time": 1.0}
        ]))
        self.assertEqual(result["invalid_intervals"], 1)

    def test_unknown_condition_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "unrecognised condition"):
            inspect_row(make_row(dataset_type="Broadcast"))

    def test_missing_contract_field_fails_closed(self):
        row = make_row()
        row.pop("recording_id")
        with self.assertRaisesRegex(ValueError, "required row fields missing"):
            inspect_row(row)


if __name__ == "__main__":
    unittest.main(verbosity=2)
