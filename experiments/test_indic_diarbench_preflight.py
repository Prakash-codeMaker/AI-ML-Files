import unittest
from types import SimpleNamespace

from indic_diarbench_preflight import (
    EXPECTED_ROW_FIELDS,
    EXPECTED_SEGMENT_FIELDS,
    LANGUAGES,
    TARGET_LANGUAGES,
    inspect_builder,
    nested_feature_fields,
    validate_config_names,
)


class FakeSequence:
    def __init__(self, feature):
        self.feature = feature


class IndicDiarBenchMetadataPreflightTests(unittest.TestCase):
    def make_builder(self, split_names=("test",), row_fields=None, segment_fields=None,
                     include_info_splits=True):
        row_fields = set(EXPECTED_ROW_FIELDS) if row_fields is None else set(row_fields)
        segment_fields = set(EXPECTED_SEGMENT_FIELDS) if segment_fields is None else set(segment_fields)
        features = {name: object() for name in row_fields}
        features["audio"] = SimpleNamespace(sampling_rate=16000)
        features["annotated_transcript"] = FakeSequence(
            {name: object() for name in segment_fields}
        )
        splits = {
            name: SimpleNamespace(num_examples=10, num_bytes=100)
            for name in split_names
        } if include_info_splits else None
        config = SimpleNamespace(data_files={name: ["opaque.parquet"] for name in split_names})
        return SimpleNamespace(
            info=SimpleNamespace(features=features, splits=splits),
            config=config,
        )

    def test_all_22_config_names_are_required(self):
        self.assertEqual(len(validate_config_names(list(LANGUAGES))), 22)
        self.assertEqual(validate_config_names(list(LANGUAGES)), list(LANGUAGES))
        with self.assertRaisesRegex(ValueError, "missing language configs"):
            validate_config_names(list(LANGUAGES[:-1]))

    def test_target_languages_are_exact_four_requested_languages(self):
        self.assertEqual(TARGET_LANGUAGES, ("Assamese", "Bengali", "Hindi", "Odia"))

    def test_nested_feature_fields_are_extracted_without_rows(self):
        self.assertEqual(
            nested_feature_fields(
                FakeSequence({name: object() for name in EXPECTED_SEGMENT_FIELDS})
            ),
            sorted(EXPECTED_SEGMENT_FIELDS),
        )

    def test_metadata_contract_reports_locked_test_but_no_rows_read(self):
        result = inspect_builder(self.make_builder(), "Hindi")
        self.assertEqual(result["split_names"], ["test"])
        self.assertEqual(result["split_rows_read"], 0)
        self.assertEqual(result["audio_payloads_read"], 0)
        self.assertEqual(result["transcript_values_read"], 0)
        self.assertEqual(set(result["row_feature_names"]), EXPECTED_ROW_FIELDS)
        self.assertEqual(
            set(result["annotated_transcript_segment_fields"]),
            EXPECTED_SEGMENT_FIELDS,
        )
        self.assertEqual(result["audio_sampling_rate_metadata"], 16000)

    def test_any_train_or_validation_split_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "expected exactly the locked test split"):
            inspect_builder(self.make_builder(split_names=("train", "test")), "Hindi")

    def test_parquet_config_data_files_fallback_is_metadata_only(self):
        result = inspect_builder(
            self.make_builder(split_names=("test",), include_info_splits=False),
            "Hindi",
        )
        self.assertEqual(result["split_names"], ["test"])
        self.assertEqual(result["split_metadata_source"], "builder.config.data_files")
        self.assertEqual(result["split_rows_read"], 0)

    def test_missing_row_feature_fails_closed(self):
        fields = set(EXPECTED_ROW_FIELDS)
        fields.remove("recording_id")
        with self.assertRaisesRegex(ValueError, "missing required top-level feature metadata"):
            inspect_builder(self.make_builder(row_fields=fields), "Hindi")

    def test_missing_nested_transcript_feature_fails_closed(self):
        fields = set(EXPECTED_SEGMENT_FIELDS)
        fields.remove("speaker_id")
        with self.assertRaisesRegex(ValueError, "nested annotated_transcript feature metadata"):
            inspect_builder(self.make_builder(segment_fields=fields), "Hindi")


if __name__ == "__main__":
    unittest.main(verbosity=2)
