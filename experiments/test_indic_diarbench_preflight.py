import unittest
from types import SimpleNamespace

import pyarrow as pa

from indic_diarbench_preflight import (
    EXPECTED_ROW_FIELDS,
    EXPECTED_SEGMENT_FIELDS,
    LANGUAGES,
    TARGET_LANGUAGES,
    inspect_arrow_schema,
    inspect_builder,
    nested_arrow_fields,
    validate_config_names,
    _resolve_parquet_url,
)


class FakeDiarBenchMetadataTests(unittest.TestCase):
    def make_builder(self, split_names=("test",), include_info_splits=True):
        splits = {
            name: SimpleNamespace(num_examples=10, num_bytes=100)
            for name in split_names
        } if include_info_splits else None
        config = SimpleNamespace(
            data_files={name: ["opaque-config-file.parquet"] for name in split_names}
        )
        return SimpleNamespace(
            info=SimpleNamespace(features=None, splits=splits),
            config=config,
        )

    def make_schema(self):
        transcript = pa.list_(pa.struct([
            pa.field("speaker_id", pa.string()),
            pa.field("transcript", pa.string()),
            pa.field("start_time", pa.float32()),
            pa.field("end_time", pa.float32()),
        ]))
        audio = pa.struct([
            pa.field("bytes", pa.binary()),
            pa.field("path", pa.string()),
        ])
        fields = []
        for name in sorted(EXPECTED_ROW_FIELDS):
            if name == "audio":
                dtype = audio
            elif name == "annotated_transcript":
                dtype = transcript
            elif name in {"num_speakers", "num_segments"}:
                dtype = pa.int32()
            elif name == "duration_seconds":
                dtype = pa.float32()
            else:
                dtype = pa.string()
            fields.append(pa.field(name, dtype))
        return pa.schema(fields)

    def test_all_22_config_names_are_required(self):
        self.assertEqual(len(validate_config_names(list(LANGUAGES))), 22)
        self.assertEqual(validate_config_names(list(LANGUAGES)), list(LANGUAGES))
        with self.assertRaisesRegex(ValueError, "missing language configs"):
            validate_config_names(list(LANGUAGES[:-1]))

    def test_target_languages_are_exact_four_requested_languages(self):
        self.assertEqual(TARGET_LANGUAGES, ("Assamese", "Bengali", "Hindi", "Odia"))

    def test_hf_scheme_shard_is_resolved_to_pinned_https_revision(self):
        path = (
            "hf://datasets/sarvamai/indic-diarbench@"
            "2edac741ebf5aa3b669dfef9a584ddb344d210e4/Assamese/test-00000-of-00001.parquet"
        )
        url = _resolve_parquet_url(path)
        self.assertIn(
            "/resolve/2edac741ebf5aa3b669dfef9a584ddb344d210e4/Assamese/test-00000-of-00001.parquet",
            url,
        )

    def test_other_hf_repository_reference_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not match the pinned dataset revision"):
            _resolve_parquet_url("hf://datasets/other/repo@deadbeef/x.parquet")

    def test_nested_arrow_fields_are_extracted_from_list_struct(self):
        schema = self.make_schema()
        self.assertEqual(
            nested_arrow_fields(schema.field("annotated_transcript").type, pa),
            sorted(EXPECTED_SEGMENT_FIELDS),
        )

    def test_parquet_footer_schema_contract(self):
        result = inspect_arrow_schema(self.make_schema(), pa, "Hindi")
        self.assertEqual(set(result["row_feature_names"]), EXPECTED_ROW_FIELDS)
        self.assertEqual(
            set(result["annotated_transcript_segment_fields"]),
            EXPECTED_SEGMENT_FIELDS,
        )
        self.assertIn("Parquet footer", result["schema_source"])

    def test_missing_row_field_fails_closed(self):
        schema = self.make_schema().remove(0)
        with self.assertRaisesRegex(ValueError, "Parquet footer is missing required fields"):
            inspect_arrow_schema(schema, pa, "Hindi")

    def test_missing_nested_segment_field_fails_closed(self):
        schema = self.make_schema()
        fields = [
            pa.field("speaker_id", pa.string()),
            pa.field("transcript", pa.string()),
            pa.field("start_time", pa.float32()),
        ]
        transcript = pa.list_(pa.struct(fields))
        replacement_fields = [
            pa.field(field.name, transcript if field.name == "annotated_transcript" else field.type)
            for field in schema
        ]
        incomplete = pa.schema(replacement_fields)
        with self.assertRaisesRegex(ValueError, "annotated_transcript struct is missing"):
            inspect_arrow_schema(incomplete, pa, "Hindi")

    def test_builder_split_metadata_reports_zero_rows_read(self):
        result = inspect_builder(self.make_builder(), "Hindi", read_parquet_footer=False)
        self.assertEqual(result["split_names"], ["test"])
        self.assertEqual(result["split_rows_read"], 0)
        self.assertEqual(result["audio_payloads_read"], 0)
        self.assertEqual(result["transcript_values_read"], 0)
        self.assertEqual(result["schema_source"], "not inspected for non-target language")

    def test_data_files_fallback_is_used_when_datasetinfo_splits_missing(self):
        result = inspect_builder(
            self.make_builder(include_info_splits=False),
            "Hindi",
            read_parquet_footer=False,
        )
        self.assertEqual(result["split_names"], ["test"])
        self.assertEqual(result["split_metadata_source"], "builder.config.data_files")

    def test_any_non_test_split_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "expected exactly the locked test split"):
            inspect_builder(
                self.make_builder(split_names=("train", "test")),
                "Hindi",
                read_parquet_footer=False,
            )

    def test_no_test_config_file_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "expected exactly the locked test split"):
            inspect_builder(
                self.make_builder(split_names=("validation",)),
                "Hindi",
                read_parquet_footer=False,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
