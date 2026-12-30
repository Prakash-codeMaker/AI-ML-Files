import collections
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import audit_indicvoices_speaker_overlap as audit


class FakeOpen:
    def __init__(self, path):
        self.path = path
        self.handle = None

    def __enter__(self):
        self.handle = open(self.path, "rb")
        return self.handle

    def __exit__(self, exc_type, exc, tb):
        self.handle.close()


class FakeFsspec:
    def __init__(self, local_path):
        self.local_path = local_path
        self.opened = []

    def open(self, url, mode="rb", **kwargs):
        self.opened.append((url, mode, kwargs))
        return FakeOpen(self.local_path)


class RecordingParquetFile:
    last_requested_columns = None

    def __init__(self, source):
        self.real = pq.ParquetFile(source)
        self.schema_arrow = self.real.schema_arrow
        self.metadata = self.real.metadata

    def iter_batches(self, *, batch_size, columns):
        type(self).last_requested_columns = list(columns)
        return self.real.iter_batches(batch_size=batch_size, columns=columns)


class IndicVoicesAuditTests(unittest.TestCase):
    def test_hmac_is_keyed_and_empty_ids_are_not_hashable(self):
        first = audit.hmac_speaker("speaker-17", b"a" * 32)
        second = audit.hmac_speaker("speaker-17", b"b" * 32)
        self.assertNotEqual(first, second)
        self.assertEqual(len(first), 64)
        self.assertEqual(audit.hmac_speaker("", b"a" * 32), "")
        self.assertEqual(audit.hmac_speaker(None, b"a" * 32), "")

    def test_file_mapping_requires_exact_language_and_split_tokens(self):
        paths = [
            f"data/{language}/{split}-00000-of-00001.parquet"
            for language in audit.LANGUAGES
            for split in ("train", "valid")
        ]
        mapped = audit.map_parquet_files(paths)
        for language in audit.LANGUAGES:
            self.assertEqual(len(mapped[language]["train"]), 1)
            self.assertEqual(len(mapped[language]["valid"]), 1)

    def test_file_mapping_fails_closed_on_missing_or_ambiguous_paths(self):
        with self.assertRaisesRegex(ValueError, "Could not map required"):
            audit.map_parquet_files([
                "data/assamese/train-00000-of-00001.parquet",
            ])
        paths = [
            f"data/{language}/{split}-00000-of-00001.parquet"
            for language in audit.LANGUAGES
            for split in ("train", "valid")
        ]
        paths.append("data/assamese/bengali/train-00001.parquet")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            audit.map_parquet_files(paths)

    def test_parquet_scan_projects_only_metadata_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.parquet"
            table = pa.table({
                "speaker_id": ["s1", "s2", "s1", None],
                "scenario": ["conversation", "read", "conversation", "read"],
                "task_name": ["asr", "asr", "asr", "asr"],
                "duration": [1.0, 2.0, 3.0, 4.0],
                "lang": ["as", "as", "as", "as"],
                "text": ["private transcript"] * 4,
                "audio_filepath": ["private/audio"] * 4,
                "audio": [b"audio-bytes"] * 4,
            })
            pq.write_table(table, path)
            fsspec = FakeFsspec(path)
            with patch.object(audit, "_assert_range_support"):
                result = audit.scan_parquet_file(
                    "https://unit.test/synthetic.parquet",
                    hf_token="test-only-token",
                    hmac_secret=b"test-hmac-secret-at-least-32-bytes",
                    pa_module=pa,
                    pq_module=SimpleNamespace(ParquetFile=RecordingParquetFile),
                    fsspec_module=fsspec,
                    requests_module=object(),
                )

            self.assertEqual(result["rows"], 4)
            self.assertEqual(result["unique_speakers"], 2)
            self.assertEqual(result["missing_speaker_rows"], 1)
            self.assertAlmostEqual(result["duration_seconds"], 10.0)
            self.assertEqual(result["scenario_counts"], collections.Counter({
                "conversation": 2, "read": 2,
            }))
            self.assertEqual(
                set(RecordingParquetFile.last_requested_columns),
                {"speaker_id", "scenario", "task_name", "duration", "lang"},
            )
            self.assertNotIn("text", RecordingParquetFile.last_requested_columns)
            self.assertNotIn("audio", RecordingParquetFile.last_requested_columns)
            self.assertNotIn("audio_filepath", RecordingParquetFile.last_requested_columns)
            self.assertNotIn("speaker_hmacs", audit._safe_split_summary(result, 4))

    def test_access_review_gate_is_required_before_any_import_or_network(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(PermissionError, "personally review and accept"):
                audit.run_audit(
                    hf_token="",
                    hmac_secret=b"test-hmac-secret-at-least-32-bytes",
                    reviewed_access=False,
                    output_path=Path(directory) / "summary.json",
                )

    def test_short_hmac_key_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "at least 32"):
                audit.run_audit(
                    hf_token="test-token",
                    hmac_secret=b"short",
                    reviewed_access=True,
                    output_path=Path(directory) / "summary.json",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
