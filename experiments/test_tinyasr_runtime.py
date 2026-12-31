import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path

import tinyasr_runtime as runtime


class TinyASRRuntimeTests(unittest.TestCase):
    def test_model_and_runtime_revisions_are_immutable_commits(self):
        self.assertEqual(len(runtime.TINYASR_REVISION), 40)
        self.assertEqual(len(runtime.TINYASR_LIBRARY_REVISION), 40)
        self.assertEqual(runtime.TINYASR_RUNTIME_LICENSE, "Apache-2.0")
        self.assertIn("GPL-3.0-or-later", runtime.TINYASR_MODEL_LICENSE_STATUS)
        self.assertIn("Apache-2.0", runtime.TINYASR_MODEL_LICENSE_STATUS)
        self.assertEqual(len(runtime.VAD_ARCHIVE_SHA256), 64)

    def test_four_fleurs_languages_map_to_pinned_packs(self):
        expected = {
            "assamese": ("as", "gu-bn-pa-si-or-as.tzf.gz"),
            "bengali": ("bn", "bn.tzf.gz"),
            "hindi": ("hi", "hi-mr-ur.tzf.gz"),
            "odia": ("or", "gu-bn-pa-si-or-as.tzf.gz"),
        }
        for language, route in expected.items():
            self.assertEqual(runtime.tinyasr_pack_for_language(language), {
                "language_code": route[0], "pack": route[1],
            })
        self.assertEqual(
            len({runtime.tinyasr_pack_for_language(x)["pack"] for x in expected}),
            3,
        )

    def test_unknown_language_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "does not cover"):
            runtime.tinyasr_pack_for_language("sanskrit")

    def test_pack_manifest_hashes_are_well_formed(self):
        for info in runtime.PACKS.values():
            digest = info["archive_sha256"]
            self.assertEqual(len(digest), 64)
            self.assertTrue(all(ch in "0123456789abcdef" for ch in digest))

    def test_unpack_verified_checks_compressed_archive_and_records_runtime_hash(self):
        payload = b"tinyasr test pack bytes"
        with tempfile.TemporaryDirectory() as tmp:
            compressed = Path(tmp) / "test.tzf.gz"
            output = Path(tmp) / "test.tzf"
            with gzip.open(compressed, "wb") as handle:
                handle.write(payload)
            expected_archive_hash = runtime.sha256_file(compressed)
            expected_runtime_hash = hashlib.sha256(payload).hexdigest()

            hashes = runtime.unpack_verified(compressed, output, expected_archive_hash)
            self.assertEqual(hashes["archive_sha256"], expected_archive_hash)
            self.assertEqual(hashes["runtime_sha256"], expected_runtime_hash)
            self.assertEqual(output.read_bytes(), payload)

            # The same pinned source archive safely recreates the unpacked file.
            output.write_bytes(b"tampered cache")
            hashes = runtime.unpack_verified(compressed, output, expected_archive_hash)
            self.assertEqual(hashes["runtime_sha256"], expected_runtime_hash)
            self.assertEqual(output.read_bytes(), payload)

    def test_unpack_verified_rejects_corruption_without_leaving_partial_file(self):
        payload = b"unexpected or corrupted model data"
        with tempfile.TemporaryDirectory() as tmp:
            compressed = Path(tmp) / "bad.tzf.gz"
            output = Path(tmp) / "bad.tzf"
            with gzip.open(compressed, "wb") as handle:
                handle.write(payload)
            with self.assertRaisesRegex(ValueError, "archive checksum mismatch"):
                runtime.unpack_verified(compressed, output, "0" * 64)
            self.assertFalse(output.exists())
            self.assertFalse(output.with_name(output.name + ".partial").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
