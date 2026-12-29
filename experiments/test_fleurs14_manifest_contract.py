import hashlib
import json
import tempfile
import unittest

import numpy as np
from pathlib import Path

from prepare_fleurs14_manifest import (
    _load_exclusion_ledger,
    _audio_filename,
    is_excluded_source_audio,
    source_audio_sha256,
    source_audio_identity,
)
from fleurs14_manifest_contract import (
    ALLOWED_SPLITS,
    DATASET_ID,
    DATASET_REVISION,
    FLEURS14_CONFIGS,
    language_key,
    validate_row,
    validate_split,
)


def row():
    return {
        "id": 17,
        "audio": {"array": [0.0, 0.1, -0.1], "sampling_rate": 16000, "bytes": b"source-audio"},
        "transcription": "नमस्ते",
    }


class Fleurs14ContractTests(unittest.TestCase):
    def test_staged_wav_filename_avoids_sanitization_collisions(self):
        self.assertEqual(_audio_filename(0, "clip/1"), "00000_clip_1.wav")
        self.assertEqual(_audio_filename(1, "clip?1"), "00001_clip_1.wav")
        self.assertNotEqual(_audio_filename(0, "clip/1"), _audio_filename(1, "clip?1"))

    def test_pinned_dataset_and_fourteen_language_allowlist(self):
        self.assertEqual(DATASET_ID, "google/fleurs")
        self.assertEqual(DATASET_REVISION, "70bb2e84b976b7e960aa89f1c648e09c59f894dd")
        self.assertEqual(len(FLEURS14_CONFIGS), 14)
        self.assertEqual(language_key("as_in"), "as")
        self.assertEqual(language_key("or_in"), "or")
        self.assertEqual(language_key("ur_pk"), "ur")

    def test_only_train_and_validation_are_allowed(self):
        self.assertEqual(ALLOWED_SPLITS, {"train", "validation"})
        self.assertEqual(validate_split("train"), "train")
        self.assertEqual(validate_split("validation"), "validation")
        with self.assertRaisesRegex(ValueError, "test split is locked"):
            validate_split("test")

    def test_row_contract_emits_nemo_language_key(self):
        checked = validate_row(row(), "as_in", "train")
        self.assertEqual(checked["language"], "as")
        self.assertEqual(checked["text"], "नमस्ते")
        self.assertEqual(checked["sampling_rate"], 16000)

    def test_row_must_have_transcript_and_audio(self):
        missing_text = row()
        missing_text["transcription"] = ""
        with self.assertRaises(ValueError):
            validate_row(missing_text, "as_in", "train")
        missing_audio = row()
        del missing_audio["audio"]
        with self.assertRaises(ValueError):
            validate_row(missing_audio, "as_in", "train")

    def test_unknown_configs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "not in the 14-language allowlist"):
            language_key("en_us")

    def test_source_hash_uses_original_bytes_not_resampled_waveform(self):
        audio = {"bytes": b"original-source", "array": [0.0, 0.1], "sampling_rate": 16000}
        self.assertEqual(source_audio_sha256(audio), hashlib.sha256(b"original-source").hexdigest())

    def test_source_hash_can_use_pinned_local_audio_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.flac"
            path.write_bytes(b"original-file-bytes")
            self.assertEqual(
                source_audio_sha256({"path": str(path)}),
                hashlib.sha256(b"original-file-bytes").hexdigest(),
            )

    def test_source_identity_uses_labelled_waveform_fallback_for_unreadable_archive_path(self):
        waveform = np.asarray([0.0, 0.1, -0.1], dtype=np.float32)
        digest, kind = source_audio_identity(
            {
                "path": "relative-archive-audio.wav",
                "array": waveform,
                "sampling_rate": 16000,
            },
            fallback_waveform=waveform,
        )
        expected = hashlib.sha256(
            np.ascontiguousarray(waveform, dtype=np.float32).tobytes()
        ).hexdigest()
        self.assertEqual(digest, expected)
        self.assertEqual(kind, "normalized_16khz_waveform")

    def test_source_hash_fails_closed_without_original_bytes_or_path(self):
        with self.assertRaisesRegex(ValueError, "neither original bytes nor a source path"):
            source_audio_sha256({"array": [0.0, 0.1], "sampling_rate": 16000})

    def test_exclusion_ledger_checks_pinned_dataset_and_normalizes_hashes(self):
        digest = "a" * 64
        document = {
            "schema_version": "1.0",
            "dataset_id": DATASET_ID,
            "dataset_revision": DATASET_REVISION,
            "validation_exposed_audio_hashes_by_language": {"as": [digest]},
            "publisher_test_exposed_audio_sha256_by_language": {"or": ["b" * 64]},
            "validation_exposed_audio_hashes_global": [digest],
            "publisher_test_exposed_audio_sha256_global": ["b" * 64],
        }
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.json"
            ledger_path.write_text(json.dumps(document), encoding="utf-8")
            ledger, validation, publisher_test, validation_global, publisher_test_global = _load_exclusion_ledger(ledger_path)
        self.assertEqual(ledger["schema_version"], "1.0")
        self.assertEqual(validation["as"], {digest})
        self.assertEqual(publisher_test["or"], {"b" * 64})
        self.assertEqual(validation_global, {digest})
        self.assertEqual(publisher_test_global, {"b" * 64})

    def test_legacy_waveform_hash_is_also_excluded(self):
        waveform_hash = "9" * 64
        self.assertEqual(
            is_excluded_source_audio(
                "8" * 64, waveform_hash, {waveform_hash}, set()
            ),
            "previous_validation",
        )

    def test_cross_language_global_hashes_are_excluded(self):
        validation_hash = "a" * 64
        publisher_test_hash = "b" * 64
        self.assertEqual(
            is_excluded_source_audio(
                validation_hash, "e" * 64, set(), set(),
                {validation_hash}, {publisher_test_hash}
            ),
            "previous_validation",
        )
        self.assertEqual(
            is_excluded_source_audio(
                "f" * 64, publisher_test_hash, set(), set(),
                {validation_hash}, {publisher_test_hash}
            ),
            "publisher_test",
        )

    def test_validation_and_publisher_test_hashes_are_both_excluded(self):
        validation_hash = "c" * 64
        test_hash = "d" * 64
        self.assertEqual(
            is_excluded_source_audio(validation_hash, "f" * 64, {validation_hash}, {test_hash}),
            "previous_validation",
        )
        self.assertEqual(
            is_excluded_source_audio(test_hash, "f" * 64, {validation_hash}, {test_hash}),
            "publisher_test",
        )
        self.assertIsNone(is_excluded_source_audio("e" * 64, "f" * 64, {validation_hash}, {test_hash}))


if __name__ == "__main__":
    unittest.main()
