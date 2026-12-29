import unittest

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
        "audio": {"array": [0.0, 0.1, -0.1], "sampling_rate": 16000},
        "transcription": "नमस्ते",
    }


class Fleurs14ContractTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
