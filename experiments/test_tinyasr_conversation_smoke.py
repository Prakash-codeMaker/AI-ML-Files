import unittest

import run_tinyasr_conversation_smoke as smoke


class TinyASRConversationSmokeTests(unittest.TestCase):
    def test_dataset_is_pinned_and_covers_four_tinyasr_indic_languages(self):
        self.assertEqual(len(smoke.DATASET_REVISION), 40)
        self.assertEqual(smoke.DATASET_LICENSE, "CC-BY-4.0")
        self.assertEqual(
            set(smoke.LANGUAGE_FILES),
            {"assamese", "bengali", "hindi", "odia"},
        )
        self.assertEqual(
            sum(x["valid_segments"] for x in smoke.LANGUAGE_FILES.values()),
            41,
        )

    def test_conversation_rows_skip_missing_timestamps(self):
        rows = [
            {
                "language": "Assamese",
                "recording_id": "REC-A",
                "segment_id": "SEG-1",
                "speaker_id": "SPK_01",
                "transcript": "নমস্কাৰ",
                "start_seconds": 0.0,
                "end_seconds": 1.5,
            },
            {
                "language": "Hindi",
                "recording_id": "REC-H",
                "segment_id": "SEG-2",
                "speaker_id": "SPK_01",
                "transcript": "नमस्ते",
                "start_seconds": 1.5,
                "end_seconds": None,
            },
            {
                "language": "Bengali",
                "recording_id": "REC-B",
                "segment_id": "SEG-3",
                "speaker_id": "SPK_01",
                "transcript": "",
                "start_seconds": 0.0,
                "end_seconds": 1.0,
            },
        ]
        valid, skipped = smoke.select_valid_rows(rows)
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0]["language_key"], "assamese")
        self.assertEqual(skipped["hindi:missing_timestamp"], 1)
        self.assertEqual(skipped["bengali:empty_transcript"], 1)

    def test_scoring_uses_native_letters_numbers_and_marks(self):
        self.assertEqual(smoke.normalize_text("  HELLO, World! "), "hello world")
        score = smoke.score_pair("hello world", "hello word")
        self.assertEqual(score["wer_errors"], 1)
        self.assertEqual(score["wer_units"], 2)
        self.assertEqual(score["cer_errors"], 1)
        self.assertEqual(score["cer_units"], len("hello world"))

    def test_dataset_row_selector_ignores_unrelated_languages(self):
        rows = [
            {
                "language": "Gujarati",
                "transcript": "નમસ્તે",
                "start_seconds": 0.0,
                "end_seconds": 1.0,
            },
            {
                "language": "Odia",
                "recording_id": "REC-O",
                "segment_id": "SEG-1",
                "speaker_id": "SPK_02",
                "transcript": "ନମସ୍କାର",
                "start_seconds": 0.0,
                "end_seconds": 1.0,
            },
        ]
        valid, skipped = smoke.select_valid_rows(rows)
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0]["language_key"], "odia")
        self.assertEqual(skipped, {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
