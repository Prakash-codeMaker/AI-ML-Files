import unittest

from experiments.sovereign_asr_release.fetch_frozen_bhojpuri_test_audio import (
    build_speaker_filter_clause,
    chunks,
)


class SpeakerFilterClauseTests(unittest.TestCase):
    def test_builds_exact_or_predicate(self):
        self.assertEqual(
            build_speaker_filter_clause(["S2", "S1"]),
            '"speaker_id"=\'S1\' OR "speaker_id"=\'S2\'',
        )

    def test_escapes_single_quotes(self):
        self.assertEqual(
            build_speaker_filter_clause(["S\'425"]),
            '"speaker_id"=\'S\'\'425\'',
        )

    def test_rejects_empty_speaker_list(self):
        with self.assertRaises(ValueError):
            build_speaker_filter_clause([])

    def test_deduplicates_and_sorts_ids(self):
        self.assertEqual(
            build_speaker_filter_clause(["S2", "S1", "S2"]),
            '"speaker_id"=\'S1\' OR "speaker_id"=\'S2\'',
        )

    def test_chunks_are_bounded(self):
        self.assertEqual(chunks(["a", "b", "c", "d", "e"], 2), [["a", "b"], ["c", "d"], ["e"]])

    def test_rejects_non_positive_chunk_size(self):
        with self.assertRaises(ValueError):
            chunks(["a"], 0)


if __name__ == "__main__":
    unittest.main()
