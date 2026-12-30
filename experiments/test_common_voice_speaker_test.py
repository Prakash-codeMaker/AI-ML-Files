import unittest

from run_common_voice_speaker_test import (
    paired_speaker_bootstrap,
    select_balanced_rows,
    score_pair,
)


class CommonVoiceSpeakerTest(unittest.TestCase):
    def test_selection_is_deterministic_and_balanced(self):
        rows = []
        for speaker_index in range(35):
            for clip_index in range(3):
                rows.append({
                    "client_id": f"speaker-{speaker_index}",
                    "path": f"common_voice_{speaker_index}_{clip_index}.mp3",
                    "sentence": f"Reference {speaker_index} {clip_index}",
                })
        a = select_balanced_rows(rows, "assamese", seed=20261230)
        b = select_balanced_rows(rows, "assamese", seed=20261230)
        self.assertEqual([x["_filename"] for x in a], [x["_filename"] for x in b])
        self.assertEqual(len({x["_speaker_id"] for x in a}), 30)
        self.assertEqual(len(a), 60)
        self.assertLessEqual(max(sum(x["_speaker_id"] == s for x in a) for s in {x["_speaker_id"] for x in a}), 2)

    def test_selection_caps_single_speaker_influence(self):
        rows = []
        for clip_index in range(300):
            rows.append({
                "client_id": "dominant",
                "path": f"dominant_{clip_index}.mp3",
                "sentence": "A sample sentence",
            })
        for speaker_index in range(1, 35):
            rows.append({
                "client_id": f"speaker-{speaker_index}",
                "path": f"single_{speaker_index}.mp3",
                "sentence": "Another sample",
            })
        selected = select_balanced_rows(rows, "odia", seed=7)
        counts = {}
        for row in selected:
            counts[row["_speaker_id"]] = counts.get(row["_speaker_id"], 0) + 1
        self.assertEqual(len(counts), 30)
        self.assertLessEqual(max(counts.values()), 2)

    def test_expanded_sample_can_use_all_available_low_resource_speakers(self):
        rows = []
        for speaker_index in range(37):
            for clip_index in range(2):
                rows.append({
                    "client_id": f"speaker-{speaker_index}",
                    "path": f"cv_{speaker_index}_{clip_index}.mp3",
                    "sentence": "A common voice reference",
                })
        selected = select_balanced_rows(
            rows, "assamese", speaker_count=37, clips_per_speaker=2, seed=20261231,
        )
        self.assertEqual(len({x["_speaker_id"] for x in selected}), 37)
        self.assertEqual(len(selected), 74)

    def test_score_pair_is_nonnegative(self):
        result = score_pair("নমস্কাৰ", "নমস্কাৰ")
        self.assertEqual(result["wer_errors"], 0)
        self.assertEqual(result["cer_errors"], 0)

    def test_paired_bootstrap_returns_cluster_interval(self):
        base, candidate = [], []
        for language in ("assamese", "odia"):
            for speaker in range(3):
                for clip in range(2):
                    key = f"{language}-{speaker}-{clip}"
                    base.append({
                        "language": language, "speaker_id": str(speaker),
                        "audio_sha256": key, "wer_errors": 2, "wer_units": 10,
                    })
                    candidate.append({
                        "language": language, "speaker_id": str(speaker),
                        "audio_sha256": key, "wer_errors": 1, "wer_units": 10,
                    })
        result = paired_speaker_bootstrap(base, candidate, replicates=100, seed=9)
        self.assertEqual(result["unit"].split(";")[0], "speaker cluster, resampled within language")
        self.assertAlmostEqual(result["macro_WER_improvement_pp_95_ci"][0], 10.0)
        self.assertAlmostEqual(result["macro_WER_improvement_pp_95_ci"][1], 10.0)


if __name__ == "__main__":
    unittest.main()
