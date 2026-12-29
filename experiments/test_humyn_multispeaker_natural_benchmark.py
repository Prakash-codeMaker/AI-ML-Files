import json
import unittest

import numpy as np

from run_humyn_multispeaker_natural_benchmark import (
    TARGET_LANGUAGES,
    DATASET_LANGUAGE_CODES,
    balanced_recording_sample,
    parse_timestamp,
    parse_transcript_json,
    _select_recording_segments,
)


class HumynMultiSpeakerNaturalBenchmarkTests(unittest.TestCase):
    def test_dataset_coverage_is_explicitly_three_languages_not_odia(self):
        self.assertEqual(TARGET_LANGUAGES, ("assamese", "bengali", "hindi"))
        self.assertEqual(DATASET_LANGUAGE_CODES, {
            "assamese": "as", "bengali": "bn", "hindi": "hi",
        })
        self.assertNotIn("odia", TARGET_LANGUAGES)

    def test_timestamp_parser_accepts_seconds_and_hms(self):
        self.assertAlmostEqual(parse_timestamp("00:00:02.260"), 2.26)
        self.assertAlmostEqual(parse_timestamp("01:02:03.5"), 3723.5)
        self.assertAlmostEqual(parse_timestamp(1.25), 1.25)
        with self.assertRaises(ValueError):
            parse_timestamp("-1")
        with self.assertRaises(ValueError):
            parse_timestamp("")

    def test_transcript_parser_accepts_json_and_decoded_lists(self):
        items = [{"start": "00:00:00.000", "end": "00:00:01.000",
                  "speaker": "Speaker 1", "text": "Hello"}]
        self.assertEqual(parse_transcript_json(json.dumps(items)), items)
        self.assertEqual(parse_transcript_json(items), items)
        self.assertEqual(parse_transcript_json({"segments": items}), items)

    def test_recording_segment_sampler_balances_local_speakers(self):
        waveform = np.zeros(16_000 * 10, dtype=np.float32)
        segments = []
        for speaker in ("Speaker 1", "Speaker 2"):
            for idx in range(4):
                start = idx * 2.0
                segments.append({
                    "start": f"00:00:{start:06.3f}",
                    "end": f"00:00:{start+1.0:06.3f}",
                    "speaker": speaker,
                    "text": f"utterance {speaker} {idx}",
                })
        chosen = _select_recording_segments(
            segments,
            recording_id="Assamese_1.wav",
            language="assamese",
            waveform=waveform,
            sample_count=4,
            seed=7,
            np=np,
        )
        self.assertEqual(len(chosen), 4)
        self.assertEqual({x["speaker_local"] for x in chosen},
                         {"Speaker 1", "Speaker 2"})
        self.assertTrue(all(x["audio"].ndim == 1 for x in chosen))

    def test_balanced_sampler_requires_two_recordings_per_language(self):
        with self.assertRaisesRegex(ValueError, "at least two distinct two-speaker recordings"):
            balanced_recording_sample({
                "assamese": {"Assamese_1.wav": []},
                "bengali": {"Bengali_1.wav": [], "Bengali_2.wav": []},
                "hindi": {"Hindi_1.wav": [], "Hindi_2.wav": []},
            }, sample_count=2, seed=1)

    def test_balanced_sampler_discards_recordings_without_two_local_speakers(self):
        candidates = {}
        for language in TARGET_LANGUAGES:
            candidates[language] = {
                "one_speaker.wav": [
                    {
                        "language": language,
                        "recording_id": "one_speaker.wav",
                        "speaker_local": "Speaker 1",
                        "audio": np.zeros(1600, dtype=np.float32),
                        "audio_seconds": 0.1,
                        "reference": "single speaker",
                    }
                    for _ in range(5)
                ],
            }
            for recording in ("recording_1.wav", "recording_2.wav"):
                candidates[language][recording] = [
                    {
                        "language": language,
                        "recording_id": recording,
                        "speaker_local": f"Speaker {i % 2 + 1}",
                        "audio": np.zeros(1600, dtype=np.float32),
                        "audio_seconds": 0.1,
                        "reference": f"utterance {i}",
                    }
                    for i in range(6)
                ]
        selected, diagnostics = balanced_recording_sample(candidates, 4, 17)
        for language in TARGET_LANGUAGES:
            self.assertEqual(len(selected[language]), 4)
            self.assertNotIn(
                "one_speaker.wav",
                {item["recording_id"] for item in selected[language]},
            )
            self.assertEqual(diagnostics[language]["available_two_speaker_recordings"], 2)
            self.assertEqual(diagnostics[language]["selected_recording_count"], 2)

    def test_balanced_sampler_round_robins_across_recordings(self):
        candidates = {}
        for language in TARGET_LANGUAGES:
            candidates[language] = {}
            for recording in ("recording_1", "recording_2"):
                candidates[language][recording] = [
                    {
                        "language": language,
                        "recording_id": recording,
                        "speaker_local": f"Speaker {i % 2 + 1}",
                        "audio": np.zeros(1600, dtype=np.float32),
                        "audio_seconds": 0.1,
                        "reference": f"sample {i}",
                    }
                    for i in range(6)
                ]
        selected, diagnostics = balanced_recording_sample(candidates, 4, 2026)
        for language, items in selected.items():
            self.assertEqual(len(items), 4)
            self.assertEqual(
                {x["recording_id"] for x in items},
                {"recording_1", "recording_2"},
            )
            self.assertEqual(diagnostics[language]["selected_recording_count"], 2)
            self.assertEqual(set(diagnostics[language]["clips_per_recording"].values()),
                             {2})


if __name__ == "__main__":
    unittest.main(verbosity=2)
