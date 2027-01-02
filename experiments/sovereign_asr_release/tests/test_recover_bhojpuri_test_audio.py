from __future__ import annotations

import io
import unittest
import wave

from experiments.sovereign_asr_release.recover_bhojpuri_test_audio import (
    duration_matches,
    row_audio_url,
    wav_duration,
)


def make_wav(frames: int = 16000, sample_rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(b"\x00\x00" * frames)
    return buffer.getvalue()


class RecoverBhojpuriAudioTests(unittest.TestCase):
    def test_row_audio_url_from_dataset_viewer_list(self) -> None:
        self.assertEqual(
            row_audio_url({"audio_path": [{"src": "https://example.test/audio.wav", "type": "audio/wav"}]}),
            "https://example.test/audio.wav",
        )

    def test_row_audio_url_from_dataset_viewer_object(self) -> None:
        self.assertEqual(
            row_audio_url({"audio_path": {"src": "https://example.test/audio.wav"}}),
            "https://example.test/audio.wav",
        )

    def test_duration_match_uses_one_percent_or_quarter_second_tolerance(self) -> None:
        self.assertTrue(duration_matches(10.0, 10.1))
        self.assertTrue(duration_matches(10.0, 10.24))
        self.assertFalse(duration_matches(10.0, 10.3))

    def test_wav_duration_reads_container_header(self) -> None:
        self.assertAlmostEqual(wav_duration(make_wav(frames=16000)), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
