from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from sovereign_asr.engine import (
    LANGUAGE_NAMES,
    TARGET_SAMPLE_RATE,
    extract_transcript,
    list_languages,
    load_audio_16khz_mono,
    validate_language,
)


class EngineUtilityTests(unittest.TestCase):
    def test_all_22_language_codes_are_present(self):
        self.assertEqual(len(LANGUAGE_NAMES), 22)
        self.assertEqual(len(list_languages()), 22)

    def test_validate_language_normalizes_case(self):
        self.assertEqual(validate_language(" HI "), "hi")

    def test_validate_language_rejects_unknown_code(self):
        with self.assertRaises(ValueError):
            validate_language("xx")

    def test_extract_transcript_accepts_string(self):
        self.assertEqual(extract_transcript("  নমস্কার  "), "নমস্কার")

    def test_extract_transcript_accepts_sequence(self):
        self.assertEqual(extract_transcript(["hello", "world"]), "hello world")

    def test_extract_transcript_accepts_text_mapping(self):
        self.assertEqual(extract_transcript({"text": "નમસ્તે"}), "નમસ્તે")

    def test_extract_transcript_rejects_tensor_like_unknown(self):
        with self.assertRaises(TypeError):
            extract_transcript(object())

    def test_load_audio_mixes_channels_and_resamples(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stereo.wav"
            samples = np.zeros((8000, 2), dtype=np.float32)
            samples[:, 0] = 0.25
            samples[:, 1] = 0.75
            sf.write(path, samples, 8000)
            mono, duration = load_audio_16khz_mono(path)
            self.assertEqual(mono.dtype, np.float32)
            self.assertEqual(len(mono), 16000)
            self.assertEqual(duration, 1.0)
            self.assertAlmostEqual(float(np.mean(mono)), 0.5, places=3)
            self.assertEqual(TARGET_SAMPLE_RATE, 16000)

    def test_missing_audio_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_audio_16khz_mono("missing-file.wav")


if __name__ == "__main__":
    unittest.main()
