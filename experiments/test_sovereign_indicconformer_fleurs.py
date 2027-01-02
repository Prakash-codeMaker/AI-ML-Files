from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_indic_competitors import tinyasr_pack_for_language
from benchmark_sovereign_vs_indicconformer_fleurs import (
    DATASET_ID,
    DATASET_REVISION,
    LANGUAGES,
    SAMPLE_RATE,
    extract_nemo_transcript,
    read_audio_object,
    speaker_digest,
)


class IndicConformerFleursContractTests(unittest.TestCase):
    def test_protocol_is_pinned_and_covers_four_languages(self):
        self.assertEqual(DATASET_ID, "google/fleurs")
        self.assertEqual(DATASET_REVISION, "70bb2e84b976b7e960aa89f1c648e09c59f894dd")
        self.assertEqual(set(LANGUAGES), {"as", "bn", "hi", "or"})

    def test_hindi_uses_its_own_tinyasr_pack(self):
        self.assertEqual(tinyasr_pack_for_language("hi"), "hi-mr-ur")
        self.assertEqual(tinyasr_pack_for_language("as"), "gu-bn-pa-si-or-as")

    def test_speaker_digest_is_deterministic_and_language_scoped(self):
        key = b"synthetic-hmac-key-for-tests-only-0123456789"
        a = speaker_digest("as", "speaker-17", key)
        b = speaker_digest("as", "speaker-17", key)
        c = speaker_digest("bn", "speaker-17", key)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 64)

    def test_audio_decoder_resamples_to_mono_16khz(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.wav"
            source_rate = 8000
            t = np.arange(source_rate, dtype=np.float32) / source_rate
            signal = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            sf.write(path, signal, source_rate, subtype="PCM_16")
            audio = read_audio_object({"bytes": path.read_bytes(), "path": None})
            self.assertEqual(audio.dtype, np.float32)
            self.assertEqual(audio.ndim, 1)
            self.assertEqual(len(audio), SAMPLE_RATE)
            self.assertTrue(np.isfinite(audio).all())

    def test_nemo_ctc_tuple_is_unwrapped_to_hypothesis_text(self):
        class Hypothesis:
            text = " नमस्ते "

        self.assertEqual(
            extract_nemo_transcript(([Hypothesis()], [Hypothesis()])),
            "नमस्ते",
        )
        self.assertEqual(
            extract_nemo_transcript({"text": "  नमस्ते  "}),
            "नमस्ते",
        )
        self.assertEqual(extract_nemo_transcript(([], [])), "")

    def test_invalid_audio_object_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "not a mapping"):
            read_audio_object(None)
        with self.assertRaisesRegex(ValueError, "no readable bytes or path"):
            read_audio_object({"bytes": None, "path": None})


if __name__ == "__main__":
    unittest.main(verbosity=2)
