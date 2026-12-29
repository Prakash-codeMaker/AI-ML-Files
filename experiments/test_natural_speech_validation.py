import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

import run_natural_speech_validation as pilot


class NaturalSpeechPilotTests(unittest.TestCase):
    def _write_fixture(self, root: Path):
        audio_dir = root / "audio"
        audio_dir.mkdir()
        rows = []
        examples = [
            ("Assamese", "assamese", "নমস্কাৰ hello"),
            ("Bengali", "bengali", "হ্যালো payment"),
            ("Hindi", "hindi", "नमस्ते please"),
            ("Odia", "odia", "ନମସ୍କାର service"),
        ]
        sample_rate = 48000
        audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(sample_rate) / sample_rate)).astype(np.float32)
        for index, (display, language, transcript) in enumerate(examples, 1):
            sf.write(audio_dir / f"{display}.wav", audio, sample_rate, subtype="PCM_16")
            rows.append({
                "segment_id": f"SEG-{index:03d}",
                "recording_id": f"REC-{language.upper()}-001",
                "audio_file": f"audio/{display}.wav",
                "language": display,
                "speaker_id": f"SPK_{index}",
                "start_seconds": 0.1,
                "end_seconds": 0.9,
                "duration_seconds": 0.8,
                "transcript": transcript,
            })
        metadata = root / "metadata.jsonl"
        metadata.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        return metadata, audio_dir

    def test_metadata_crop_and_resample_all_four_languages(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata, audio_dir = self._write_fixture(root)
            samples, manifest = pilot.prepare_segments(metadata, audio_dir.parent)

        self.assertEqual(set(samples), set(pilot.TARGET_LANGUAGES))
        for language in pilot.TARGET_LANGUAGES:
            self.assertEqual(len(samples[language]), 1)
            self.assertEqual(samples[language][0]["audio"].dtype, np.float32)
            self.assertEqual(samples[language][0]["audio"].ndim, 1)
            self.assertEqual(len(samples[language][0]["audio"]), 12800)
            self.assertEqual(samples[language][0]["audio_seconds"], 0.8)
            self.assertEqual(manifest["target_language_stats"][language]["segments"], 1)
            self.assertEqual(manifest["target_language_stats"][language]["source_sample_rates"], [48000])
            self.assertEqual(manifest["target_language_stats"][language]["source_channel_counts"], [1])
            self.assertEqual(
                manifest["target_language_stats"][language]["code_switched_reference_segments"], 1
            )

    def test_metadata_rejects_bad_audio_path_and_does_not_keep_invalid_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata, audio_dir = self._write_fixture(root)
            rows = [json.loads(line) for line in metadata.read_text(encoding="utf-8").splitlines()]
            rows[0]["audio_file"] = "audio/not-assamese.wav"
            metadata.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Unexpected audio path"):
                pilot.prepare_segments(metadata, audio_dir)

    def test_prediction_artifacts_exclude_transcripts_and_speaker_fields(self):
        sample = {
            "segment_id": "SEG-001",
            "recording_id": "REC-ASM-001",
            "speaker_id": "SPK_01",
            "transcript": "private source transcript",
            "audio_sha256": "a" * 64,
            "source_audio_sha256": "b" * 64,
            "audio_seconds": 0.8,
            "code_switched": True,
        }
        row = pilot._prediction_row(
            "sravaani15_gguf_q8", "assamese", sample,
            "private ASR hypothesis", 0.2,
        )
        for forbidden in ("transcript", "hypothesis", "speaker_id", "speaker_gender", "speaker_region"):
            self.assertNotIn(forbidden, row)
        self.assertTrue(row["reference_has_latin_script"])
        self.assertEqual(row["audio_sha256"], "a" * 64)

    def test_dataset_revisions_are_pinned_and_targets_are_explicit(self):
        self.assertEqual(len(pilot.DATASET_REVISION), 40)
        self.assertEqual(len(pilot.DATASET_AUDIO_REVISION), 40)
        self.assertEqual(len(pilot.TARGET_LANGUAGES), 4)
        self.assertEqual(
            pilot.DATASET_ID,
            "eQOURSE/multilingual-speech",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
