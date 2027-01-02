from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
from prepare_rural_bhojpuri import convert_rows


def make_wav(duration: float = 1.0, sample_rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    frames = int(duration * sample_rate)
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * frames)
    return buffer.getvalue()


def make_row(
    speaker: str,
    text: str,
    *,
    duration: float = 1.0,
    chunk_metadata: float | None = None,
    district: str = "Bhojpur",
    scenario: str = "Extempore",
) -> dict:
    return {
        "speaker_id": speaker,
        "text": text,
        "verbatim": "[{'start': 0, 'end': 100, 'text': 'long recording transcript'}]",
        "audio_path": {"bytes": make_wav(duration), "path": None},
        "audio_chunk_duration": duration if chunk_metadata is None else chunk_metadata,
        "audio_raw_duration": 100.0,
        "audio_segmented_duration": 25.0,
        "district": district,
        "scenario": scenario,
        "task_name": "daily_life",
    }


class RuralBhojpuriExportTests(unittest.TestCase):
    def test_chunk_text_is_used_not_recording_level_verbatim(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                make_row("speaker-a", "भोजपुरी खंड वाक्य"),
                make_row("speaker-a", "दूसर खंड वाक्य", duration=1.1, scenario="Read"),
            ]
            inventory = convert_rows(rows, root)
            manifest = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
            metadata = [json.loads(line) for line in (root / "metadata.jsonl").read_text().splitlines()]
            self.assertEqual(inventory["accepted_rows"], 2)
            self.assertEqual(inventory["transcript_field"], "text")
            self.assertEqual(inventory["unique_speakers"], 1)
            self.assertEqual([row["text"] for row in manifest], ["भोजपुरी खंड वाक्य", "दूसर खंड वाक्य"])
            self.assertTrue(all(row["lang"] == "bho" for row in manifest))
            self.assertTrue(all(row["speaker_id"] == "speaker-a" for row in manifest))
            self.assertAlmostEqual(manifest[0]["duration"], 1.0, places=4)
            self.assertAlmostEqual(manifest[1]["duration"], 1.1, places=4)
            self.assertEqual(metadata[0]["audio_raw_duration_metadata"], 100.0)
            self.assertTrue((root / manifest[0]["audio_filepath"]).is_file())

    def test_recording_level_transcripts_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inventory = convert_rows([make_row("speaker-a", "छोट वाक्य")], root, transcript_field="verbatim")
            self.assertEqual(inventory["accepted_rows"], 0)
            self.assertEqual(inventory["rejected_rows"], 1)
            self.assertIn("recording-level text", (root / "rejects.csv").read_text())

    def test_audio_duration_metadata_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inventory = convert_rows(
                [make_row("speaker-a", "वाक्य", duration=1.0, chunk_metadata=20.0)],
                root,
            )
            self.assertEqual(inventory["accepted_rows"], 0)
            self.assertEqual(inventory["rejected_rows"], 1)
            self.assertIn("audio_chunk_duration mismatch", (root / "rejects.csv").read_text())

    def test_missing_speaker_is_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inventory = convert_rows([make_row("", "वाक्य")], root)
            self.assertEqual(inventory["accepted_rows"], 0)
            self.assertEqual(inventory["rejected_rows"], 1)
            self.assertIn("missing speaker_id", (root / "rejects.csv").read_text())

    def test_max_samples_limits_successful_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [make_row(f"speaker-{i}", f"वाक्य {i}", duration=1.0 + i * 0.1) for i in range(5)]
            inventory = convert_rows(rows, root, max_samples=2)
            self.assertEqual(inventory["accepted_rows"], 2)


if __name__ == "__main__":
    unittest.main()
