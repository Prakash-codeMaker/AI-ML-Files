from __future__ import annotations

import json
import tempfile
import unittest
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
from prepare_rural_bhojpuri import convert_rows


class RuralBhojpuriExportTests(unittest.TestCase):
    def test_stream_rows_to_itdb_manifest_and_inventory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {
                    "speaker_id": "speaker-a",
                    "verbatim": "भोजपुरी वाक्य",
                    "audio_path": {"bytes": b"RIFFfakewav-a", "path": None},
                    "audio_chunk_duration": 4.2,
                    "district": "Bihar",
                    "scenario": "Extempore",
                },
                {
                    "speaker_id": "speaker-a",
                    "verbatim": "दूसर वाक्य",
                    "audio_path": {"bytes": b"RIFFfakewav-b", "path": None},
                    "audio_chunk_duration": 5.1,
                    "district": "Bihar",
                    "scenario": "Read",
                },
            ]
            inventory = convert_rows(rows, root)
            manifest = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines()]
            self.assertEqual(inventory["accepted_rows"], 2)
            self.assertEqual(inventory["unique_speakers"], 1)
            self.assertTrue(all(row["lang"] == "bho" for row in manifest))
            self.assertTrue(all(row["speaker_id"] == "speaker-a" for row in manifest))
            self.assertTrue((root / manifest[0]["audio_filepath"]).is_file())

    def test_missing_speaker_or_transcript_is_quarantined(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {
                    "speaker_id": "",
                    "verbatim": "वाक्य",
                    "audio_path": {"bytes": b"RIFFfakewav", "path": None},
                    "audio_chunk_duration": 1.0,
                },
            ]
            inventory = convert_rows(rows, root)
            self.assertEqual(inventory["accepted_rows"], 0)
            self.assertEqual(inventory["rejected_rows"], 1)
            self.assertIn("missing speaker_id", (root / "rejects.csv").read_text())

    def test_max_samples_limits_successful_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [
                {
                    "speaker_id": f"speaker-{i}",
                    "verbatim": f"বাক্য {i}",
                    "audio_path": {"bytes": b"RIFF" + bytes([i]) + b"wav",
                                   "path": None},
                    "audio_chunk_duration": 1.0,
                } for i in range(5)
            ]
            inventory = convert_rows(rows, root, max_samples=2)
            self.assertEqual(inventory["accepted_rows"], 2)


if __name__ == "__main__":
    unittest.main()
