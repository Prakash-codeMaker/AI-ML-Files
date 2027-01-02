from __future__ import annotations

import io
import json
import sys
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from preflight_indicvoices_raw_archives import PreflightError, TOTAL_BYTES, inspect_archive


def wav_bytes(seconds: float = 2.0, sample_rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    frames = int(seconds * sample_rate)
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * frames)
    return buffer.getvalue()


def annotation(speaker_id: str, end: float = 1.5) -> bytes:
    value = {
        "speaker_id": speaker_id,
        "verbatim": [{"start": 0.1, "end": end, "speaker_id": 0, "text": "नमस्ते"}],
        "normalized": [{"start": 0.1, "end": end, "text": "नमस्ते"}],
    }
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def write_tar(path: Path, members: list[tuple[str, bytes]]) -> None:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in members:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))


class IndicVoicesRawArchivePreflightTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.archive = self.root / "valid.tgz"

    def tearDown(self):
        self.tmp.cleanup()

    def test_aggregate_report_only_and_sample_audio_decodes(self):
        write_tar(self.archive, [
            ("Assamese/v1/valid/record_a.wav", wav_bytes()),
            ("Assamese/v1/valid/record_a.json", annotation("speaker-private-a")),
            ("Assamese/v1/valid/record_b.wav", wav_bytes()),
            ("Assamese/v1/valid/record_b.json", annotation("speaker-private-b", 1.0)),
        ])
        result = inspect_archive(str(self.archive), "assamese", sample_audio_count=1)
        self.assertEqual(result["recordings_with_annotations"], 2)
        self.assertEqual(result["recordings_with_audio"], 2)
        self.assertEqual(result["paired_recordings"], 2)
        self.assertEqual(result["segment_count"], 2)
        self.assertEqual(result["distinct_speaker_count_aggregate"], 2)
        self.assertEqual(result["audio_sample_count_decoded"], 1)
        self.assertEqual(result["decoded_sample_audio"]["sample_rates_hz"], [16000])
        self.assertFalse(result["raw_identifiers_or_transcript_values_emitted"])
        report = json.dumps(result)
        self.assertNotIn("speaker-private-a", report)
        self.assertNotIn("नमस्ते", report)
        self.assertNotIn("record_a", report)

    def test_annotation_without_audio_is_rejected(self):
        write_tar(self.archive, [("Assamese/v1/valid/record.json", annotation("speaker-a"))])
        with self.assertRaisesRegex(PreflightError, "pairing mismatch"):
            inspect_archive(str(self.archive), "assamese", sample_audio_count=1)

    def test_audio_without_annotation_is_rejected(self):
        write_tar(self.archive, [("Assamese/v1/valid/record.wav", wav_bytes())])
        with self.assertRaisesRegex(PreflightError, "pairing mismatch"):
            inspect_archive(str(self.archive), "assamese", sample_audio_count=1)

    def test_invalid_segment_timing_is_rejected(self):
        bad = json.loads(annotation("speaker-a"))
        bad["verbatim"][0]["end"] = 0.0
        write_tar(self.archive, [
            ("Assamese/v1/valid/record.wav", wav_bytes()),
            ("Assamese/v1/valid/record.json", json.dumps(bad).encode()),
        ])
        with self.assertRaisesRegex(PreflightError, "invalid segment time range"):
            inspect_archive(str(self.archive), "assamese", sample_audio_count=1)

    def test_annotation_segment_cannot_exceed_decoded_audio_duration(self):
        write_tar(self.archive, [
            ("Assamese/v1/valid/record.wav", wav_bytes(seconds=1.0)),
            ("Assamese/v1/valid/record.json", annotation("speaker-a", 1.8)),
        ])
        with self.assertRaisesRegex(PreflightError, "exceeds paired recording duration"):
            inspect_archive(str(self.archive), "assamese", sample_audio_count=1)

    def test_path_traversal_is_rejected_before_extraction(self):
        write_tar(self.archive, [("../../outside.txt", b"not safe")])
        with self.assertRaisesRegex(PreflightError, "path with backslash|parent-traversal"):
            inspect_archive(str(self.archive), "assamese", sample_audio_count=1)

    def test_unexpected_archive_member_extension_is_rejected(self):
        write_tar(self.archive, [("Assamese/v1/valid/notes.txt", b"unexpected")])
        with self.assertRaisesRegex(PreflightError, "unexpected archive member extension"):
            inspect_archive(str(self.archive), "assamese", sample_audio_count=1)

    def test_four_allowlisted_valid_archives_are_under_one_gib(self):
        self.assertLess(TOTAL_BYTES, 1_000_000_000)
        self.assertEqual(TOTAL_BYTES, 928_416_880)


if __name__ == "__main__":
    unittest.main(verbosity=2)
