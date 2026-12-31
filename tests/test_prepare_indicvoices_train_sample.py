from __future__ import annotations

import io
import json
import sys
import tarfile
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import prepare_indicvoices_train_sample as sample  # noqa: E402


def make_wav(marker: int, duration: float = 2.0, rate: int = 8000) -> bytes:
    frames = int(duration * rate)
    payload = bytes([marker]) * frames
    output = io.BytesIO()
    with wave.open(output, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(1)
        handle.setframerate(rate)
        handle.writeframes(payload)
    return output.getvalue()


def add_tar_member(archive: tarfile.TarFile, name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    archive.addfile(info, io.BytesIO(payload))


class PrepareIndicVoicesTrainSampleTests(unittest.TestCase):
    def test_bounded_reader_never_consumes_past_the_limit(self):
        source = io.BytesIO(b"abcdefghij")
        reader = sample.BoundedReader(source, 4)
        self.assertEqual(reader.read(8), b"abcd")
        self.assertEqual(reader.read(), b"")
        self.assertEqual(reader.bytes_read, 4)
        self.assertEqual(source.read(), b"efghij")

    def test_stream_extracts_clip_level_rows_for_keyed_whole_speaker_sample(self):
        tar_bytes = io.BytesIO()
        with tarfile.open(fileobj=tar_bytes, mode="w:gz") as archive:
            for index in range(5):
                stem = f"folder/recording-{index}"
                annotation = {
                    "speaker_id": f"speaker-{index}",
                    "verbatim": [
                        {"start": 0.10, "end": 0.60, "text": "ignored"},
                        {"start": 0.80, "end": 1.50, "text": "ignored"},
                    ],
                    "normalized": [
                        {"text": f"transcript-{index}-one"},
                        {"text": f"transcript-{index}-two"},
                    ],
                }
                raw = json.dumps(annotation).encode("utf-8")
                if index % 2:
                    add_tar_member(archive, stem + ".wav", make_wav(index + 1))
                    add_tar_member(archive, stem + ".json", raw)
                else:
                    add_tar_member(archive, stem + ".json", raw)
                    add_tar_member(archive, stem + ".wav", make_wav(index + 1))
        payload = tar_bytes.getvalue()
        stage = Path(tempfile.mkdtemp(prefix="sovereign-test-"))
        try:
            with patch.object(sample, "verify_headers", return_value=None):
                result = sample.stream_archive(
                    "assamese", io.BytesIO(payload), 200, {}, len(payload),
                    key=b"k" * 32, stage_root=stage, target_speakers=2,
                    max_recordings_per_speaker=1, max_segments_per_language=100,
                    output_budget={"used": 0, "limit": 20 * 1024 * 1024},
                )
            rows = result.pop("rows")
            self.assertEqual(result["speaker_candidates_selected"], 2)
            self.assertEqual(result["speakers_with_usable_clips"], 2)
            self.assertEqual(len({row["speaker_id"] for row in rows}), 2)
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(row["transcript_source"] == "gold" for row in rows))
            self.assertTrue(all(row["dataset_revision_scheme"] == "source-object-manifest-sha1" for row in rows))
            self.assertTrue(all((stage / row["audio_path"]).is_file() for row in rows))
            self.assertTrue(all(row["duration_seconds"] in (0.5, 0.7) for row in rows))
            self.assertTrue(result["prefix_limit_reached"])
        finally:
            import shutil
            shutil.rmtree(stage, ignore_errors=True)

    def test_crop_preserves_exact_pcm_frame_boundaries(self):
        with tempfile.TemporaryDirectory() as root:
            src = Path(root) / "source.wav"
            dst = Path(root) / "crop.wav"
            src.write_bytes(make_wav(55, duration=2.0, rate=1000))
            duration, rate = sample.crop_pcm_wav(src, dst, 0.25, 0.75)
            self.assertEqual(rate, 1000)
            self.assertEqual(duration, 0.5)
            with wave.open(str(dst), "rb") as handle:
                self.assertEqual(handle.getnframes(), 500)
                self.assertEqual(handle.getframerate(), 1000)

    def test_crop_rejects_out_of_bounds_without_trimming(self):
        with tempfile.TemporaryDirectory() as root:
            src = Path(root) / "source.wav"
            dst = Path(root) / "crop.wav"
            src.write_bytes(make_wav(33, duration=1.0, rate=1000))
            with self.assertRaises(sample.SampleError):
                sample.crop_pcm_wav(src, dst, 0.5, 1.1)
            self.assertFalse(dst.exists())

    def test_annotation_requires_aligned_normalized_segments(self):
        raw = json.dumps({
            "speaker_id": "s1",
            "verbatim": [{"start": 0.0, "end": 1.0}],
            "normalized": [],
        }).encode()
        with self.assertRaises(sample.SampleError):
            sample.parse_annotation(raw)

    def test_annotation_skips_and_counts_malformed_segment_timing(self):
        raw = json.dumps({
            "speaker_id": "s1",
            "verbatim": [
                {"start": 0.0, "end": 1.0},
                {"start": "not-a-time", "end": 2.0},
                {"start": 3.0, "end": 2.0},
                {"start": float("nan"), "end": 4.0},
            ],
            "normalized": [
                {"text": "valid human reference"},
                {"text": "malformed timestamp"},
                {"text": "reversed timestamp"},
                {"text": "non-finite timestamp"},
            ],
        }).encode()
        parsed = sample.parse_annotation(raw)
        self.assertEqual(parsed["speaker_id"], "s1")
        self.assertEqual(len(parsed["segments"]), 1)
        self.assertEqual(parsed["segments"][0]["text"], "valid human reference")
        self.assertEqual(parsed["skipped_invalid_timing_segments"], 3)
        self.assertEqual(parsed["skipped_invalid_transcript_segments"], 0)

    def test_annotation_skips_and_counts_missing_normalized_text(self):
        raw = json.dumps({
            "speaker_id": "s1",
            "verbatim": [
                {"start": 0.0, "end": 1.0},
                {"start": 1.0, "end": 2.0},
            ],
            "normalized": [
                {"text": "valid human reference"},
                {"text": "   "},
            ],
        }).encode()
        parsed = sample.parse_annotation(raw)
        self.assertEqual(len(parsed["segments"]), 1)
        self.assertEqual(parsed["skipped_invalid_timing_segments"], 0)
        self.assertEqual(parsed["skipped_invalid_transcript_segments"], 1)

    def test_parse_per_language_prefix_budget_overrides(self):
        parsed = sample.parse_prefix_budget_overrides(
            "assamese=64,bengali=64,hindi=64,odia=320"
        )
        self.assertEqual(parsed, {
            "assamese": 64, "bengali": 64, "hindi": 64, "odia": 320,
        })

    def test_prefix_budget_parser_rejects_duplicates_and_unknown_languages(self):
        with self.assertRaisesRegex(sample.SampleError, "duplicate"):
            sample.parse_prefix_budget_overrides("odia=128,odia=256")
        with self.assertRaisesRegex(sample.SampleError, "unsupported"):
            sample.parse_prefix_budget_overrides("tamil=128")

    def test_per_language_budget_respects_global_512_mib_ceiling(self):
        budgets, total = sample.resolve_prefix_budgets(
            ["assamese", "bengali", "hindi", "odia"],
            128,
            512,
            {"assamese": 64, "bengali": 64, "hindi": 64, "odia": 320},
        )
        self.assertEqual(total, 512)
        self.assertEqual(budgets["odia"], 320)

    def test_per_language_budget_cannot_exceed_global_ceiling(self):
        with self.assertRaisesRegex(sample.SampleError, "exceeding max_total_mib"):
            sample.resolve_prefix_budgets(
                ["assamese", "bengali", "hindi", "odia"],
                128,
                512,
                {"assamese": 64, "bengali": 64, "hindi": 64, "odia": 321},
            )

    def test_large_odia_weighted_prefix_fits_expanded_bounded_ceiling(self):
        budgets, total = sample.resolve_prefix_budgets(
            ["assamese", "bengali", "hindi", "odia"],
            128,
            6144,
            {"assamese": 256, "bengali": 256, "hindi": 256, "odia": 5120},
        )
        self.assertEqual(total, 5888)
        self.assertEqual(budgets["odia"], 5120)

    def test_large_per_language_budget_is_rejected_above_expanded_limit(self):
        with self.assertRaisesRegex(sample.SampleError, "between 8 and 6144"):
            sample.resolve_prefix_budgets(
                ["odia"], 128, 6144, {"odia": 6145}
            )

    def test_large_total_budget_cannot_exceed_6144_mib(self):
        with self.assertRaisesRegex(sample.SampleError, "between 8 and 6144"):
            sample.resolve_prefix_budgets(
                ["assamese", "odia"], 128, 6145,
                {"assamese": 256, "odia": 5120},
            )

    def test_segment_cap_accepts_configured_10000_and_rejects_above_it(self):
        self.assertEqual(sample.MAX_SEGMENTS_PER_LANGUAGE, 10_000)
        common = {
            "languages": ["assamese"],
            "prefix_mib": 8,
            "max_total_mib": 8,
            "target_speakers": 2,
            "max_recordings_per_speaker": 1,
            "max_output_mib": 64,
            "key": b"k" * 32,
        }
        with tempfile.TemporaryDirectory() as root:
            # The existing-directory error proves 10,000 passed the cap check.
            with self.assertRaisesRegex(sample.SampleError, "output directory already exists"):
                sample.prepare_sample(
                    Path(root), max_segments_per_language=10_000, **common
                )
            with self.assertRaisesRegex(sample.SampleError, "between 1 and 10000"):
                sample.prepare_sample(
                    Path(root), max_segments_per_language=10_001, **common
                )

    def test_archive_member_path_traversal_is_rejected(self):
        with self.assertRaises(sample.SampleError):
            sample.safe_member_name("../../private.wav")


if __name__ == "__main__":
    unittest.main()
