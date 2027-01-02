from __future__ import annotations

import sys
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_sovereign_kathbath_vistaar import (
    LANGUAGES,
    parse_manifest,
    estimate_selected_member_range_bytes,
    REMOTE_RANGE_BLOCK_BYTES,
    resolve_archive_audio_path,
    select_manifest_rows,
    paired_bootstrap,
)


class VistaarBenchmarkContractTests(unittest.TestCase):
    def test_six_languages_overlap_current_sovereign_pack_routes(self):
        self.assertEqual(set(LANGUAGES), {"bn", "gu", "hi", "mr", "or", "pa"})
        self.assertEqual(len(LANGUAGES), 6)

    def test_jsonl_manifest_contract_is_fail_closed(self):
        rows = parse_manifest(
            b'{"audio_filepath":"/workspace/vistaar/kathbath/hindi/a.wav","duration":3.0,"text":"namaste"}\n'
            b'{"audio_filepath":"/workspace/vistaar/kathbath/hindi/b.wav","duration":4.0,"text":"hello"}\n',
            "manifest.json",
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["manifest_duration"], 3.0)
        with self.assertRaises(ValueError):
            parse_manifest(
                b'{"audio_filepath":"x","duration":0,"text":"a"}\n',
                "manifest.json",
            )

    def test_audio_filepath_maps_to_kathbath_language_directory(self):
        self.assertEqual(
            resolve_archive_audio_path(
                "/workspace/vistaar/kathbath/hindi/audio-001.wav", "hindi"
            ),
            "kathbath/hindi/audio-001.wav",
        )
        self.assertEqual(
            resolve_archive_audio_path("/some/legacy/root/audio-001.wav", "hindi"),
            "kathbath/hindi/audio-001.wav",
        )

    def test_sample_selection_is_deterministic_and_language_specific(self):
        records = [
            {
                "audio_filepath": f"/root/kathbath/hindi/{i}.wav",
                "text": "text",
                "manifest_duration": 3.0 + (i % 5),
            }
            for i in range(40)
        ]
        names = {f"kathbath/hindi/{i}.wav" for i in range(40)}
        first = select_manifest_rows(
            records, language="hi", language_name="hindi", archive_names=names,
            archive_etag="test-etag", clips_per_language=30,
        )
        second = select_manifest_rows(
            records, language="hi", language_name="hindi", archive_names=names,
            archive_etag="test-etag", clips_per_language=30,
        )
        self.assertEqual(
            [row["archive_path"] for row in first],
            [row["archive_path"] for row in second],
        )
        self.assertEqual(len(first), 30)
        with self.assertRaises(ValueError):
            select_manifest_rows(
                records, language="hi", language_name="hindi", archive_names=names,
                archive_etag="other-etag", clips_per_language=50,
            )

    def test_range_estimator_deduplicates_members_in_the_same_block(self):
        first = zipfile.ZipInfo("kathbath/hindi/a.wav")
        first.header_offset = 100
        first.compress_size = 8_000
        second = zipfile.ZipInfo("kathbath/hindi/b.wav")
        second.header_offset = 20_000
        second.compress_size = 8_000

        estimated = estimate_selected_member_range_bytes(
            [first, second], block_bytes=REMOTE_RANGE_BLOCK_BYTES
        )
        self.assertEqual(estimated, REMOTE_RANGE_BLOCK_BYTES)

    def test_range_estimator_accounts_for_boundary_crossing_and_headers(self):
        entry = zipfile.ZipInfo("kathbath/hindi/long.wav")
        entry.header_offset = REMOTE_RANGE_BLOCK_BYTES - 16
        entry.compress_size = 128
        estimated = estimate_selected_member_range_bytes(
            [entry], block_bytes=REMOTE_RANGE_BLOCK_BYTES
        )
        self.assertEqual(estimated, 2 * REMOTE_RANGE_BLOCK_BYTES)

    def test_range_estimator_rejects_invalid_block_size(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            estimate_selected_member_range_bytes([], block_bytes=0)

    def test_paired_bootstrap_is_reproducible_and_paired(self):
        baseline, candidate = [], []
        for language in LANGUAGES:
            for index in range(30):
                audio_hash = f"{language}-{index}"
                baseline.append({
                    "language": language, "audio_sha256": audio_hash,
                    "word_errors": 10, "reference_words": 100,
                    "char_errors": 20, "reference_characters": 100,
                })
                candidate.append({
                    "language": language, "audio_sha256": audio_hash,
                    "word_errors": 5, "reference_words": 100,
                    "char_errors": 10, "reference_characters": 100,
                })
        first = paired_bootstrap(baseline, candidate, iterations=200, seed=42)
        second = paired_bootstrap(baseline, candidate, iterations=200, seed=42)
        self.assertEqual(first, second)
        self.assertAlmostEqual(first["macro_wer_delta_pp"]["mean"], -5.0)
        self.assertAlmostEqual(first["macro_cer_delta_pp"]["mean"], -10.0)


if __name__ == "__main__":
    unittest.main()
