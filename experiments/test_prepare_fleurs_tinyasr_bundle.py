from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from prepare_fleurs14_manifest import select_language_configs
from prepare_fleurs_tinyasr_bundle import assert_source_split_disjoint, ensure_eou, make_tinyasr_row, read_jsonl


class FleursTinyAsrBundleTests(unittest.TestCase):
    def test_default_keeps_all_fourteen_configs(self):
        selected = select_language_configs()
        self.assertEqual(len(selected), 14)

    def test_four_language_selection_is_exact_and_order_independent(self):
        selected = select_language_configs(("or", "as", "hi", "bn"))
        self.assertEqual(set(selected.values()), {"as", "bn", "hi", "or"})
        self.assertEqual(len(selected), 4)

    def test_unknown_language_fails_closed(self):
        with self.assertRaises(ValueError):
            select_language_configs(("as", "zz"))

    def test_empty_or_duplicate_language_filter_fails(self):
        with self.assertRaises(ValueError):
            select_language_configs(())
        with self.assertRaises(ValueError):
            select_language_configs(("as", "as"))

    def test_eou_marker_is_added_exactly_once(self):
        self.assertEqual(ensure_eou("নমস্কাৰ।  "), 'নমস্কাৰ।"')
        self.assertEqual(ensure_eou('नमस्ते।"'), 'नमस्ते।"')
        with self.assertRaises(ValueError):
            ensure_eou("  ")

    def test_source_split_overlap_uses_audio_hashes_not_row_ids(self):
        train = [{"id": "row-1", "audio_sha256": "a" * 64, "source_audio_sha256": "b" * 64, "source_waveform_sha256": "c" * 64}]
        dev = [{"id": "row-1", "audio_sha256": "d" * 64, "source_audio_sha256": "e" * 64, "source_waveform_sha256": "f" * 64}]
        assert_source_split_disjoint(train, dev, "assamese")
        dev[0]["source_waveform_sha256"] = "c" * 64
        with self.assertRaises(ValueError):
            assert_source_split_disjoint(train, dev, "assamese")

    def test_tinyasr_row_uses_relative_audio_and_preserves_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "audio.wav"
            audio.write_bytes(b"synthetic audio placeholder")
            source = {
                "dataset": "google/fleurs",
                "dataset_revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
                "license": "cc-by-4.0",
                "source_split": "train",
                "lang": "as",
                "audio_filepath": str(audio),
                "duration": 2.5,
                "text": "নমস্কাৰ।",
                "id": "1368",
                "audio_sha256": "a" * 64,
            }
            row = make_tinyasr_row(source, manifest_dir=root, expected_split="train")
            self.assertEqual(row["audio"], "audio.wav")
            self.assertEqual(row["text"], 'নমস্কাৰ।"')
            self.assertEqual(row["samples"], 40000)
            self.assertEqual(row["id"], "as-" + "a" * 32)
            self.assertEqual(row["source_split"], "train")
            self.assertNotIn("speaker_id", row)
            self.assertNotIn("speaker_hmac", row)

    def test_dev_row_cannot_be_converted_as_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            audio = root / "audio.wav"
            audio.write_bytes(b"synthetic audio placeholder")
            source = {
                "dataset": "google/fleurs",
                "dataset_revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
                "license": "cc-by-4.0",
                "source_split": "validation",
                "lang": "or",
                "audio_filepath": str(audio),
                "duration": 2.5,
                "text": "ନମସ୍କାର।",
                "id": "1368",
                "audio_sha256": "b" * 64,
            }
            with self.assertRaises(ValueError):
                make_tinyasr_row(source, manifest_dir=root, expected_split="train")

    def test_jsonl_reader_rejects_non_object_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.jsonl"
            path.write_text(json.dumps(["not", "an", "object"]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                read_jsonl(path)


if __name__ == "__main__":
    unittest.main()
