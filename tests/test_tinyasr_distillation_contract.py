from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from pseudo_label_tinyasr import (  # noqa: E402
    DataContractError,
    character_edit_similarity,
    format_v5_training_target,
    select_pseudo_label_rows,
    validate_manifest_row,
)
from validate_tinyasr_student_config import validate  # noqa: E402
from sovereign_fast.transcribe import build_parser, resolve_engine  # noqa: E402


class TinyASRDistillationContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.audio_root = self.root / "audio"
        self.audio_root.mkdir()
        self.audio_file = self.audio_root / "clip.wav"
        self.audio_file.write_bytes(b"unit-test-audio-bytes")
        self.audio_sha = hashlib.sha256(self.audio_file.read_bytes()).hexdigest()
        self.base_row = {
            "audio_path": "clip.wav",
            "audio_sha256": self.audio_sha,
            "language": "hindi",
            "speaker_hmac": "a" * 64,
            "split": "train",
            "dataset_id": "unit-test/corpus",
            "dataset_revision": "0123456789abcdef",
            "license": "CC-BY-4.0",
            "license_source": "https://example.invalid/license",
        }

    def tearDown(self) -> None:
        self.temp.cleanup()

    def validate(self, row: dict) -> dict:
        return validate_manifest_row(
            row,
            audio_root=self.audio_root,
            seen_audio_hashes=set(),
            row_number=1,
        )

    def test_train_row_is_accepted_and_path_is_resolved(self) -> None:
        result = self.validate(dict(self.base_row))
        self.assertEqual(result["split"], "train")
        self.assertEqual(Path(result["audio_path"]), self.audio_file.resolve())

    def test_dev_row_is_rejected(self) -> None:
        row = dict(self.base_row, split="dev")
        with self.assertRaises(DataContractError):
            self.validate(row)


    def test_indicvoices_valid_split_is_rejected_for_pseudo_labelling(self) -> None:
        row = dict(self.base_row, split="valid")
        with self.assertRaises(DataContractError):
            self.validate(row)

    def test_fleurs_validation_split_is_rejected_for_pseudo_labelling(self) -> None:
        row = dict(self.base_row, split="validation")
        with self.assertRaises(DataContractError):
            self.validate(row)

    def test_publisher_test_row_is_rejected(self) -> None:
        row = dict(self.base_row, split="test")
        with self.assertRaises(DataContractError):
            self.validate(row)

    def test_v5_eou_marker_is_appended_once_to_pseudo_targets(self) -> None:
        target, added = format_v5_training_target("नमस्कार मित्रांनो।")
        self.assertEqual(target, 'नमस्कार मित्रांनो।"')
        self.assertTrue(added)
        target2, added2 = format_v5_training_target('नमस्कार मित्रांनो।"')
        self.assertEqual(target2, target)
        self.assertFalse(added2)
        with self.assertRaises(ValueError):
            format_v5_training_target("  ")

    def test_pseudo_label_defaults_exclude_hindi_gold_only(self) -> None:
        rows = [
            dict(self.base_row, language="assamese"),
            dict(self.base_row, language="bengali"),
            dict(self.base_row, language="odia"),
            dict(self.base_row, language="hindi"),
        ]
        selected = select_pseudo_label_rows(rows)
        self.assertEqual(set(selected), {"assamese", "bengali", "odia"})
        self.assertNotIn("hindi", selected)
        with self.assertRaises(DataContractError):
            select_pseudo_label_rows(rows, ("hindi", "tamil"))

    def test_indicvoices_archive_version_is_accepted(self) -> None:
        row = dict(self.base_row, dataset_id="ai4bharat/IndicVoices", dataset_revision="archive-v3")
        result = self.validate(row)
        self.assertEqual(result["dataset_revision"], "archive-v3")

    def test_moving_dataset_revision_is_rejected(self) -> None:
        row = dict(self.base_row, dataset_revision="main")
        with self.assertRaises(DataContractError):
            self.validate(row)

    def test_audio_hash_mismatch_is_rejected(self) -> None:
        row = dict(self.base_row, audio_sha256="b" * 64)
        with self.assertRaises(DataContractError):
            self.validate(row)

    def test_path_traversal_is_rejected(self) -> None:
        row = dict(self.base_row, audio_path="../outside.wav")
        outside = self.root / "outside.wav"
        outside.write_bytes(b"unit-test-audio-bytes")
        row["audio_sha256"] = hashlib.sha256(outside.read_bytes()).hexdigest()
        with self.assertRaises(DataContractError):
            self.validate(row)

    def test_speaker_hmac_is_required(self) -> None:
        row = dict(self.base_row, speaker_hmac="speaker-1")
        with self.assertRaises(DataContractError):
            self.validate(row)

    def test_character_agreement_normalizes_punctuation_and_case(self) -> None:
        score = character_edit_similarity("नमस्ते, दुनिया!", "नमस्ते दुनिया")
        self.assertGreaterEqual(score, 0.95)

    def test_empty_teacher_text_never_agrees(self) -> None:
        self.assertEqual(character_edit_similarity("", "hello"), 0.0)

    def test_tinyasr_route_is_explicit_for_supported_languages(self) -> None:
        route = resolve_engine("hindi", "tinyasr-int4")
        self.assertEqual(route["backend"], "tinyasr_int4")
        self.assertEqual(route["language_code"], "hi")
        self.assertEqual(route["decoder"], "beam")

    def test_tinyasr_route_rejects_unsupported_language(self) -> None:
        with self.assertRaises(ValueError):
            resolve_engine("tamil", "tinyasr-int4")

    def test_tinyasr_cli_requires_explicit_pack_paths(self) -> None:
        args = build_parser().parse_args([
            "sample.wav",
            "--language", "assamese",
            "--mode", "tinyasr-int4",
            "--tinyasr-library", "libtinyasr.so",
            "--tinyasr-models-dir", "tinyasr-models",
        ])
        self.assertEqual(args.mode, "tinyasr-int4")
        self.assertEqual(args.tinyasr_models_dir, Path("tinyasr-models"))


    def test_micro_v0_upstream_recipe_overlay_matches_architecture(self) -> None:
        config_path = ROOT / "experiments/configs/sovereign_tinyasr_zapformer_micro_v0.json"
        result = validate(config_path)
        overlay = result["upstream_training_recipe"]
        self.assertEqual(overlay["recipe_entrypoint"], "zapformer_v10")
        self.assertEqual(overlay["start_step"], 0)
        self.assertFalse(overlay["init_checkpoint_required"])
        self.assertEqual(overlay["tokenizer_size"], 1024)
        self.assertIn("num-encoder-layers", overlay["args_validated"])
        self.assertIn("tdt-durations", overlay["args_validated"])

    def test_student_config_is_valid(self) -> None:
        config_path = ROOT / "experiments/configs/sovereign_tinyasr_zapformer_micro_v0.json"
        result = validate(config_path)
        self.assertEqual(result["status"], "valid_research_config")
        self.assertEqual(result["languages"], ["as", "bn", "hi", "or"])
        self.assertIsNone(result["parameter_count"])
        self.assertEqual(result["data_split_contract"]["development_splits"], {
            "ai4bharat/IndicVoices": "valid",
            "google/fleurs": "validation",
        })


if __name__ == "__main__":
    unittest.main()
