import hashlib
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from run_student_ablation import ARMS, build_command, summarize, validate_inputs


class AblationValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.train_audio = self.root / "train.wav"
        self.train_audio2 = self.root / "train2.wav"
        self.dev_audio = self.root / "dev.wav"
        self.train_audio.write_bytes(b"train audio")
        self.train_audio2.write_bytes(b"train audio 2")
        self.dev_audio.write_bytes(b"dev audio")
        self.train_hash = hashlib.sha256(b"train audio").hexdigest()
        self.train_hash2 = hashlib.sha256(b"train audio 2").hexdigest()
        self.dev_hash = hashlib.sha256(b"dev audio").hexdigest()
        self.train = [
            {"audio_sha256": self.train_hash, "audio_path": "train.wav", "language": "Hindi",
             "speaker_hmac": "1"*64, "license": "CC-BY-4.0", "license_source": "source:1",
             "dataset_id": "corpus/example", "dataset_revision": "abc123", "split": "train",
             "target_text": "namaste", "target_source": "ground_truth", "target_confidence": 1.0},
            {"audio_sha256": self.train_hash2, "audio_path": "train2.wav", "language": "Hindi",
             "speaker_hmac": "2"*64, "license": "CC-BY-4.0", "license_source": "source:2",
             "dataset_id": "corpus/example", "dataset_revision": "abc123", "split": "train",
             "target_text": "duniya", "target_source": "teacher_consensus", "target_confidence": 0.8},
        ]
        self.dev = [
            {"audio_sha256": self.dev_hash, "audio_path": "dev.wav", "language": "Hindi",
             "speaker_hmac": "3"*64, "license": "CC-BY-4.0", "license_source": "source:3",
             "dataset_id": "corpus/example", "dataset_revision": "abc123", "split": "dev",
             "transcript": "namaste duniya"}
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def test_accepts_well_formed_speaker_disjoint_manifests(self):
        result, normalized_train, normalized_dev = validate_inputs(self.train, self.dev, self.root)
        self.assertTrue(result["speaker_disjoint_train_dev"])
        self.assertEqual(result["teacher_consensus_rows"], 1)
        self.assertEqual(normalized_train[0]["audio_path"], str(self.train_audio.resolve()))
        self.assertEqual(normalized_dev[0]["audio_path"], str(self.dev_audio.resolve()))

    def test_rejects_speaker_leakage(self):
        dev = [dict(self.dev[0], speaker_hmac=self.train[0]["speaker_hmac"])]
        with self.assertRaisesRegex(ValueError, "Speaker HMAC leakage"):
            validate_inputs(self.train, dev, self.root)

    def test_rejects_audio_leakage(self):
        dev = [dict(self.dev[0], audio_sha256=self.train[0]["audio_sha256"], audio_path="train.wav")]
        with self.assertRaisesRegex(ValueError, "Audio SHA-256 leakage"):
            validate_inputs(self.train, dev, self.root)

    def test_rejects_audio_bytes_that_do_not_match_manifest_hash(self):
        train = [dict(self.train[0], audio_sha256="f"*64), self.train[1]]
        with self.assertRaisesRegex(ValueError, "audio bytes do not match"):
            validate_inputs(train, self.dev, self.root)

    def test_rejects_path_escape(self):
        train = [dict(self.train[0], audio_path="../outside.wav"), self.train[1]]
        with self.assertRaisesRegex(ValueError, "escapes --audio-root"):
            validate_inputs(train, self.dev, self.root)

    def test_accepts_absolute_audio_path_inside_audio_root(self):
        train = [dict(self.train[0], audio_path=str(self.train_audio.resolve())), self.train[1]]
        _, normalized_train, _ = validate_inputs(train, self.dev, self.root)
        self.assertEqual(normalized_train[0]["audio_path"], str(self.train_audio.resolve()))

    def test_requires_both_ground_truth_and_accepted_teacher_targets(self):
        train = [dict(self.train[0], target_source="ground_truth")]
        with self.assertRaisesRegex(ValueError, "at least one accepted teacher_consensus"):
            validate_inputs(train, self.dev, self.root)

    def test_rejects_mixed_dataset_revisions(self):
        train = [self.train[0], dict(self.train[1], dataset_revision="different")]
        with self.assertRaisesRegex(ValueError, "one dataset_id and one immutable"):
            validate_inputs(train, self.dev, self.root)

    def test_matched_arms_use_same_update_budget_and_seed(self):
        args = Namespace(train_manifest=Path("train.jsonl"), dev_manifest=Path("dev.jsonl"),
                         model_id="model", revision="a"*40, processor_id=None,
                         processor_revision=None, epochs=0, max_steps=50, batch_size=2,
                         learning_rate=2e-5, weight_decay=0.01, sample_rate=16000, device="cpu")
        trainer = Path("train_ctc_student.py")
        commands = [build_command(args, flags, 29, Path("out"), trainer) for _, _, flags in ARMS]
        for command in commands:
            self.assertEqual(command[command.index("--max-steps") + 1], "50")
            self.assertEqual(command[command.index("--seed") + 1], "29")
            self.assertEqual(command[command.index("--revision") + 1], "a"*40)
        self.assertIn("--ground-truth-only", commands[0])
        self.assertIn("--uniform-target-weights", commands[1])
        self.assertNotIn("--uniform-target-weights", commands[2])

    def test_summarize_calculates_paired_dev_improvement(self):
        results = {
            "S0_supervised": [{"seed": 29, "best_dev_wer_percent": 30.0, "best_dev_cer_percent": 10.0}],
            "S1_multiteacher_uniform": [{"seed": 29, "best_dev_wer_percent": 28.0, "best_dev_cer_percent": 9.0}],
            "S2_multiteacher_confidence": [{"seed": 29, "best_dev_wer_percent": 27.0, "best_dev_cer_percent": 8.5}],
        }
        summary = summarize(results)
        self.assertEqual(summary["paired_deltas"]["S2_multiteacher_confidence"]["mean_WER_improvement_vs_S0_percentage_points"], 3.0)
        self.assertFalse(summary["test_accessed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
