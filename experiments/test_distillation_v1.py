import json
import tempfile
import unittest
from pathlib import Path

import torch

from distillation_data import load_reliability, prepare_targets
from ctc_distillation import (
    combine_ctc_objectives,
    factorized_blank_nonblank_kd_loss,
    validate_ctc_compatibility,
    weighted_ctc_loss,
)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "audio").mkdir()
        for name in ("a.wav", "b.wav", "c.wav"):
            (self.root / "audio" / name).write_bytes(b"test-placeholder")

    def tearDown(self):
        self.tmp.cleanup()

    def manifest(self):
        return [
            {"audio_sha256": "a"*64, "language":"Hindi", "split":"train", "speaker_hmac":"a"*64, "license":"CC-BY-4.0", "license_source":"row:1", "dataset_id":"test/dataset", "dataset_revision":"rev-a", "audio_path":"audio/a.wav"},
            {"audio_sha256": "b"*64, "language":"Hindi", "split":"train", "speaker_hmac":"b"*64, "license":"CC-BY-4.0", "license_source":"row:2", "dataset_id":"test/dataset", "dataset_revision":"rev-a", "audio_path":"audio/b.wav", "transcript":"namaste duniya"},
            {"audio_sha256": "c"*64, "language":"Hindi", "split":"dev", "speaker_hmac":"c"*64, "license":"CC-BY-4.0", "license_source":"row:3", "dataset_id":"test/dataset", "dataset_revision":"rev-a", "audio_path":"audio/c.wav"},
        ]

    def predictions(self):
        return [
            {"audio_sha256":"a"*64,"language":"Hindi","model":"teacher-a","hypothesis":"namaste duniya","reference":"DO NOT USE THIS REFERENCE"},
            {"audio_sha256":"a"*64,"language":"Hindi","model":"teacher-b","hypothesis":"namaste duniya","reference":"DO NOT USE THIS REFERENCE"},
        ]

    def test_ground_truth_preferred_and_pseudo_label_has_no_reference(self):
        targets, review, stats = prepare_targets(self.manifest(), self.predictions(),
            {"Hindi":{"teacher-a":0.1,"teacher-b":0.2}}, self.root)
        self.assertEqual(len(targets), 2)
        pseudo = next(x for x in targets if x["audio_sha256"] == "a"*64)
        self.assertEqual(pseudo["target_source"], "teacher_consensus")
        self.assertNotIn("DO NOT USE", json.dumps(pseudo))
        gt = next(x for x in targets if x["audio_sha256"] == "b"*64)
        self.assertEqual(gt["target_source"], "ground_truth")
        self.assertEqual(stats["review_queue_rows"], 0)

    def test_abstains_when_teacher_predictions_disagree(self):
        predictions = self.predictions()
        predictions[1]["hypothesis"] = "completely different words"
        targets, review, _ = prepare_targets(self.manifest(), predictions,
            {"Hindi":{"teacher-a":0.1,"teacher-b":0.1}}, self.root,
            min_support=0.75, min_similarity=0.5)
        self.assertFalse(any(x["audio_sha256"] == "a"*64 for x in targets))
        self.assertTrue(any(x["audio_sha256"] == "a"*64 for x in review))

    def test_cross_split_speaker_overlap_is_rejected(self):
        manifest = self.manifest()
        manifest[2]["speaker_hmac"] = "a"*64
        with self.assertRaisesRegex(ValueError, "Speaker leakage"):
            prepare_targets(manifest, self.predictions(), {"Hindi":{"teacher-a":0.1,"teacher-b":0.2}}, self.root)

    def test_audio_path_traversal_is_rejected(self):
        manifest = self.manifest()
        manifest[0]["audio_path"] = "../../outside.wav"
        with self.assertRaisesRegex(ValueError, "escapes"):
            prepare_targets(manifest, self.predictions(), {"Hindi":{"teacher-a":0.1,"teacher-b":0.2}}, self.root)

    def test_reliability_requires_speaker_disjoint_dev_and_pinned_revision(self):
        path = self.root / "reliability.json"
        payload = {"split":"dev","speaker_disjoint":False,"dataset":"test/dataset","dataset_revision":"rev-a",
                   "by_language":{"Hindi":{"teacher-a":{"wer":0.1,"n_clips":100},"teacher-b":{"wer":0.2,"n_clips":100}}}}
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "speaker-disjoint DEV"):
            load_reliability(path)
        payload["speaker_disjoint"] = True
        payload["dataset_revision"] = ""
        path.write_text(json.dumps(payload))
        with self.assertRaisesRegex(ValueError, "immutable dataset_revision"):
            load_reliability(path)
        payload["dataset_revision"] = "rev-a"
        path.write_text(json.dumps(payload))
        result = load_reliability(path)
        self.assertEqual(set(result["Hindi"]), {"teacher-a", "teacher-b"})


class CTCLossTests(unittest.TestCase):
    def test_weighted_ctc_loss_is_finite_and_differentiable(self):
        logits = torch.randn(2, 8, 5, requires_grad=True)
        labels = torch.tensor([[1,2,-100],[2,3,-100]])
        loss = weighted_ctc_loss(logits, labels, torch.tensor([8,8]), torch.tensor([2,2]), 0,
                                 torch.tensor([1.0,0.5]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_factorized_kd_zero_for_identical_posteriors(self):
        logits = torch.randn(2, 6, 5)
        teacher_log_probs = torch.log_softmax(logits, dim=-1)
        loss = factorized_blank_nonblank_kd_loss(logits, teacher_log_probs, blank_id=0, student_vocab_sha256="a"*64, teacher_vocab_sha256="a"*64)
        self.assertLess(float(loss), 1e-5)

    def test_factorized_kd_rejects_mismatched_vocab_alignment(self):
        with self.assertRaisesRegex(ValueError, "vocabulary SHA-256 mismatch"):
            validate_ctc_compatibility("a"*64, "b"*64, 10, 10)
        with self.assertRaisesRegex(ValueError, "frame alignment"):
            validate_ctc_compatibility("a"*64, "a"*64, 10, 9)

    def test_combined_objective_respects_weight(self):
        supervised, kd = torch.tensor(2.0), torch.tensor(4.0)
        self.assertAlmostEqual(float(combine_ctc_objectives(supervised, kd, .25)), 2.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
