import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run_competitive_asr_benchmark as bench


class CompetitiveASRBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rows = []
        self.train_speakers = set()
        for language in bench.LANGUAGES:
            for index in range(2):
                audio = self.root / f"{language}-{index}.wav"
                audio.write_bytes(f"audio-{language}-{index}".encode())
                self.rows.append({
                    "audio_sha256": hashlib.sha256(audio.read_bytes()).hexdigest(),
                    "language": language,
                    "audio_path": audio.name,
                    "speaker_hmac": hashlib.sha256(f"dev-{language}-{index}".encode()).hexdigest(),
                    "transcript": "hello world",
                    "license": "CC-BY-4.0",
                    "license_source": "https://example.invalid/license",
                    "dataset_id": "example/" + language,
                    "dataset_revision": "0123456789abcdef0123456789abcdef01234567",
                    "split": "dev",
                })
                self.train_speakers.add(
                    hashlib.sha256(f"train-{language}-{index}".encode()).hexdigest()
                )

    def tearDown(self):
        self.tmp.cleanup()

    def test_validates_four_languages_and_train_dev_speaker_separation(self):
        rows, summary = bench.validate_manifest(self.rows, self.root, self.train_speakers)
        self.assertEqual(len(rows), 8)
        self.assertEqual(summary["languages"], list(bench.LANGUAGES))
        self.assertTrue(summary["speaker_disjoint_from_train"])
        self.assertFalse(summary["test_accessed"])

    def test_accepts_per_language_release_ids_with_one_corpus_revision(self):
        _rows, summary = bench.validate_manifest(self.rows, self.root, self.train_speakers)
        self.assertIsNone(summary["dataset_id"])
        self.assertEqual(summary["dataset_ids"], [
            "example/assamese", "example/bengali", "example/hindi", "example/odia"
        ])
        self.assertEqual(summary["dataset_revision"], "0123456789abcdef0123456789abcdef01234567")

    def test_rejects_test_and_non_dev_rows(self):
        test_rows = [dict(x) for x in self.rows]
        test_rows[0]["split"] = "test"
        with self.assertRaisesRegex(ValueError, "TEST rows are forbidden"):
            bench.validate_manifest(test_rows, self.root, self.train_speakers)
        train_rows = [dict(x) for x in self.rows]
        train_rows[0]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "only split='dev'"):
            bench.validate_manifest(train_rows, self.root, self.train_speakers)

    def test_rejects_speaker_overlap(self):
        overlap = set(self.train_speakers)
        overlap.add(self.rows[0]["speaker_hmac"])
        with self.assertRaisesRegex(ValueError, "TRAIN/DEV speaker HMAC overlap"):
            bench.validate_manifest(self.rows, self.root, overlap)

    def test_rejects_missing_language_and_duplicate_audio(self):
        with self.assertRaisesRegex(ValueError, "missing required languages"):
            bench.validate_manifest(self.rows[:-2], self.root, self.train_speakers)
        duplicate = [dict(x) for x in self.rows]
        duplicate[1]["audio_sha256"] = duplicate[0]["audio_sha256"]
        with self.assertRaisesRegex(ValueError, "duplicate audio SHA"):
            bench.validate_manifest(duplicate, self.root, self.train_speakers)

    def test_rejects_audio_hash_mismatch_and_path_escape(self):
        mismatch = [dict(x) for x in self.rows]
        mismatch[0]["audio_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "audio SHA-256 mismatch"):
            bench.validate_manifest(mismatch, self.root, self.train_speakers)
        escape = [dict(x) for x in self.rows]
        escape[0]["audio_path"] = "../outside.wav"
        with self.assertRaisesRegex(ValueError, "escapes --audio-root"):
            bench.validate_manifest(escape, self.root, self.train_speakers)

    def test_normalization_and_wer_cer(self):
        self.assertEqual(bench.normalize_text("  HELLO,  World! "), "hello world")
        score = bench.score_pair("hello world", "hello word")
        self.assertEqual(score["wer_errors"], 1)
        self.assertEqual(score["wer_units"], 2)
        self.assertGreater(score["cer_errors"], 0)

    def test_paired_bootstrap_is_deterministic_and_in_percentage_points(self):
        baseline = []
        candidate = []
        for row in self.rows:
            baseline.append({
                "audio_sha256": row["audio_sha256"],
                "language": row["language"], "speaker_hmac": row["speaker_hmac"],
                "wer_errors": 1, "wer_units": 10,
            })
            candidate.append({
                "audio_sha256": row["audio_sha256"],
                "language": row["language"], "speaker_hmac": row["speaker_hmac"],
                "wer_errors": 0, "wer_units": 10,
            })
        args = ({"pravega_beam": baseline, "candidate": candidate}, "pravega_beam", 20, 7)
        first = bench.bootstrap_ci(*args)
        self.assertEqual(first, bench.bootstrap_ci(*args))
        ci = first["paired_improvement_vs_pravega_beam_pp_CI"]["candidate"]
        self.assertAlmostEqual(ci["lower_95"], 10.0)
        self.assertAlmostEqual(ci["upper_95"], 10.0)

    def test_runner_writes_only_hypotheses_and_outputs_metrics(self):
        output = self.root / "benchmark-output"
        fake_model = object()
        route = {"backend": "pravega", "decoder": "beam", "language": "assamese"}
        with patch.object(bench, "load_benchmark_model",
                          return_value=(fake_model, route, "0123456789abcdef0123456789abcdef01234567")), \
             patch.object(bench, "read_audio", return_value=([0.0] * 16000, 1.0, {})), \
             patch.object(bench, "transcribe_one", return_value=("hello world", 0.1, None)):
            summary = bench.run_benchmark(
                self.rows, self.root, self.train_speakers, output,
                ["pravega_beam", "pravega_greedy"], bootstrap_replicates=20
            )
        self.assertFalse(summary["test_accessed"])
        self.assertEqual(summary["evaluated_clips"], 8)
        self.assertEqual(summary["metrics"]["pravega_beam"]["macro_WER"], 0.0)
        self.assertIn("pravega_greedy", summary["paired_deltas_vs_pravega_beam"])
        hypotheses = [
            json.loads(line)
            for line in (output / "hypotheses.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(hypotheses), 16)
        for row in hypotheses:
            self.assertNotIn("transcript", row)
            self.assertNotIn("speaker_hmac", row)
            self.assertNotIn("audio_path", row)
            self.assertNotIn("reference", row)

    def test_omniasr_adapter_runs_once_over_all_four_languages(self):
        output = self.root / "omniasr-output"
        fake_model = (object(), object())
        route = {"backend": "omniasr_ctc", "decoder": "greedy", "language": "multilingual"}
        revision = bench.OMNIASR_REVISION
        with patch.object(bench, "load_benchmark_model",
                          return_value=(fake_model, route, revision)) as loader, \
             patch.object(bench, "read_audio", return_value=([0.0] * 16000, 1.0, {})), \
             patch.object(bench, "transcribe_candidate", return_value=("hello world", 0.1, None)):
            summary = bench.run_benchmark(
                self.rows, self.root, self.train_speakers, output,
                ["omniasr_ctc_300m_v2"], bootstrap_replicates=20
            )
        self.assertEqual(loader.call_count, 1)
        self.assertTrue(summary["metrics"]["omniasr_ctc_300m_v2"]["coverage_complete"])
        self.assertEqual(summary["metrics"]["omniasr_ctc_300m_v2"]["macro_WER"], 0.0)
        self.assertEqual(summary["model_revisions"]["omniasr_ctc_300m_v2"], revision)
        self.assertEqual(len((output / "hypotheses.jsonl").read_text(encoding="utf-8").splitlines()), 8)

    def test_partial_coverage_is_not_misreported_as_four_language_macro(self):
        rows = []
        for row in self.rows:
            if row["language"] in bench.SRAVAANI_LANGUAGES:
                rows.append({
                    **bench.score_pair("hello", "hello"),
                    "language": row["language"],
                    "speaker_hmac": row["speaker_hmac"],
                    "latency_seconds": 0.1,
                    "audio_seconds": 1.0,
                })
        summary = bench.aggregate(rows)
        self.assertFalse(summary["coverage_complete"])
        self.assertIsNone(summary["macro_WER"])
        self.assertIsNotNone(summary["macro_WER_on_covered_languages"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
