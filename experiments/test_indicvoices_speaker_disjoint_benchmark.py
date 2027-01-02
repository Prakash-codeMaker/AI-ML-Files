#!/usr/bin/env python3
"""Synthetic tests for the private IndicVoices speaker-disjoint natural track."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_indicvoices_speaker_disjoint_eval as prep  # noqa: E402
import run_indicvoices_speaker_disjoint_benchmark as bench  # noqa: E402
from benchmark_indic_competitors import sha256_manifest, tinyasr_pack_for_language  # noqa: E402


SECRET = "synthetic-hmac-key-for-tests-only-0123456789"


class IndicVoicesSpeakerDisjointTests(unittest.TestCase):
    def test_four_language_scope_and_hindi_dataset_config(self):
        self.assertEqual(
            prep.LANGUAGES,
            {"assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or"},
        )
        self.assertEqual(bench.LANGUAGES, ("as", "bn", "hi", "or"))

    def test_manifest_hash_includes_hindi_and_is_order_independent(self):
        samples = {
            "as": [{"audio_sha256": "a" * 64, "duration": 1.0}],
            "bn": [{"audio_sha256": "b" * 64, "duration": 2.0}],
            "hi": [{"audio_sha256": "c" * 64, "duration": 3.0}],
            "or": [{"audio_sha256": "d" * 64, "duration": 4.0}],
        }
        reordered = {key: samples[key] for key in ("or", "hi", "bn", "as")}
        without_hindi = {key: value for key, value in samples.items() if key != "hi"}
        self.assertEqual(sha256_manifest(samples), sha256_manifest(reordered))
        self.assertNotEqual(sha256_manifest(samples), sha256_manifest(without_hindi))

    def test_tinyasr_hindi_uses_separate_hindi_pack(self):
        self.assertEqual(tinyasr_pack_for_language("hi"), "hi-mr-ur")
        self.assertEqual(tinyasr_pack_for_language("as"), "gu-bn-pa-si-or-as")
        self.assertEqual(tinyasr_pack_for_language("bn"), "gu-bn-pa-si-or-as")
        self.assertEqual(tinyasr_pack_for_language("or"), "gu-bn-pa-si-or-as")
        with self.assertRaisesRegex(ValueError, "exactly one TinyASR pack"):
            tinyasr_pack_for_language("zz")

    def test_selector_excludes_train_speakers_and_is_deterministic(self):
        train = {prep.speaker_hmac("assamese", "train-speaker", SECRET)}
        rows = []
        for speaker in range(24):
            for clip in range(2):
                rows.append({
                    "row_index": speaker * 2 + clip,
                    "speaker_id": f"speaker-{speaker}",
                    "text": f"reference words {speaker} {clip}",
                    "duration": 2.0 + clip,
                })
        rows.extend([
            {"row_index": 1000, "speaker_id": "train-speaker",
             "text": "must be excluded", "duration": 2.0},
            {"row_index": 1001, "speaker_id": "train-speaker",
             "text": "must be excluded too", "duration": 2.0},
        ])
        first, summary = prep.select_valid_rows(
            rows, language="assamese", train_speakers=train, secret=SECRET,
            speakers_per_language=20, clips_per_speaker=2,
        )
        second, _ = prep.select_valid_rows(
            rows, language="assamese", train_speakers=train, secret=SECRET,
            speakers_per_language=20, clips_per_speaker=2,
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first), 40)
        self.assertEqual(summary["selected_speakers"], 20)
        self.assertEqual(summary["valid_rows_excluded_for_train_speaker_overlap"], 2)
        self.assertTrue(all(row["speaker_hmac"] not in train for row in first))

    def test_speaker_hmac_is_corpus_global_across_language_configs(self):
        self.assertEqual(
            prep.speaker_hmac("assamese", "same-source-speaker", SECRET),
            prep.speaker_hmac("odia", "same-source-speaker", SECRET),
        )

    def test_global_train_speaker_is_excluded_from_other_language_valid(self):
        # One TRAIN source-speaker HMAC is checked against a different
        # language's VALID rows because the HMAC namespace is corpus-global.
        global_train = {
            prep.speaker_hmac("assamese", "shared-cross-language-speaker", SECRET)
        }
        rows = []
        for speaker in range(22):
            speaker_id = "shared-cross-language-speaker" if speaker == 0 else f"bengali-speaker-{speaker}"
            for clip in range(2):
                rows.append({
                    "row_index": speaker * 2 + clip,
                    "speaker_id": speaker_id,
                    "text": f"reference words {speaker} {clip}",
                    "duration": 2.0 + clip,
                })
        selected, summary = prep.select_valid_rows(
            rows,
            language="bengali",
            train_speakers=global_train,
            secret=SECRET,
            speakers_per_language=20,
            clips_per_speaker=2,
        )
        self.assertEqual(summary["valid_rows_excluded_for_train_speaker_overlap"], 2)
        self.assertEqual(summary["selected_speakers"], 20)
        self.assertNotIn(global_train.copy().pop(), {row["speaker_hmac"] for row in selected})

    def test_selector_fails_closed_when_too_few_nonoverlap_speakers(self):
        train = set()
        rows = []
        for speaker in range(19):
            for clip in range(2):
                rows.append({
                    "row_index": speaker * 2 + clip,
                    "speaker_id": f"speaker-{speaker}",
                    "text": "reference",
                    "duration": 2.0,
                })
        with self.assertRaisesRegex(prep.EvaluationPackError, "only 19 eligible speakers"):
            prep.select_valid_rows(
                rows, language="odia", train_speakers={"a" * 64}, secret=SECRET,
                speakers_per_language=20, clips_per_speaker=2,
            )

    def test_speaker_bootstrap_resamples_clusters_not_utterances(self):
        baseline, candidate = [], []
        for language in bench.LANGUAGES:
            for speaker in range(20):
                speaker_hmac = f"{language}-{speaker:02d}".ljust(64, "a")[:64]
                for clip in range(2):
                    audio_hash = f"{language}-{speaker:02d}-{clip}".encode().hex().ljust(64, "b")[:64]
                    baseline.append({
                        "language": language, "speaker_hmac": speaker_hmac,
                        "audio_sha256": audio_hash, "word_errors": 1,
                        "reference_words": 10, "char_errors": 1,
                        "reference_characters": 10,
                    })
                    candidate.append({
                        "language": language, "speaker_hmac": speaker_hmac,
                        "audio_sha256": audio_hash, "word_errors": 0,
                        "reference_words": 10, "char_errors": 0,
                        "reference_characters": 10,
                    })
        result = bench.paired_speaker_bootstrap(baseline, candidate, replicates=100, seed=7)
        interval = result["macro_wer_improvement_pp"]
        self.assertEqual(interval["lower_95"], 10.0)
        self.assertEqual(interval["upper_95"], 10.0)
        self.assertEqual(interval["mean"], 10.0)
        self.assertIn("speaker HMAC cluster", result["bootstrap_unit"])

    def test_bootstrap_names_the_candidate_without_changing_pairing(self):
        baseline, candidate = [], []
        for language in bench.LANGUAGES:
            for speaker in range(20):
                speaker_hmac = f"{language}-{speaker:02d}".ljust(64, "a")[:64]
                for clip in range(2):
                    audio_hash = f"{language}-{speaker:02d}-{clip}".encode().hex().ljust(64, "b")[:64]
                    baseline.append({
                        "language": language, "speaker_hmac": speaker_hmac,
                        "audio_sha256": audio_hash, "word_errors": 1,
                        "reference_words": 10, "char_errors": 1,
                        "reference_characters": 10,
                    })
                    candidate.append({
                        "language": language, "speaker_hmac": speaker_hmac,
                        "audio_sha256": audio_hash, "word_errors": 0,
                        "reference_words": 10, "char_errors": 0,
                        "reference_characters": 10,
                    })
        result = bench.paired_speaker_bootstrap(
            baseline, candidate, candidate_name="SraVaani 1.5", replicates=100, seed=9
        )
        self.assertIn("SraVaani 1.5", result["metric"])
        self.assertIn("positive values favour SraVaani 1.5", result["metric"])

    def test_paid_saaras_cannot_run_without_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(
                bench.NaturalBenchmarkError, "explicit --allow-paid-apis"
            ):
                bench.run(
                    manifest_path=root / "missing-manifest.jsonl",
                    train_speaker_manifest_path=root / "missing-train.jsonl",
                    audio_root=root,
                    native_root=root,
                    output_path=root / "results.json",
                    hf_token="",
                    run_sravaani_model=False,
                    run_indicconformer_600m_model=False,
                    run_sarvam_model=True,
                    api_key="",
                    allow_paid_apis=False,
                    max_saaras_cost_inr=50.0,
                    expected_speakers_per_language=20,
                    expected_clips_per_speaker=2,
                    bootstrap_replicates=100,
                )

    def test_indicconformer_requires_token_before_dataset_or_audio_access(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(
                bench.NaturalBenchmarkError, "HF_TOKEN is required"
            ):
                bench.run(
                    manifest_path=root / "missing-manifest.jsonl",
                    train_speaker_manifest_path=root / "missing-train.jsonl",
                    audio_root=root,
                    native_root=root,
                    output_path=root / "results.json",
                    hf_token="",
                    run_sravaani_model=False,
                    run_indicconformer_600m_model=True,
                    run_sarvam_model=False,
                    api_key="",
                    allow_paid_apis=False,
                    max_saaras_cost_inr=50.0,
                    expected_speakers_per_language=20,
                    expected_clips_per_speaker=2,
                    bootstrap_replicates=100,
                )

    def test_saaras_cost_estimate_uses_actual_selected_duration(self):
        samples = {
            language: [{"duration": 60.0}]
            for language in bench.LANGUAGES
        }
        self.assertAlmostEqual(bench.estimate_saaras_cost_inr(samples), 1.96)

    def test_bootstrap_rejects_unpaired_audio_sets(self):
        with self.assertRaisesRegex(bench.NaturalBenchmarkError, "identical audio hashes"):
            bench.paired_speaker_bootstrap(
                [{"audio_sha256": "a" * 64, "language": "as", "speaker_hmac": "b" * 64,
                  "word_errors": 0, "reference_words": 1, "char_errors": 0,
                  "reference_characters": 1}],
                [{"audio_sha256": "c" * 64, "language": "as", "speaker_hmac": "b" * 64,
                  "word_errors": 0, "reference_words": 1, "char_errors": 0,
                  "reference_characters": 1}],
                replicates=100,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
