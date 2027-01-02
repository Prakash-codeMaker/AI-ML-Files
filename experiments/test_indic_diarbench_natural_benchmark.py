#!/usr/bin/env python3
"""Synthetic checks for Indic DiarBench selection and recording-cluster bootstrap."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_indic_diarbench_natural_benchmark as bench  # noqa: E402
import benchmark_indic_competitors as competitors  # noqa: E402
from unittest.mock import patch
import types


SECRET = "unit-test-only-hmac-secret-32-bytes-minimum"


class IndicDiarBenchTests(unittest.TestCase):
    def _rows(self):
        rows = []
        for rec in range(12):
            segments = []
            for speaker_index, speaker in enumerate(("SPEAKER_01", "SPEAKER_02")):
                for turn in range(2):
                    start = float(speaker_index * 10 + turn * 4)
                    segments.append({
                        "speaker_id": speaker,
                        "transcript": f"reference for speaker {speaker_index} turn {turn}",
                        "start_time": start,
                        "end_time": start + 2.5,
                    })
            rows.append({
                "sample_id": f"as_{rec:03d}",
                "language": "Assamese",
                "recording_id": f"assamese_nf_{rec:03d}",
                "dataset_type": "Near field",
                "duration_seconds": 30.0,
                "annotated_transcript": segments,
            })
        return rows

    def test_balanced_selection_prefers_distinct_speakers_but_needs_only_two_turns(self):
        selected, summary = bench.select_recording_balanced(
            self._rows(), language="as", secret=SECRET,
            recordings_per_language=10, clips_per_recording=2, min_recordings=10,
        )
        self.assertEqual(len(selected), 20)
        self.assertEqual(summary["selected_recordings"], 10)
        by_recording = {}
        for row in selected:
            by_recording.setdefault(row["recording_id"], []).append(row)
        self.assertEqual(len(by_recording), 10)
        for items in by_recording.values():
            self.assertEqual(len(items), 2)
            self.assertEqual(len({x["speaker"] for x in items}), 2)

    def test_small_public_subset_is_selectable_as_descriptive_pilot(self):
        selected, summary = bench.select_recording_balanced(
            self._rows()[:2], language="as", secret=SECRET,
            recordings_per_language=20, clips_per_recording=2, min_recordings=2,
        )
        self.assertEqual(len(selected), 4)
        self.assertEqual(summary["selected_recordings"], 2)
        self.assertEqual(summary["clips_per_recording"], 2)

    def test_subsecond_turns_are_excluded_for_hima_minimum(self):
        rows = self._rows()
        for row in rows:
            for segment in row["annotated_transcript"]:
                segment["end_time"] = segment["start_time"] + 0.9
        with self.assertRaisesRegex(bench.DiarBenchError, "eligible recording clusters"):
            bench.select_recording_balanced(
                rows, language="as", secret=SECRET,
                recordings_per_language=2, clips_per_recording=2, min_recordings=2,
            )

    def test_overlap_turns_are_excluded(self):
        rows = self._rows()[:11]
        # Introduce a second-speaker overlapping interval for one turn.
        rows[0]["annotated_transcript"].append({
            "speaker_id": "SPEAKER_03", "transcript": "overlapping words",
            "start_time": 0.2, "end_time": 2.2,
        })
        selected, summary = bench.select_recording_balanced(
            rows, language="as", secret=SECRET,
            recordings_per_language=10, clips_per_recording=2, min_recordings=10,
        )
        self.assertEqual(len(selected), 20)
        self.assertGreater(summary["segments_excluded_for_cross_speaker_overlap"], 0)

    def test_single_speaker_near_field_recordings_are_eligible(self):
        rows = self._rows()
        for row in rows:
            row["annotated_transcript"] = [
                item for item in row["annotated_transcript"]
                if item["speaker_id"] == "SPEAKER_01"
            ]
        selected, summary = bench.select_recording_balanced(
            rows, language="as", secret=SECRET,
            recordings_per_language=10, clips_per_recording=2, min_recordings=10,
        )
        self.assertEqual(len(selected), 20)
        by_recording = {}
        for row in selected:
            by_recording.setdefault(row["recording_id"], []).append(row)
        self.assertEqual(len(by_recording), 10)
        self.assertTrue(all(len(items) == 2 for items in by_recording.values()))
        self.assertTrue(all(len({x["speaker"] for x in items}) == 1 for items in by_recording.values()))

    def test_cluster_bootstrap_is_paired_by_audio_and_recording(self):
        baseline, candidate = [], []
        for language in bench.LANGUAGES:
            for recording in range(10):
                group = (f"{language}-{recording:02d}").ljust(64, "a")[:64]
                for clip in range(4):
                    audio_hash = (f"{language}-{recording:02d}-{clip}").encode().hex().ljust(64, "b")[:64]
                    baseline.append({
                        "language": language, "recording_hmac": group,
                        "audio_sha256": audio_hash, "word_errors": 1,
                        "reference_words": 10, "char_errors": 1,
                        "reference_characters": 10,
                    })
                    candidate.append({
                        "language": language, "recording_hmac": group,
                        "audio_sha256": audio_hash, "word_errors": 0,
                        "reference_words": 10, "char_errors": 0,
                        "reference_characters": 10,
                    })
        result = bench.paired_recording_bootstrap(
            baseline, candidate, replicates=100, seed=7
        )
        self.assertEqual(result["recording_clusters_by_language"], {
            language: 10 for language in bench.LANGUAGES
        })
        self.assertEqual(result["status"], "computed")
        self.assertEqual(result["included_languages"], list(bench.LANGUAGES))
        self.assertEqual(result["excluded_languages"], [])
        self.assertEqual(result["improvement_vs_sovereign_macro_wer_pp"]["lower_95"], 10.0)
        self.assertEqual(result["improvement_vs_sovereign_macro_wer_pp"]["upper_95"], 10.0)

    def test_inferential_bootstrap_is_suppressed_below_eight_clusters(self):
        baseline, candidate = [], []
        for language in bench.LANGUAGES:
            for recording in range(2):
                group = (f"low-{language}-{recording}").encode().hex().ljust(64, "a")[:64]
                for clip in range(2):
                    audio_hash = (
                        f"low-{language}-{recording}-{clip}"
                    ).encode().hex().ljust(64, "b")[:64]
                    row = {
                        "language": language,
                        "recording_hmac": group,
                        "audio_sha256": audio_hash,
                        "word_errors": 1,
                        "reference_words": 10,
                        "char_errors": 1,
                        "reference_characters": 10,
                    }
                    baseline.append(row)
                    candidate.append({**row, "word_errors": 0, "char_errors": 0})
        result = bench.paired_recording_bootstrap(
            baseline, candidate, replicates=100, seed=9
        )
        self.assertEqual(result["status"], "not_computed")
        self.assertEqual(
            result["recording_clusters_by_language"],
            {language: 2 for language in bench.LANGUAGES},
        )
        self.assertEqual(
            result["low_cluster_languages"],
            {language: 2 for language in bench.LANGUAGES},
        )
        self.assertNotIn("improvement_vs_sovereign_macro_wer_pp", result)

    def test_bootstrap_uses_only_languages_with_eight_clusters(self):
        baseline, candidate = [], []
        for language in bench.LANGUAGES:
            recording_count = 10
            for recording in range(recording_count):
                group = (
                    f"partial-{language}-{recording}"
                ).encode().hex().ljust(64, "a")[:64]
                for clip in range(2):
                    audio_hash = (
                        f"partial-{language}-{recording}-{clip}"
                    ).encode().hex().ljust(64, "b")[:64]
                    row = {
                        "language": language,
                        "recording_hmac": group,
                        "audio_sha256": audio_hash,
                        "word_errors": 1,
                        "reference_words": 10,
                        "char_errors": 1,
                        "reference_characters": 10,
                    }
                    baseline.append(row)
                    candidate.append({**row, "word_errors": 0, "char_errors": 0})
        result = bench.paired_recording_bootstrap(
            baseline, candidate, replicates=100, seed=11
        )
        self.assertEqual(
            result["recording_clusters_by_language"],
            {"bn": 10, "or": 10},
        )
        self.assertEqual(result["status"], "computed", msg=str(result))
        self.assertEqual(result["included_languages"], list(bench.LANGUAGES))
        self.assertEqual(result["excluded_languages"], [])
        self.assertEqual(
            result["improvement_vs_sovereign_macro_wer_pp"]["lower_95"],
            10.0,
        )

    def test_bootstrap_marks_one_sparse_language_as_partial(self):
        baseline, candidate = [], []
        for language in bench.LANGUAGES:
            recording_count = 10 if language == "bn" else 2
            for recording in range(recording_count):
                group = (
                    f"partial-{language}-{recording}"
                ).encode().hex().ljust(64, "a")[:64]
                for clip in range(2):
                    audio_hash = (
                        f"partial-{language}-{recording}-{clip}"
                    ).encode().hex().ljust(64, "b")[:64]
                    row = {
                        "language": language,
                        "recording_hmac": group,
                        "audio_sha256": audio_hash,
                        "word_errors": 1,
                        "reference_words": 10,
                        "char_errors": 1,
                        "reference_characters": 10,
                    }
                    baseline.append(row)
                    candidate.append({**row, "word_errors": 0, "char_errors": 0})
        result = bench.paired_recording_bootstrap(
            baseline, candidate, replicates=100, seed=13
        )
        self.assertEqual(result["status"], "computed_partial")
        self.assertEqual(result["included_languages"], ["bn"])
        self.assertEqual(result["excluded_languages"], ["or"])
        self.assertEqual(
            result["recording_clusters_by_language"], {"bn": 10, "or": 2}
        )

    def test_bootstrap_rejects_nonpaired_audio_hashes(self):
        one = {
            "language": "as", "recording_hmac": "a" * 64,
            "audio_sha256": "b" * 64, "word_errors": 0,
            "reference_words": 1, "char_errors": 0,
            "reference_characters": 1,
        }
        other = {**one, "audio_sha256": "c" * 64}
        with self.assertRaisesRegex(bench.DiarBenchError, "identical audio hashes"):
            bench.paired_recording_bootstrap([one], [other], replicates=100)

    def test_hima_runner_respects_bengali_odia_subset(self):
        class FakeHima:
            def __init__(self, *args, **kwargs):
                self.languages = []

            def transcribe(self, audio_path, *, language):
                self.languages.append(language)
                return f"transcript {language}"

        module = types.ModuleType("hima_onnx")
        module.HimaONNX = FakeHima
        samples = {
            "bn": [{
                "audio_path": Path("bengali.wav"), "text": "reference",
                "duration": 1.2, "audio_sha256": "b" * 64,
            }],
            "or": [{
                "audio_path": Path("odia.wav"), "text": "reference",
                "duration": 1.3, "audio_sha256": "o" * 64,
            }],
        }
        hf_module = types.ModuleType("huggingface_hub")
        hf_module.snapshot_download = lambda *args, **kwargs: "/tmp/hima-model"
        with patch.dict(sys.modules, {"hima_onnx": module, "huggingface_hub": hf_module}):
            rows, metadata = competitors.run_hima(samples)
        self.assertEqual([row["language"] for row in rows], ["bn", "or"])
        self.assertEqual(len(rows), 2)
        self.assertEqual(metadata["model_id"], "Prahaladha/hima-asr-ONNX")

    def test_free_benchmark_runs_without_saaras_key_or_paid_calls(self):
        samples = {language: [] for language in bench.LANGUAGES}
        sovereign_rows, hima_rows = [], []
        for language in bench.LANGUAGES:
            for recording in range(8):
                recording_hmac = (f"{language}-{recording}").encode().hex().ljust(64, "a")[:64]
                audio_hash = (f"{language}-{recording}-clip").encode().hex().ljust(64, "b")[:64]
                samples[language].append({
                    "audio_sha256": audio_hash, "recording_hmac": recording_hmac,
                    "duration": 1.0, "text": "namaste duniya",
                    "audio_path": Path(f"{language}-{recording}.wav"),
                })
                common = {
                    "language": language, "reference": "namaste duniya",
                    "duration": 1.0, "audio_sha256": audio_hash,
                    "latency_seconds": 0.2,
                }
                sovereign_rows.append({**common, "hypothesis": "namaste duniya"})
                hima_rows.append({**common, "hypothesis": "namaste duniya"})

        with patch.object(bench, "native_sovereign", return_value=(sovereign_rows, {"model_id": "test"})):
            with patch.object(bench, "run_hima", return_value=(hima_rows, {"model_id": "test-hima"})):
                with patch.object(bench, "run_sarvam", side_effect=AssertionError("paid Saaras must not be called")):
                    result = bench.run_benchmark(
                        samples=samples, native_root=Path("/tmp/native"),
                        api_key="", paid_opt_in=False, bootstrap_replicates=100,
                    )
        self.assertFalse(result["paid_api_calls_authorized"])
        self.assertTrue(result["dataset"]["publisher_test_accessed"])
        self.assertEqual(result["dataset"]["source_split"], "test")
        self.assertFalse(result["promotion_eligible"])
        self.assertFalse(result["privacy"]["raw_audio_exported"])
        self.assertFalse(result["privacy"]["transcripts_exported"])
        self.assertFalse(result["privacy"]["hypotheses_exported"])
        self.assertEqual(result["estimated_saaras_total_cost_inr_ex_gst"], 0.0)
        self.assertIn("hima_asr_q4_onnx", result["metrics"])
        self.assertNotIn("saaras_v4_auto_language", result["metrics"])
        self.assertEqual(
            result["paired_recording_bootstrap"]["hima_asr_q4_onnx"]["status"],
            "computed",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
