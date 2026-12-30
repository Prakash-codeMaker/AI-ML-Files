import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

import indic_diarbench_evaluator as evaluator


def make_row(language, recording, crop_index, *, condition="near_field", errors=0):
    key = f"{language}-{recording}-{crop_index}"
    crop_key = hashlib.sha256(key.encode()).hexdigest()
    crop_sha = hashlib.sha256(("audio-" + key).encode()).hexdigest()
    return {
        "crop_key": crop_key,
        "crop_sha256": crop_sha,
        "recording_id": recording,
        "language": language,
        "condition": condition,
        "wer_errors": errors,
        "wer_units": 10,
        "cer_errors": errors,
        "cer_units": 30,
        "latency_seconds": 0.1,
        "audio_seconds": 1.0,
    }


class IndicDiarBenchEvaluatorTests(unittest.TestCase):
    def test_dataset_and_model_pins_are_fixed(self):
        self.assertEqual(evaluator.DATASET_ID, "sarvamai/indic-diarbench")
        self.assertEqual(evaluator.DATASET_REVISION, "2edac741ebf5aa3b669dfef9a584ddb344d210e4")
        self.assertEqual(evaluator.DATASET_SPLIT, "test")
        self.assertEqual(set(evaluator.EXPECTED_TEST_ROWS.values()), {27, 104, 94, 48})
        self.assertEqual(set(evaluator.MODEL_SET), {
            "pravega_beam", "indicconformer_int8_ctc", "indicconformer_int8_rnnt"
        })

    def test_normalization_preserves_indic_letters_marks_and_numbers(self):
        result = evaluator.normalize_text("  नमस्ते, WORLD! १२३ ")
        self.assertEqual(result, "नमस्ते world १२३")

    def test_score_pair_returns_error_counts_only(self):
        result = evaluator.score_pair("নমস্কার বন্ধু", "নমস্কার")
        self.assertEqual(result["wer_errors"], 1)
        self.assertEqual(result["wer_units"], 2)
        self.assertGreater(result["cer_units"], 0)
        self.assertNotIn("reference", result)
        self.assertNotIn("hypothesis", result)

    def test_cer_counts_extended_grapheme_clusters_not_code_points(self):
        # A conjunct that spans several code points but forms one extended
        # grapheme cluster. Against a one-cluster reference there is one CER
        # unit and one substitution, not a multi-code-point count.
        result = evaluator.score_pair("क्ष", "क")
        self.assertEqual(result["cer_units"], 1)
        self.assertEqual(result["cer_errors"], 1)

    def test_timestamps_are_numeric_seconds_and_fail_closed_otherwise(self):
        self.assertEqual(evaluator.parse_timestamp(1.25), 1.25)
        with self.assertRaisesRegex(ValueError, "must be numeric"):
            evaluator.parse_timestamp("00:00:01.25")
        with self.assertRaises(ValueError):
            evaluator.parse_timestamp(float("nan"))

    def test_language_and_condition_aliases_are_canonicalized(self):
        self.assertEqual(evaluator.normalize_language("Hindi", "hindi"), "hindi")
        self.assertEqual(evaluator.normalize_language("as", "assamese"), "assamese")
        self.assertEqual(evaluator.normalize_condition("near field"), "near_field")
        self.assertEqual(evaluator.normalize_condition("in_the_wild"), "in_the_wild")
        with self.assertRaises(ValueError):
            evaluator.normalize_condition("broadcast")

    def test_language_shard_selection_is_canonical_and_fail_closed(self):
        self.assertEqual(
            evaluator.normalize_selected_languages(("odia", "assamese")),
            ("assamese", "odia"),
        )
        self.assertEqual(
            evaluator.normalize_selected_languages(("hindi",)),
            ("hindi",),
        )
        with self.assertRaisesRegex(ValueError, "at least one"):
            evaluator.normalize_selected_languages(())
        with self.assertRaisesRegex(ValueError, "duplicates"):
            evaluator.normalize_selected_languages(("hindi", "hindi"))
        with self.assertRaisesRegex(ValueError, "unsupported"):
            evaluator.normalize_selected_languages(("tamil",))

    def test_both_sides_of_cross_speaker_overlap_are_excluded(self):
        segments = [
            {"speaker_id":"A", "transcript":"one", "start_time":0.1, "end_time":1.0},
            {"speaker_id":"B", "transcript":"two", "start_time":0.5, "end_time":1.2},
            {"speaker_id":"A", "transcript":"three", "start_time":1.3, "end_time":1.7},
        ]
        self.assertEqual(evaluator.excluded_overlap_indices(segments), {0, 1})

    def test_same_speaker_overlap_is_not_misclassified_as_cross_speaker(self):
        segments = [
            {"speaker_id":"A", "transcript":"part one", "start_time":0.1, "end_time":1.0},
            {"speaker_id":"A", "transcript":"part two", "start_time":0.8, "end_time":1.2},
        ]
        self.assertEqual(evaluator.excluded_overlap_indices(segments), set())

    def test_missing_speaker_label_fails_closed(self):
        segments = [
            {"transcript":"one", "start_time":0.1, "end_time":0.5},
        ]
        with self.assertRaisesRegex(ValueError, "speaker_id is blank"):
            evaluator.excluded_overlap_indices(segments)

    def test_exact_turn_crop_and_overlap_diagnostics(self):
        waveform = np.arange(3 * evaluator.SAMPLE_RATE, dtype=np.float32)
        segments = [
            {"speaker_id":"A", "transcript":"overlap A", "start_time":0.1, "end_time":1.0},
            {"speaker_id":"B", "transcript":"overlap B", "start_time":0.5, "end_time":1.2},
            {"speaker_id":"A", "transcript":"retained", "start_time":1.5, "end_time":2.0},
        ]
        crops, info = evaluator.build_turn_crops(
            waveform, segments, language="hindi", condition="near_field",
            recording_id="private-recording", sample_id="private-sample",
            duration_seconds=3.0,
        )
        self.assertEqual(len(crops[evaluator.TRACK_A]), 1)
        self.assertEqual(len(crops[evaluator.TRACK_B]), 2)
        self.assertEqual(crops[evaluator.TRACK_A][0]["audio_seconds"], 0.8)
        self.assertTrue(np.array_equal(
            crops[evaluator.TRACK_A][0]["audio"], waveform[21600:34400]
        ))
        self.assertEqual(info["annotated_turns"], 3)
        self.assertEqual(info["overlap_excluded_turns"], 2)
        self.assertEqual(info["track_a_non_overlap_turns"], 1)
        self.assertEqual(info["track_b_overlap_turns"], 2)
        # The raw recording ID is required in memory for cluster bootstrap,
        # but it must never appear in the aggregate artifact.
        self.assertEqual(crops[evaluator.TRACK_A][0]["recording_id"], "private-recording")
        scored = make_row("hindi", "private-recording", 0)
        aggregate = evaluator.aggregate_model([scored])
        serialized_aggregate = str(aggregate)
        self.assertNotIn("private-recording", serialized_aggregate)
        self.assertNotIn(crops[evaluator.TRACK_A][0]["crop_key"], serialized_aggregate)

    def test_track_crop_uses_fixed_150ms_context_and_clips_at_audio_edges(self):
        waveform = np.arange(2 * evaluator.SAMPLE_RATE, dtype=np.float32)
        segments = [
            {"speaker_id":"A", "transcript":"edge", "start_time":0.05, "end_time":0.5},
        ]
        crops, _ = evaluator.build_turn_crops(
            waveform, segments, language="assamese", condition="near_field",
            recording_id="rec", sample_id="sample", duration_seconds=2.0,
        )
        crop = crops[evaluator.TRACK_A][0]["audio"]
        self.assertEqual(len(crop), int(round(0.65 * evaluator.SAMPLE_RATE)))
        self.assertTrue(np.array_equal(crop, waveform[:len(crop)]))

    def test_audio_duration_disagreement_fails_closed(self):
        waveform = np.zeros(evaluator.SAMPLE_RATE, dtype=np.float32)
        segments = [
            {"speaker_id":"A", "transcript":"hello", "start_time":0.1, "end_time":0.5},
        ]
        with self.assertRaisesRegex(ValueError, "duration_seconds metadata"):
            evaluator.build_turn_crops(
                waveform, segments, language="hindi", condition="near_field",
                recording_id="r", sample_id="s", duration_seconds=2.0,
            )

    def test_invalid_turn_interval_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "greater than start_time"):
            evaluator.excluded_overlap_indices([
                {"speaker_id":"A","transcript":"bad","start_time":1.0,"end_time":1.0}
            ])

    def test_matched_crop_set_requires_exact_key_and_waveform_hashes(self):
        base = [make_row("hindi", "r1", 0), make_row("hindi", "r2", 0)]
        candidate = [dict(row) for row in base]
        result = evaluator.verify_matched_crop_sets({
            "pravega_beam": base,
            "indicconformer_int8_ctc": candidate,
        })
        self.assertTrue(result["matched"])
        candidate[0]["crop_sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "exact baseline crop set"):
            evaluator.verify_matched_crop_sets({
                "pravega_beam": base,
                "indicconformer_int8_ctc": candidate,
            })

    def test_aggregate_reports_only_covered_language_conditions(self):
        rows = [
            make_row("assamese", "a1", 0, condition="near_field"),
            make_row("bengali", "b1", 0, condition="near_field"),
            make_row("hindi", "h1", 0, condition="far_field"),
        ]
        result = evaluator.aggregate_model(rows)
        self.assertEqual(
            result["overall_micro"]["coverage_languages"],
            ["assamese", "bengali", "hindi"],
        )
        self.assertFalse(result["overall_micro"]["coverage_complete"])
        self.assertNotIn("in_the_wild", result["per_condition"])
        self.assertNotIn("odia", result["per_language"])
        self.assertIsNone(result["overall_micro"].get("recording_id"))

    def test_spooled_audio_reader_loads_only_requested_crop(self):
        crop = np.array([0.1, -0.2, 0.3, 0.4], dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "track.f32"
            prefix = np.array([9.0, 8.0], dtype=np.float32)
            path.write_bytes(prefix.astype("<f4").tobytes() + crop.astype("<f4").tobytes())
            item = {
                "audio_spool_path": str(path),
                "audio_offset_bytes": int(prefix.size * 4),
                "audio_samples": int(crop.size),
            }
            actual = evaluator._load_spooled_audio(item)
            self.assertTrue(np.array_equal(actual, crop))
            self.assertFalse(isinstance(actual, np.memmap))

    def test_spooled_audio_reader_fails_closed_on_truncated_data(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.f32"
            path.write_bytes(np.array([1.0], dtype="<f4").tobytes())
            with self.assertRaisesRegex(ValueError, "missing or truncated"):
                evaluator._load_spooled_audio({
                    "audio_spool_path": str(path),
                    "audio_offset_bytes": 0,
                    "audio_samples": 2,
                })

    def test_recording_cluster_bootstrap_is_deterministic_and_positive_when_candidate_better(self):
        baseline, candidate = [], []
        for language in evaluator.TARGET_LANGUAGES:
            for recording in ("r1", "r2", "r3"):
                for turn in (0, 1):
                    baseline.append(make_row(language, recording, turn, errors=2))
                    candidate.append(make_row(language, recording, turn, errors=1))
        args = ({
            "pravega_beam": baseline,
            "indicconformer_int8_rnnt": candidate,
        },)
        first = evaluator.paired_recording_bootstrap(
            *args, replicates=200, seed=1234,
        )
        second = evaluator.paired_recording_bootstrap(
            *args, replicates=200, seed=1234,
        )
        self.assertEqual(first, second)
        comparison = first["comparisons"]["indicconformer_int8_rnnt"]
        self.assertAlmostEqual(comparison["macro_improvement_pp_over_covered_languages"], 10.0)
        low, high = comparison["macro_ci95_pp_over_covered_languages"]
        self.assertAlmostEqual(low, 10.0)
        self.assertAlmostEqual(high, 10.0)
        self.assertEqual(comparison["per_language"]["hindi"]["recording_groups"], 3)
        self.assertIn("near_field", comparison["by_condition"])
        self.assertEqual(len(comparison["macro_bootstrap_draws_pp"]), 200)
        self.assertEqual(
            len(comparison["by_condition"]["near_field"]["macro_bootstrap_draws_pp"]),
            200,
        )

    def test_language_shards_merge_to_same_macro_bootstrap_draws(self):
        baseline, candidate = [], []
        recording_errors = (0, 4, 2)
        candidate_errors = (0, 0, 1)
        for language in evaluator.TARGET_LANGUAGES:
            for recording_index, recording in enumerate(("r1", "r2", "r3")):
                for turn in (0, 1):
                    baseline.append(make_row(
                        language, recording, turn,
                        errors=recording_errors[recording_index],
                    ))
                    candidate.append(make_row(
                        language, recording, turn,
                        errors=candidate_errors[recording_index],
                    ))
        replicates, seed = 250, 98765
        full = evaluator.paired_recording_bootstrap(
            {
                "pravega_beam": baseline,
                "indicconformer_int8_ctc": candidate,
            },
            replicates=replicates,
            seed=seed,
        )["comparisons"]["indicconformer_int8_ctc"]["macro_bootstrap_draws_pp"]
        per_language = {}
        for language in evaluator.TARGET_LANGUAGES:
            base_rows = [row for row in baseline if row["language"] == language]
            cand_rows = [row for row in candidate if row["language"] == language]
            per_language[language] = evaluator.paired_recording_bootstrap(
                {
                    "pravega_beam": base_rows,
                    "indicconformer_int8_ctc": cand_rows,
                },
                replicates=replicates,
                seed=seed,
            )["comparisons"]["indicconformer_int8_ctc"]["macro_bootstrap_draws_pp"]
        merged = [
            sum(per_language[language][index] for language in evaluator.TARGET_LANGUAGES)
            / len(evaluator.TARGET_LANGUAGES)
            for index in range(replicates)
        ]
        self.assertEqual(len(full), replicates)
        self.assertGreater(len({round(value, 8) for value in full}), 1)
        for actual, expected in zip(full, merged):
            self.assertAlmostEqual(actual, expected, places=10)

    def test_recording_bootstrap_refuses_single_cluster_language(self):
        baseline = [make_row(language, "only-one-recording", 0, errors=2)
                    for language in evaluator.TARGET_LANGUAGES]
        candidate = [make_row(language, "only-one-recording", 0, errors=1)
                     for language in evaluator.TARGET_LANGUAGES]
        with self.assertRaisesRegex(ValueError, "fewer than two recording clusters"):
            evaluator.paired_recording_bootstrap(
                {"pravega_beam": baseline, "indicconformer_int8_rnnt": candidate},
                replicates=100,
            )

    def test_model_preflight_manifest_freezes_dataset_models_commit_and_code(self):
        manifest = {
            "status": "passed",
            "source_commit": "abc123",
            "dataset_id": evaluator.DATASET_ID,
            "dataset_revision": evaluator.DATASET_REVISION,
            "models": evaluator.MODEL_SET,
            "evaluator_script_sha256": "script-sha",
        }
        self.assertEqual(
            evaluator.validate_model_preflight_manifest(
                manifest, source_commit="abc123", current_script_hash="script-sha"
            )["status"],
            "passed",
        )
        with self.assertRaisesRegex(ValueError, "different source commit"):
            evaluator.validate_model_preflight_manifest(
                manifest, source_commit="different", current_script_hash="script-sha"
            )
        with self.assertRaisesRegex(ValueError, "model pins"):
            wrong_models = dict(manifest, models={"unfrozen": {}})
            evaluator.validate_model_preflight_manifest(
                wrong_models, source_commit="abc123", current_script_hash="script-sha"
            )
        with self.assertRaisesRegex(ValueError, "evaluator code changed"):
            evaluator.validate_model_preflight_manifest(
                manifest, source_commit="abc123", current_script_hash="changed-script"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
