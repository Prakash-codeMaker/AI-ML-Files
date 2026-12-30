import unittest

from merge_indic_diarbench_results import (
    EXPECTED_TEST_ROWS,
    LANGUAGES,
    merge_shard_summaries,
)


MODEL_NAMES = (
    "pravega_beam",
    "indicconformer_int8_ctc",
    "indicconformer_int8_rnnt",
)
TRACKS = ("track_a_non_overlap", "track_b_overlap")


def _metric(turns, recording_groups, errors, *, latency=0.2):
    units = turns * 10
    safe_units = max(units, 1)
    return {
        "turns": turns,
        "recording_groups": recording_groups,
        "WER": errors / safe_units if units else None,
        "CER": (errors * 2) / (safe_units * 3) if units else None,
        "wer_errors": errors,
        "wer_units": units,
        "cer_errors": errors * 2,
        "cer_units": units * 3,
        "latency_seconds": {
            "mean": latency,
            "p50": latency * 0.8,
            "p90": latency * 1.4,
        },
        "real_time_factor": {
            "mean": latency / 2,
            "p50": latency / 3,
            "p90": latency,
        },
    }


def make_shard(language, index):
    turns = 8 + index
    recordings = 3
    language_errors = 10 + index
    baseline = _metric(turns, recordings, language_errors, latency=0.2 + index * 0.01)
    ctc = _metric(turns, recordings, language_errors - 2, latency=0.1 + index * 0.01)
    rnnt = _metric(turns, recordings, language_errors - 1, latency=0.12 + index * 0.01)

    def model_summary(metric):
        condition = dict(metric)
        return {
            "overall_micro": {
                **metric,
                "macro_WER_over_covered_languages": metric["WER"],
                "macro_CER_over_covered_languages": metric["CER"],
                "coverage_languages": [language],
                "coverage_complete": True,
            },
            "per_language": {language: metric},
            "per_language_condition": {
                language: {"near_field": condition},
            },
            "per_condition": {
                "near_field": {
                    **condition,
                    "macro_WER_over_covered_languages": metric["WER"],
                    "macro_CER_over_covered_languages": metric["CER"],
                    "coverage_languages": [language],
                },
            },
        }

    def boot_comparison(improvement):
        draws = [improvement - 0.1, improvement, improvement + 0.1] * 4
        details = {
            "improvement_pp": improvement,
            "ci95_pp": [improvement - 0.2, improvement + 0.2],
            "recording_groups": recordings,
        }
        return {
            "paired_turns": turns,
            "coverage_languages": [language],
            "macro_improvement_pp_over_covered_languages": improvement,
            "macro_ci95_pp_over_covered_languages": [
                improvement - 0.2, improvement + 0.2,
            ],
            "macro_bootstrap_draws_pp": draws,
            "per_language": {language: details},
            "by_condition": {
                "near_field": {
                    "coverage_languages": [language],
                    "macro_improvement_pp_over_covered_languages": improvement,
                    "ci95_pp_over_covered_languages": [
                        improvement - 0.2, improvement + 0.2,
                    ],
                    "macro_bootstrap_draws_pp": draws,
                    "per_language": {language: details},
                },
            },
        }

    metrics = {
        "pravega_beam": model_summary(baseline),
        "indicconformer_int8_ctc": model_summary(ctc),
        "indicconformer_int8_rnnt": model_summary(rnnt),
    }
    bootstrap_track_a = {
        "status": "completed",
        "replicates": 12,
        "seed": 20261229,
        "baseline": "pravega_beam",
        "comparisons": {
            "indicconformer_int8_ctc": boot_comparison(2.0 + index),
            "indicconformer_int8_rnnt": boot_comparison(1.0 + index),
        },
    }
    bootstrap_track_b = {
        "status": "not_estimable",
        "reason": "at least one language had fewer than two recording clusters",
        "recording_groups_by_language": {language: 1},
    }
    track_models_a = metrics
    track_models_b = {
        name: {
            "overall_micro": _metric(0, 0, 0),
            "per_language": {},
            "per_language_condition": {},
            "per_condition": {},
        }
        for name in MODEL_NAMES
    }
    return {
        "status": "completed",
        "source_commit": "frozen-test-commit",
        "dataset": {
            "id": "sarvamai/indic-diarbench",
            "revision": "2edac741ebf5aa3b669dfef9a584ddb344d210e4",
            "split": "test",
            "license": "CC-BY-4.0",
            "attribution": "Mehendale et al., Indic DiarBench, Interspeech 2026",
            "test_clips_read": EXPECTED_TEST_ROWS[language],
            "test_clips_expected_from_footer": EXPECTED_TEST_ROWS[language],
            "languages": [language],
            "source_audio_exported": False,
            "transcripts_exported": False,
            "hypotheses_exported": False,
            "raw_or_pseudonymous_identifiers_exported": False,
        },
        "models": {
            "pravega_beam": {"repo": "pravega", "revision": "pinned", "decoder": "beam+LM"},
            "indicconformer_int8_ctc": {"repo": "indic", "revision": "pinned", "decoder": "CTC"},
            "indicconformer_int8_rnnt": {"repo": "indic", "revision": "pinned", "decoder": "RNNT"},
        },
        "evaluation_contract": {
            "normalization": "NFC/casefold",
            "resampling": "mono 16 kHz",
            "publisher_test_used_for_training": False,
            "publisher_test_used_for_tuning": False,
            "publisher_test_used_for_model_selection": False,
        },
        "track_definitions": {
            "track_a_non_overlap": {"name": "Track A", "eligible_turns": turns},
            "track_b_overlap": {"name": "Track B", "eligible_turns": 0},
            "future_speaker_attributed_track": {"status": "not_implemented"},
        },
        "dataset_diagnostics": {
            language: {
                "unique_recording_groups": recordings,
                "test_clips_read": EXPECTED_TEST_ROWS[language],
                "annotated_turns": turns,
            },
        },
        "matched_crop_sets": {
            "track_a_non_overlap": {
                "matched": True,
                "models": list(MODEL_NAMES),
                "turns_per_model": {name: turns for name in MODEL_NAMES},
                "unique_crops": turns,
            },
            "track_b_overlap": {
                "matched": False,
                "models": list(MODEL_NAMES),
                "turns_per_model": {name: 0 for name in MODEL_NAMES},
                "unique_crops": 0,
            },
        },
        "metrics_by_track": {
            "track_a_non_overlap": {
                "status": "completed",
                "models": track_models_a,
            },
            "track_b_overlap": {
                "status": "not_available",
                "models": track_models_b,
            },
        },
        "paired_recording_cluster_bootstrap_by_track": {
            "track_a_non_overlap": bootstrap_track_a,
            "track_b_overlap": bootstrap_track_b,
        },
        "model_load_seconds": {
            "pravega_beam": {language: 2.0},
            "indicconformer_int8_ctc": {"all_languages": 3.0},
            "indicconformer_int8_rnnt": {"all_languages": 3.0},
        },
        "runtime": {
            "peak_rss_mb": 1000 + index,
            "bootstrap_replicates": 12,
            "bootstrap_seed": 20261229,
        },
        "limitations": ["synthetic fixture only"],
    }


class IndicDiarBenchShardMergeTests(unittest.TestCase):
    def test_merges_four_exact_language_shards_and_keeps_coverage(self):
        shards = [make_shard(language, i) for i, language in enumerate(LANGUAGES)]
        result = merge_shard_summaries(shards)

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["dataset"]["test_clips_read"], 273)
        self.assertEqual(result["dataset"]["languages"], list(LANGUAGES))
        self.assertTrue(result["metrics_by_track"]["track_a_non_overlap"]["models"]
                        ["pravega_beam"]["overall_micro"]["coverage_complete"])
        self.assertEqual(
            result["metrics_by_track"]["track_a_non_overlap"]["models"]
            ["pravega_beam"]["overall_micro"]["coverage_languages"],
            list(LANGUAGES),
        )
        self.assertEqual(
            result["source_recording_groups_by_language"],
            {language: 3 for language in LANGUAGES},
        )
        self.assertEqual(
            result["matched_crop_sets"]["track_a_non_overlap"]["turns_per_model"]
            ["pravega_beam"],
            sum(8 + i for i in range(4)),
        )
        self.assertTrue(result["matched_crop_sets"]["track_a_non_overlap"]["matched"])
        self.assertFalse(result["matched_crop_sets"]["track_b_overlap"]["matched"])

    def test_reconstructs_macro_point_estimate_and_clustered_ci_from_shards(self):
        shards = [make_shard(language, i) for i, language in enumerate(LANGUAGES)]
        result = merge_shard_summaries(shards)
        comparison = result["paired_recording_cluster_bootstrap_by_track"]
        track_a = comparison["track_a_non_overlap"]
        self.assertEqual(track_a["status"], "completed")
        merged = track_a["comparisons"]["indicconformer_int8_ctc"]
        self.assertAlmostEqual(
            merged["macro_improvement_pp_over_covered_languages"],
            3.5,
        )
        expected_draws = [
            sum(
                (2.0 + language_index) + offset
                for language_index in range(4)
            ) / 4
            for offset in (-0.1, 0.0, 0.1)
        ] * 4
        self.assertEqual(len(merged["macro_ci95_pp_over_covered_languages"]), 2)
        self.assertEqual(merged["coverage_languages"], list(LANGUAGES))
        self.assertEqual(
            len(merged["by_condition"]["near_field"]["per_language"]),
            len(LANGUAGES),
        )

    def test_rejects_missing_or_duplicate_language_shards(self):
        shards = [make_shard(language, i) for i, language in enumerate(LANGUAGES)]
        with self.assertRaisesRegex(ValueError, "exactly 4"):
            merge_shard_summaries(shards[:-1])
        duplicate = list(shards[:-1]) + [make_shard(LANGUAGES[0], 9)]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            merge_shard_summaries(duplicate)

    def test_rejects_shard_that_did_not_read_exact_footer_row_count(self):
        shards = [make_shard(language, i) for i, language in enumerate(LANGUAGES)]
        shards[0]["dataset"]["test_clips_read"] -= 1
        with self.assertRaisesRegex(ValueError, "exact pinned row count"):
            merge_shard_summaries(shards)


if __name__ == "__main__":
    unittest.main(verbosity=2)
