from __future__ import annotations

# [run-fleurs-indicconformer] corrected utterance-level public fallback

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_indic_competitors import tinyasr_pack_for_language
from benchmark_sovereign_vs_indicconformer_fleurs import (
    DATASET_ID,
    DATASET_REVISION,
    LANGUAGES,
    METADATA_COLUMNS,
    normalize_observed_gender_counts,
    SAMPLE_RATE,
    allocate_gender_quotas,
    choose_fleurs_sample,
    extract_nemo_transcript,
    paired_utterance_bootstrap,
    read_audio_object,
)


class IndicConformerFleursContractTests(unittest.TestCase):
    def test_protocol_is_pinned_and_covers_four_languages(self):
        self.assertEqual(DATASET_ID, "google/fleurs")
        self.assertEqual(DATASET_REVISION, "70bb2e84b976b7e960aa89f1c648e09c59f894dd")
        self.assertEqual(set(LANGUAGES), {"as", "bn", "hi", "or"})

    def test_pinned_fleurs_sampling_uses_only_published_metadata(self):
        self.assertEqual(METADATA_COLUMNS, ("id", "gender"))
        self.assertNotIn("speaker_id", METADATA_COLUMNS)

    def test_zero_quota_gender_strata_compare_as_zero_not_missing(self):
        quotas = allocate_gender_quotas({0: 100, 1: 100, 2: 1}, 2)
        self.assertEqual(quotas, {0: 1, 1: 1, 2: 0})
        observed = {0: 1, 1: 1}
        normalized = normalize_observed_gender_counts(observed, quotas)
        self.assertEqual(normalized, quotas)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            normalize_observed_gender_counts({0: 1, 1: 1, 3: 1}, quotas)

    def test_hindi_uses_its_own_tinyasr_pack(self):
        self.assertEqual(tinyasr_pack_for_language("hi"), "hi-mr-ur")
        self.assertEqual(tinyasr_pack_for_language("as"), "gu-bn-pa-si-or-as")

    def test_gender_quota_allocation_is_exact_and_proportional(self):
        quotas = allocate_gender_quotas({0: 100, 1: 100, 2: 10}, 40)
        self.assertEqual(sum(quotas.values()), 40)
        self.assertEqual(quotas, {0: 19, 1: 19, 2: 2})
        with self.assertRaises(ValueError):
            allocate_gender_quotas({0: 2, 1: 1}, 4)

    def test_fleurs_sampling_is_deterministic_and_gender_stratified(self):
        rows = [
            {"id": index // 2, "gender": 0 if index < 50 else 1 if index < 90 else 2}
            for index in range(100)
        ]
        first, first_quotas = choose_fleurs_sample(
            rows, language="as", clips_per_language=40
        )
        second, second_quotas = choose_fleurs_sample(
            rows, language="as", clips_per_language=40
        )
        self.assertEqual(first, second)
        self.assertEqual(first_quotas, second_quotas)
        self.assertEqual(first_quotas, {0: 20, 1: 16, 2: 4})
        self.assertEqual(len(first), 40)
        self.assertEqual(
            {
                gender: sum(value[0] == gender for value in first.values())
                for gender in first_quotas
            },
            first_quotas,
        )
        for row_index, (gender, sample_id) in first.items():
            self.assertEqual(int(rows[row_index]["id"]), int(sample_id))
            self.assertEqual(
                gender,
                0 if row_index < 50 else 1 if row_index < 90 else 2,
            )

    # Regression: repeated source IDs are disambiguated by pinned row ordinal;
    # empty IDs still fail closed rather than being stringified.
    def test_repeated_ids_are_deterministic_and_missing_ids_fail_closed(self):
        rows = [
            {"id": 1, "gender": 0},
            {"id": 1, "gender": 0},
            {"id": 1, "gender": 1},
            {"id": 2, "gender": 1},
        ]
        first, quotas = choose_fleurs_sample(
            rows, language="as", clips_per_language=2
        )
        second, second_quotas = choose_fleurs_sample(
            rows, language="as", clips_per_language=2
        )
        self.assertEqual(first, second)
        self.assertEqual(quotas, second_quotas)
        self.assertEqual(len(first), 2)
        self.assertEqual(
            {gender: sum(value[0] == gender for value in first.values()) for gender in quotas},
            quotas,
        )
        self.assertEqual(len(set(first.keys())), 2)

        with self.assertRaisesRegex(ValueError, "empty"):
            choose_fleurs_sample(
                [{"id": None, "gender": 0}],
                language="as",
                clips_per_language=1,
            )

    def test_gender_stratified_utterance_bootstrap_is_paired_and_reproducible(self):
        baseline = []
        candidate = []
        for language in LANGUAGES:
            for gender in (0, 1):
                for index in range(10):
                    audio_hash = f"{language}-{gender}-{index}"
                    baseline.append({
                        "language": language,
                        "audio_sha256": audio_hash,
                        "gender_stratum": gender,
                        "word_errors": 5,
                        "reference_words": 20,
                        "char_errors": 4,
                        "reference_characters": 30,
                    })
                    candidate.append({
                        "language": language,
                        "audio_sha256": audio_hash,
                        "gender_stratum": gender,
                        "word_errors": 2,
                        "reference_words": 20,
                        "char_errors": 2,
                        "reference_characters": 30,
                    })
        first = paired_utterance_bootstrap(
            baseline, candidate, candidate_name="test candidate",
            replicates=200, seed=123,
        )
        second = paired_utterance_bootstrap(
            baseline, candidate, candidate_name="test candidate",
            replicates=200, seed=123,
        )
        self.assertEqual(first, second)
        self.assertIn("utterance", first["bootstrap_unit"])
        self.assertGreater(first["macro_wer_improvement_pp"]["mean"], 0)
        self.assertGreater(first["macro_cer_improvement_pp"]["mean"], 0)

    def test_bootstrap_rejects_nonidentical_waveforms(self):
        with self.assertRaisesRegex(ValueError, "identical"):
            paired_utterance_bootstrap(
                [{"language": "as", "audio_sha256": "one", "gender_stratum": 0}],
                [{"language": "as", "audio_sha256": "two", "gender_stratum": 0}],
                candidate_name="test",
                replicates=100,
            )

    def test_audio_decoder_resamples_to_mono_16khz(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.wav"
            source_rate = 8000
            t = np.arange(source_rate, dtype=np.float32) / source_rate
            signal = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            sf.write(path, signal, source_rate, subtype="PCM_16")
            audio = read_audio_object({"bytes": path.read_bytes(), "path": None})
            self.assertEqual(audio.dtype, np.float32)
            self.assertEqual(audio.ndim, 1)
            self.assertEqual(len(audio), SAMPLE_RATE)
            self.assertTrue(np.isfinite(audio).all())

    def test_nemo_ctc_tuple_is_unwrapped_to_hypothesis_text(self):
        class Hypothesis:
            text = " नमस्ते "

        self.assertEqual(
            extract_nemo_transcript(([Hypothesis()], [Hypothesis()])),
            "नमस्ते",
        )
        self.assertEqual(
            extract_nemo_transcript({"text": "  नमस्ते  "}),
            "नमस्ते",
        )
        self.assertEqual(extract_nemo_transcript(([], [])), "")

    def test_invalid_audio_object_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "not a mapping"):
            read_audio_object(None)
        with self.assertRaisesRegex(ValueError, "no readable bytes or path"):
            read_audio_object({"bytes": None, "path": None})


if __name__ == "__main__":
    unittest.main(verbosity=2)
