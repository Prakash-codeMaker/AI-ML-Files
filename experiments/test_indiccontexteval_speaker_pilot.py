import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import run_indiccontexteval_speaker_pilot as pilot
from experiments import run_fleurs_validation_four_language as fleurs


class FakeStream:
    def __init__(self, rows):
        self.rows = rows
        self.cast = None

    def cast_column(self, name, feature):
        self.cast = (name, feature)
        return self

    def __iter__(self):
        return iter(self.rows)


class IndicContextEvalPilotTests(unittest.TestCase):
    def _make_rows(self, language, speakers=12):
        rows = []
        for speaker_index in range(speakers):
            speaker = f"PRIVATE_SPK_{language}_{speaker_index:03d}"
            for code_mixing in (False, True):
                for style in ("Read", "Extempore"):
                    suffix = f"{speaker_index}-{int(code_mixing)}-{style}"
                    rows.append({
                        "speaker_id": speaker,
                        "code_mixing": code_mixing,
                        "speech_style": style,
                        "file_name": f"{language}/{suffix}.wav",
                        "audio_path": f"{language}/{suffix}.wav",
                        "audio": {"bytes": b"fixture-audio"},
                        "reference_text_no_tags": "নমস্কার model",
                        "reference_text_no_brackets": "নমস্কার model",
                        "reference_text_with_tags": "নমস্কার [model]",
                        "domain_name": "fixture-domain",
                    })
        return rows

    def test_sampler_is_deterministic_speaker_balanced_and_stratum_aware(self):
        datasets_rows = {
            language: self._make_rows(language, speakers=12)
            for language in pilot.TARGET_LANGUAGES
        }
        class FakeAudio:
            def __init__(self, decode=True):
                self.decode = decode

        def fake_load_dataset(_repo, *, split, streaming, revision):
            language = {v: k for k, v in pilot.LANGUAGE_SPLITS.items()}[split]
            self.assertTrue(streaming)
            self.assertEqual(revision, pilot.DATASET_REVISION)
            return FakeStream(datasets_rows[language])

        fake_datasets = SimpleNamespace(
            Audio=FakeAudio,
            load_dataset=fake_load_dataset,
        )
        import numpy as np
        with (
            patch.dict(sys.modules, {"datasets": fake_datasets}),
            patch.object(pilot, "_decode_audio", return_value=(np.zeros(48000, dtype=np.float32), 48000)),
            patch.object(pilot, "_resample_16k", side_effect=lambda audio, _rate: np.zeros(16000, dtype=np.float32)),
        ):
            first, manifest1 = pilot._select_speaker_balanced_rows(
                max_speakers_per_language=10, seed=41
            )
            second, manifest2 = pilot._select_speaker_balanced_rows(
                max_speakers_per_language=10, seed=41
            )

        self.assertEqual(manifest1, manifest2)
        for language in pilot.TARGET_LANGUAGES:
            rows = first[language]
            speakers = {row["speaker_id"] for row in rows}
            self.assertEqual(len(speakers), 10)
            self.assertEqual(len(rows), 40)
            strata = {
                (row["speaker_id"], row["code_mixing"], row["speech_style"])
                for row in rows
            }
            self.assertEqual(len(strata), 40)
            self.assertEqual(
                sorted(row["segment_id"] for row in rows),
                sorted(row["segment_id"] for row in second[language]),
            )
            self.assertEqual(
                manifest1["target_language_stats"][language]["speakers_selected"], 10
            )
            self.assertNotIn("speaker_id", manifest1["target_language_stats"][language])

    def test_sampler_rejects_fewer_than_ten_speakers(self):
        rows = {
            language: self._make_rows(language, speakers=9)
            for language in pilot.TARGET_LANGUAGES
        }
        class FakeAudio:
            def __init__(self, decode=True):
                self.decode = decode

        def fake_load_dataset(_repo, *, split, streaming, revision):
            language = {v: k for k, v in pilot.LANGUAGE_SPLITS.items()}[split]
            return FakeStream(rows[language])

        with (
            patch.dict(sys.modules, {"datasets": SimpleNamespace(Audio=FakeAudio, load_dataset=fake_load_dataset)}),
            patch.object(pilot, "_decode_audio", return_value=(np.zeros(48000, dtype=np.float32), 48000)),
            patch.object(pilot, "_resample_16k", side_effect=lambda audio, _rate: np.zeros(16000, dtype=np.float32)),
        ):
            with self.assertRaisesRegex(ValueError, "need at least 10"):
                pilot._select_speaker_balanced_rows(max_speakers_per_language=20, seed=1)

    def test_score_uses_two_reference_variants_and_clamps_primary_wer(self):
        sample = {
            "reference_no_tags": "one",
            "reference_no_brackets": "one two three",
        }
        scored = pilot._score_prediction(sample, "x x x x")
        self.assertEqual(scored["native_wer_errors"], 4)
        self.assertEqual(scored["native_wer_units"], 1)
        self.assertEqual(scored["native_wer_errors_clamped_2x"], 2)
        self.assertEqual(scored["surface_wer_units"], 3)

    def test_speaker_bootstrap_resamples_whole_speaker_clusters(self):
        scored = {"pravega_beam": [], "candidate": []}
        for language in pilot.TARGET_LANGUAGES:
            for speaker in range(10):
                row = {
                    "language": language,
                    "_speaker_id": f"spk-{speaker}",
                    "native_wer_errors_clamped_2x": 1,
                    "native_wer_units": 10,
                }
                scored["pravega_beam"].append(dict(row))
                scored["candidate"].append(dict(row, native_wer_errors_clamped_2x=0))
        result = pilot._speaker_cluster_bootstrap(scored, "pravega_beam", 100, 17)
        self.assertEqual(result["candidate"]["replicates"], 100)
        self.assertAlmostEqual(result["candidate"]["macro_improvement_pp"], 10.0)
        self.assertEqual(result["candidate"]["macro_ci_95_pp"], [10.0, 10.0])
        for language in pilot.TARGET_LANGUAGES:
            self.assertEqual(result["candidate"]["per_language"][language]["speakers"], 10)

    def test_repeatability_summary_counts_matches_without_retaining_transcripts(self):
        summary = {}
        pilot._record_repeatability(summary, "indicconformer_int8_ctc", "bengali",
                                    "sample transcript", "sample transcript")
        pilot._record_repeatability(summary, "indicconformer_int8_ctc", "bengali",
                                    "different transcript", "another transcript")
        self.assertEqual(
            summary["indicconformer_int8_ctc"]["bengali"],
            {"tested": 2, "exact_matches": 1, "mismatches": 1},
        )
        serialized = json.dumps(summary)
        self.assertNotIn("sample transcript", serialized)
        self.assertNotIn("different transcript", serialized)

    def test_prediction_jsonl_omits_speaker_ids_transcripts_and_hypotheses(self):
        class FakeTorch:
            @staticmethod
            def set_num_threads(_value):
                return None

            @staticmethod
            def set_num_interop_threads(_value):
                return None

        class FakeClosable:
            def close(self):
                self.closed = True
            def __init__(self):
                self.closed = False

        samples = {}
        for language in pilot.TARGET_LANGUAGES:
            samples[language] = []
            for speaker in range(10):
                samples[language].append({
                    "segment_id": f"{language}-{speaker}",
                    "speaker_id": f"private-speaker-{language}-{speaker}",
                    "audio": np.zeros(1600, dtype=np.float32),
                    "audio_seconds": 0.1,
                    "audio_sha256": "a" * 64,
                    "reference_no_tags": "hello",
                    "reference_no_brackets": "hello",
                    "code_mixing": bool(speaker % 2),
                    "speech_style": "Read" if speaker % 2 else "Extempore",
                    "domain": "domain",
                })

        pack = {
            "model": FakeClosable(),
            "session": FakeClosable(),
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"torch": FakeTorch}),
            patch.object(pilot, "load_pravega", return_value=(object(), "local")),
            patch.object(pilot, "transcribe_one", return_value=("hello", 0.01, None)),
            patch.object(fleurs, "_load_indicconformer_int8", return_value=object()),
            patch.object(fleurs, "_transcribe_indicconformer_int8", return_value=("hello", 0.01)),
            patch.object(fleurs, "_load_sravaani15_gguf", return_value=pack),
            patch.object(fleurs, "_transcribe_sravaani15_gguf", return_value=("hello", 0.01)),
        ):
            result = pilot.run_benchmark(
                samples,
                Path(tmp) / "metrics",
                ["pravega_beam", "indicconformer_int8_ctc", "indicconformer_int8_rnnt", "sravaani15_gguf_q8"],
                threads=2,
                bootstrap_replicates=50,
                seed=9,
                offline=True,
            )
            lines = (Path(tmp) / "metrics" / "prediction_metrics.jsonl").read_text(encoding="utf-8").splitlines()

        self.assertEqual(len(lines), 120)
        self.assertTrue(result["paired_speaker_cluster_bootstrap"])
        for line in lines:
            row = json.loads(line)
            self.assertNotIn("speaker_id", row)
            self.assertNotIn("transcript", row)
            self.assertNotIn("hypothesis", row)
            self.assertNotIn("reference", row)
        self.assertTrue(pack["session"].closed)
        self.assertTrue(pack["model"].closed)
        self.assertEqual(result["metrics"]["indicconformer_int8_ctc"]["native_wer_clamped_2x_macro"], 0.0)


    def test_console_summary_uses_macro_metric_keys_and_keeps_cluster_intervals(self):
        samples = {
            language: [
                {
                    "speaker_id": f"{language}-speaker-{index}",
                    "code_mixing": index % 2 == 0,
                    "speech_style": "Extempore" if index % 2 else "Read",
                }
                for index in range(10)
            ]
            for language in pilot.TARGET_LANGUAGES
        }
        result = {
            "status": "completed",
            "models": ["pravega_beam", "indicconformer_int8_rnnt"],
            "metrics": {
                "pravega_beam": {
                    "native_wer_clamped_2x_macro": 0.183,
                    "native_wer_clamped_2x_micro": 0.178,
                    "surface_wer_macro": 0.267,
                },
                "indicconformer_int8_rnnt": {
                    "native_wer_clamped_2x_macro": 0.171,
                    "native_wer_clamped_2x_micro": 0.163,
                    "surface_wer_macro": 0.257,
                },
            },
            "paired_speaker_cluster_bootstrap": {
                "indicconformer_int8_rnnt": {
                    "macro_improvement_pp": 1.2,
                    "macro_ci_95_pp": [0.4, 2.0],
                }
            },
        }
        summary = pilot._console_summary(result, samples)
        self.assertEqual(summary["native_WER_macro"]["pravega_beam"], 0.183)
        self.assertEqual(summary["native_WER_micro"]["indicconformer_int8_rnnt"], 0.163)
        self.assertEqual(summary["surface_WER_macro"]["indicconformer_int8_rnnt"], 0.257)
        self.assertEqual(
            summary["speaker_cluster_bootstrap"]["indicconformer_int8_rnnt"]["macro_ci_95_pp"],
            [0.4, 2.0],
        )
        for language in pilot.TARGET_LANGUAGES:
            self.assertEqual(summary["coverage"][language]["speakers"], 10)




    def test_tinyasr_candidate_reuses_language_packs_and_keeps_artifact_private(self):
        class FakeTorch:
            @staticmethod
            def set_num_threads(_value):
                return None

            @staticmethod
            def set_num_interop_threads(_value):
                return None

        class FakeRunner:
            def __init__(self, pack):
                self.pack = pack
                self.languages = []
                self.closed = False

            def transcribe(self, audio, language):
                self.languages.append(language)
                return {
                    "bn": "নমস্কার",
                    "hi": "नमस्ते",
                    "or": "ନମସ୍କାର",
                }[language], 0.01

            def close(self):
                self.closed = True

        pack_info = {
            "bengali": {"language_code": "bn", "pack": "bn.tzf.gz"},
            "hindi": {"language_code": "hi", "pack": "hi-mr-ur.tzf.gz"},
            "odia": {"language_code": "or", "pack": "gu-bn-pa-si-or-as.tzf.gz"},
        }
        samples = {}
        for language, reference in (
            ("bengali", "নমস্কার"),
            ("hindi", "नमस्ते"),
            ("odia", "ନମସ୍କାର"),
        ):
            samples[language] = [{
                "segment_id": f"opaque-{language}",
                "speaker_id": f"private-{language}-speaker",
                "audio": np.zeros(1600, dtype=np.float32),
                "audio_seconds": 0.1,
                "audio_sha256": "a" * 64,
                "reference_no_tags": reference,
                "reference_no_brackets": reference,
                "code_mixing": False,
                "speech_style": "Extempore",
                "domain": "fixture",
            }]

        created = {}
        def fake_load(pack_filename, **_kwargs):
            runner = FakeRunner(pack_filename)
            created[pack_filename] = runner
            return runner

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(sys.modules, {"torch": FakeTorch}),
            patch.object(pilot.tinyasr_runtime, "tinyasr_pack_for_language",
                         side_effect=lambda language: pack_info[language]),
            patch.object(pilot.tinyasr_runtime, "load_tinyasr_pack", side_effect=fake_load),
        ):
            result = pilot.run_benchmark(
                samples,
                Path(tmp) / "metrics",
                ["tinyasr_int4"],
                threads=2,
                bootstrap_replicates=50,
                seed=9,
                offline=True,
            )
            lines = (Path(tmp) / "metrics" / "prediction_metrics.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()

        self.assertEqual(result["models"], ["tinyasr_int4"])
        self.assertEqual(set(created), {v["pack"] for v in pack_info.values()})
        self.assertTrue(all(runner.closed for runner in created.values()))
        self.assertEqual(created["bn.tzf.gz"].languages, ["bn", "bn"])
        self.assertEqual(created["hi-mr-ur.tzf.gz"].languages, ["hi", "hi"])
        self.assertEqual(created["gu-bn-pa-si-or-as.tzf.gz"].languages, ["or", "or"])
        self.assertEqual(len(lines), 3)
        for line in lines:
            row = json.loads(line)
            self.assertNotIn("speaker_id", row)
            self.assertNotIn("transcript", row)
            self.assertNotIn("hypothesis", row)
            self.assertNotIn("reference", row)


if __name__ == "__main__":
    unittest.main(verbosity=2)
