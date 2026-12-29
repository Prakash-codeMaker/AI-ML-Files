import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_fleurs_validation_four_language as bench


def make_scored(model, language, index, errors):
    return {
        "wer_errors": errors,
        "wer_units": 10,
        "cer_errors": errors,
        "cer_units": 100,
        "language": language,
        "sentence_group_id": str(index),
        "audio_sha256": hashlib.sha256(f"{language}-{index}".encode()).hexdigest(),
        "latency_seconds": 0.1,
        "audio_seconds": 1.0,
    }


class FleursValidationBenchmarkTests(unittest.TestCase):
    def test_split_is_validation_and_model_revisions_are_pinned(self):
        self.assertEqual(bench.DATASET_SPLIT, "validation")
        self.assertEqual(len(bench.DATASET_REVISION), 40)
        self.assertEqual(len(bench.MODEL_OMNI_REVISION), 40)
        self.assertNotIn("test", bench.DATASET_SPLIT.lower())

    def test_whisper_turbo_is_pinned_and_has_explicit_indic_language_prompts(self):
        self.assertEqual(len(bench.MODEL_WHISPER_REVISION), 40)
        self.assertEqual(bench.MODEL_WHISPER_ID, "openai/whisper-large-v3-turbo")
        self.assertEqual(bench.WHISPER_LANGUAGE_PROMPTS, {
            "assamese": "assamese",
            "bengali": "bengali",
            "hindi": "hindi",
        })
        self.assertEqual(bench.WHISPER_UNSUPPORTED_LANGUAGES, ("odia",))
        self.assertIn("whisper_large_v3_turbo", bench.MODEL_NAMES)

    def test_whisper_inference_uses_explicit_language_task_prompt(self):
        import torch
        from types import SimpleNamespace

        class FakeProcessor:
            def __init__(self):
                self.prompt = None

            def get_decoder_prompt_ids(self, language, task):
                self.prompt = (language, task)
                return [(1, 2), (2, 3)]

            def __call__(self, audio, sampling_rate, return_tensors):
                self.assertions = (sampling_rate, return_tensors, len(audio))
                return SimpleNamespace(input_features=torch.zeros((1, 80, 3000)))

            def batch_decode(self, generated, skip_special_tokens):
                return ["sample transcript"]

        class FakeModel:
            def __init__(self):
                self.generate_args = None

            def generate(self, input_features, **kwargs):
                self.generate_args = kwargs
                return torch.tensor([[1, 2, 3]])

        processor, model = FakeProcessor(), FakeModel()
        hypothesis, elapsed = bench._transcribe_whisper(
            (model, processor), [0.0] * 16000, "hindi"
        )
        self.assertEqual(hypothesis, "sample transcript")
        self.assertEqual(processor.prompt, ("hindi", "transcribe"))
        self.assertEqual(model.generate_args["forced_decoder_ids"], [(1, 2), (2, 3)])
        self.assertEqual(model.generate_args["num_beams"], 1)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_normalization_and_error_counts(self):
        self.assertEqual(bench.normalize_text("  HELLO, World! "), "hello world")
        result = bench.score_pair("hello world", "hello word")
        self.assertEqual(result["wer_errors"], 1)
        self.assertEqual(result["wer_units"], 2)
        self.assertEqual(result["cer_errors"], 1)
        self.assertEqual(result["cer_units"], len("hello world"))

    def test_reservoir_is_reproducible_and_does_not_exceed_count(self):
        rows = [
            {"id": i // 2, "transcription": f"sentence {i // 2}",
             "audio": {"bytes": f"audio-{i}".encode()}}
            for i in range(50)
        ]
        first, seen = bench.deterministic_reservoir(iter(rows), 12, 99)
        second, seen_again = bench.deterministic_reservoir(iter(rows), 12, 99)
        self.assertEqual(seen, 50)
        self.assertEqual(seen_again, 50)
        self.assertEqual(
            [bench.source_audio_sha256(x["audio"]) for x in first],
            [bench.source_audio_sha256(x["audio"]) for x in second],
        )
        with self.assertRaisesRegex(ValueError, "found only"):
            bench.deterministic_reservoir(iter(rows), 60, 99)

    def test_aggregate_full_coverage_and_partial_coverage(self):
        full_rows = []
        for language in bench.LANGUAGES.values():
            for i in range(2):
                full_rows.append(make_scored("m", language["name"], i, 1))
        summary = bench.aggregate(full_rows)
        self.assertTrue(summary["coverage_complete"])
        self.assertEqual(set(summary["coverage_languages"]),
                         {x["name"] for x in bench.LANGUAGES.values()})
        self.assertIsNotNone(summary["macro_WER"])

        partial = [x for x in full_rows if x["language"] in {"bengali", "hindi"}]
        partial_summary = bench.aggregate(partial)
        self.assertFalse(partial_summary["coverage_complete"])
        self.assertIsNone(partial_summary["macro_WER"])
        self.assertIsNotNone(partial_summary["macro_WER_on_covered_languages"])

    def test_paired_sentence_bootstrap_is_deterministic(self):
        baseline, candidate = [], []
        for language in bench.LANGUAGES.values():
            for i in range(4):
                baseline.append(make_scored("base", language["name"], i, 2))
                candidate.append(make_scored("candidate", language["name"], i, 1))
        args = ({"pravega_beam": baseline, "omniasr": candidate},
                "pravega_beam", 100, 2026)
        first = bench.paired_sentence_bootstrap(*args)
        self.assertEqual(first, bench.paired_sentence_bootstrap(*args))
        comp = first["comparisons"]["omniasr"]
        self.assertEqual(comp["paired_clips"], 16)
        self.assertEqual(comp["shared_languages"], [
            "assamese", "bengali", "hindi", "odia"
        ])
        self.assertAlmostEqual(comp["macro_improvement_percentage_points"], 10.0)
        low, high = comp["paired_sentence_group_bootstrap_improvement_pp_95_ci"]
        self.assertAlmostEqual(low, 10.0)
        self.assertAlmostEqual(high, 10.0)
        self.assertIn("not speakers", comp["method"])

    def test_whisper_runner_skips_odia_and_reports_partial_coverage(self):
        class FakeTorch:
            @staticmethod
            def set_num_threads(_value):
                return None

            @staticmethod
            def set_num_interop_threads(_value):
                return None

        samples = {}
        for language in bench.LANGUAGES.values():
            samples[language["name"]] = [
                {
                    "id": i,
                    "transcription": "sample transcript",
                    "audio": {"bytes": f"{language['name']}-{i}".encode()},
                }
                for i in range(2)
            ]
        calls = []
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict("sys.modules", {"torch": FakeTorch, "soundfile": SimpleNamespace()}), \
             patch.object(bench, "audio_to_array", return_value=[0.0] * 16000), \
             patch.object(bench, "load_pravega", return_value=(object(), "local")) as load_pravega, \
             patch.object(bench, "transcribe_one", return_value=("sample transcript", 0.1, None)), \
             patch.object(bench, "_load_whisper", return_value=(object(), object())) as load_whisper, \
             patch.object(bench, "_transcribe_whisper",
                          side_effect=lambda _pack, _audio, lang: (
                              calls.append(lang) or ("sample transcript", 0.1)
                          )):
            result = bench.run_benchmark(
                samples,
                {x: 2 for x in samples},
                Path(tmp) / "out",
                ["pravega_beam", "whisper_large_v3_turbo"],
                sample_count=2,
                seed=20261229,
                threads=2,
                bootstrap_replicates=100,
            )
            prediction_path = Path(tmp) / "out" / "prediction_metrics.jsonl"
            prediction_rows = [
                json.loads(line)
                for line in prediction_path.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(load_whisper.call_count, 1)
        self.assertEqual(load_pravega.call_count, 4)
        self.assertEqual(len(calls), 6)
        self.assertNotIn("odia", calls)
        metrics = result["metrics"]["whisper_large_v3_turbo"]
        self.assertFalse(metrics["coverage_complete"])
        self.assertIsNone(metrics["macro_WER"])
        self.assertEqual(metrics["coverage_languages"], ["assamese", "bengali", "hindi"])
        comparison = result["paired_sentence_group_bootstrap"]["comparisons"]["whisper_large_v3_turbo"]
        self.assertEqual(comparison["shared_languages"], ["assamese", "bengali", "hindi"])
        self.assertIsNone(comparison["macro_improvement_percentage_points"])
        self.assertTrue(prediction_rows)
        self.assertEqual(prediction_rows[0]["reference"], "sample transcript")
        self.assertEqual(prediction_rows[0]["hypothesis"], "sample transcript")

    def test_vakya_revision_language_codes_and_terms_guard_are_explicit(self):
        self.assertEqual(bench.MODEL_VAKYA_ID, "ashishkblink/vakya-asr")
        self.assertEqual(len(bench.MODEL_VAKYA_REVISION), 40)
        self.assertEqual(bench.VAKYA_LANGUAGE_CODES, {
            "assamese": "as",
            "bengali": "bn",
            "hindi": "hi",
            "odia": "or",
        })
        self.assertIn("Gemma Terms", bench.VAKYA_LICENSE_NOTICE)
        self.assertIn("vakya_hima_asr", bench.MODEL_NAMES)
        self.assertNotIn("vakya_hima_asr", bench.DEFAULT_MODEL_NAMES)

    def test_vakya_loader_pins_revision_and_uses_trusted_remote_code(self):
        class FakeTorch:
            float32 = object()

        class FakeModel:
            def __init__(self):
                self.to_device = None
                self.evaluated = False

            def to(self, device):
                self.to_device = device
                return self

            def eval(self):
                self.evaluated = True
                return self

        class FakeAutoModel:
            called = None
            model = FakeModel()

            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                cls.called = (model_id, kwargs)
                return cls.model

        fake_transformers = SimpleNamespace(AutoModel=FakeAutoModel)
        with patch.dict("sys.modules", {
            "torch": FakeTorch,
            "transformers": fake_transformers,
        }):
            loaded = bench._load_vakya(offline=True)

        self.assertIs(loaded, FakeAutoModel.model)
        self.assertEqual(loaded.to_device, "cpu")
        self.assertTrue(loaded.evaluated)
        model_id, kwargs = FakeAutoModel.called
        self.assertEqual(model_id, bench.MODEL_VAKYA_ID)
        self.assertEqual(kwargs["revision"], bench.MODEL_VAKYA_REVISION)
        self.assertTrue(kwargs["trust_remote_code"])
        self.assertIs(kwargs["dtype"], FakeTorch.float32)
        self.assertTrue(kwargs["low_cpu_mem_usage"])
        self.assertTrue(kwargs["local_files_only"])

    def test_vakya_inference_uses_native_script_and_explicit_language(self):
        import numpy as np

        class FakeModel:
            def __init__(self):
                self.kwargs = None
                self.audio = None

            def transcribe(self, audio, **kwargs):
                self.audio = audio
                self.kwargs = kwargs
                return "ନମସ୍କାର"

        model = FakeModel()
        hypothesis, elapsed = bench._transcribe_vakya(
            model, np.zeros(16000, dtype=np.float32), "odia"
        )
        self.assertEqual(hypothesis, "ନମସ୍କାର")
        self.assertEqual(model.kwargs, {
            "language": "or",
            "style": "native",
            "batch_size": 1,
            "sampling_rate": 16000,
        })
        self.assertEqual(model.audio.dtype, np.float32)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_vakya_runner_requires_explicit_gemma_terms_attestation(self):
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(bench, "_load_vakya") as loader:
            with self.assertRaisesRegex(ValueError, "Gemma Terms"):
                bench.run_benchmark(
                    {}, {}, Path(tmp) / "out", ["vakya_hima_asr"],
                    sample_count=1, seed=1,
                )
            loader.assert_not_called()

    def test_vakya_runner_loads_once_and_covers_all_four_languages(self):
        import numpy as np

        class FakeTorch:
            @staticmethod
            def set_num_threads(_value):
                return None

            @staticmethod
            def set_num_interop_threads(_value):
                return None

        samples = {
            info["name"]: [
                {
                    "id": i,
                    "transcription": "sample transcript",
                    "audio": {"bytes": f"{info['name']}-{i}".encode()},
                }
                for i in range(2)
            ]
            for info in bench.LANGUAGES.values()
        }
        calls = []
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict("sys.modules", {"torch": FakeTorch, "soundfile": SimpleNamespace()}), \
             patch.object(bench, "audio_to_array", return_value=np.zeros(16000, dtype=np.float32)), \
             patch.object(bench, "load_pravega", return_value=(object(), "local")) as load_pravega, \
             patch.object(bench, "transcribe_one", return_value=("sample transcript", 0.1, None)), \
             patch.object(bench, "_load_vakya", return_value=object()) as load_vakya, \
             patch.object(bench, "_transcribe_vakya",
                          side_effect=lambda _model, _audio, lang: (
                              calls.append(lang) or ("sample transcript", 0.1)
                          )):
            result = bench.run_benchmark(
                samples,
                {language: 2 for language in samples},
                Path(tmp) / "out",
                ["pravega_beam", "vakya_hima_asr"],
                sample_count=2,
                seed=20261229,
                threads=2,
                bootstrap_replicates=100,
                allow_gemma_derived_vakya=True,
            )
        self.assertEqual(load_vakya.call_count, 1)
        self.assertEqual(load_pravega.call_count, 4)
        self.assertEqual(sorted(calls), ["assamese", "assamese", "bengali", "bengali",
                                         "hindi", "hindi", "odia", "odia"])
        metrics = result["metrics"]["vakya_hima_asr"]
        self.assertTrue(metrics["coverage_complete"])
        self.assertEqual(metrics["coverage_languages"], [
            "assamese", "bengali", "hindi", "odia"
        ])
        self.assertEqual(metrics["macro_WER"], 0.0)
        self.assertTrue(result["terms_review"]["operator_attested_gemma_terms_review"])
        self.assertTrue(result["model_language_coverage"]["vakya_hima_asr"]["decision_head_used"] is False)

    def test_sravaani_runner_scores_only_declared_languages_and_reports_partial_coverage(self):
        import numpy as np

        class FakeTorch:
            @staticmethod
            def set_num_threads(_value):
                return None

            @staticmethod
            def set_num_interop_threads(_value):
                return None

        samples = {
            info["name"]: [
                {
                    "id": i,
                    "transcription": "sample transcript",
                    "audio": {"bytes": f"{info['name']}-{i}".encode()},
                }
                for i in range(2)
            ]
            for info in bench.LANGUAGES.values()
        }
        routes = []

        def fake_transcribe(_model, route, _audio, _duration):
            routes.append((route["backend"], route["language"]))
            return "sample transcript", 0.1, None

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("sys.modules", {"torch": FakeTorch, "soundfile": SimpleNamespace()}),
            patch.object(bench, "audio_to_array", return_value=np.zeros(16000, dtype=np.float32)),
            patch.object(bench, "load_pravega", return_value=(object(), "local")) as load_pravega,
            patch.object(bench, "load_sravaani", return_value=(object(), "local")) as load_sravaani,
            patch.object(bench, "transcribe_one", side_effect=fake_transcribe),
        ):
            result = bench.run_benchmark(
                samples,
                {language: 2 for language in samples},
                Path(tmp) / "out",
                ["pravega_beam", "sravaani_int8"],
                sample_count=2,
                seed=20261229,
                threads=2,
                bootstrap_replicates=100,
            )

        self.assertEqual(load_pravega.call_count, 4)
        self.assertEqual(load_sravaani.call_count, 2)
        sravaani_languages = sorted({
            language for backend, language in routes if backend == "sravaani_int8"
        })
        self.assertEqual(sravaani_languages, ["bengali", "hindi"])
        metrics = result["metrics"]["sravaani_int8"]
        self.assertFalse(metrics["coverage_complete"])
        self.assertIsNone(metrics["macro_WER"])
        self.assertEqual(metrics["coverage_languages"], ["bengali", "hindi"])
        self.assertEqual(
            result["model_language_coverage"]["sravaani_int8"]["untested_target_languages"],
            ["assamese", "odia"],
        )
        comparison = result["paired_sentence_group_bootstrap"]["comparisons"]["sravaani_int8"]
        self.assertEqual(comparison["shared_languages"], ["bengali", "hindi"])
        self.assertIsNone(comparison["macro_improvement_percentage_points"])


    def test_sravaani15_gguf_loader_pins_model_and_selects_cpu_backend(self):
        class FakeSession:
            def __init__(self, threads):
                self.threads = threads
                self.closed = False

            def close(self):
                self.closed = True

        class FakeModel:
            def __init__(self, path, device):
                self.path = path
                self.device = device
                self.session_args = None
                self.closed = False

            def session(self, n_threads):
                self.session_args = n_threads
                self.fake_session = FakeSession(n_threads)
                return self.fake_session

            def close(self):
                self.closed = True

        devices = [
            SimpleNamespace(device_type="gpu", kind="cuda"),
            SimpleNamespace(device_type="cpu", kind="cpu"),
        ]
        fake_cpp = SimpleNamespace(
            backends=lambda: devices,
            Model=FakeModel,
            native_version=lambda: "0.6.0",
            native_commit=lambda: "fcdf11ce",
        )
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / bench.MODEL_SRAVAANI15_GGUF_FILE
            model_path.write_bytes(b"fixture-gguf")
            fake_hub = SimpleNamespace(hf_hub_download=lambda **_kwargs: str(model_path))
            with patch.dict("sys.modules", {
                "transcribe_cpp": fake_cpp,
                "huggingface_hub": fake_hub,
            }):
                pack = bench._load_sravaani15_gguf(offline=True, threads=3)

        self.assertEqual(pack["model"].path, str(model_path))
        self.assertIs(pack["model"].device, devices[1])
        self.assertEqual(pack["model"].session_args, 3)
        self.assertEqual(pack["backend"], "cpu")
        self.assertEqual(pack["library_version"], "0.6.0")
        self.assertEqual(len(pack["model_sha256"]), 64)
        self.assertEqual(bench.MODEL_SRAVAANI15_GGUF_ID, "RamanaS25/sravaani-1.5-gguf")
        self.assertEqual(len(bench.MODEL_SRAVAANI15_GGUF_REVISION), 40)
        self.assertEqual(bench.MODEL_SRAVAANI15_GGUF_FILE, "sravaani-1.5-Q8_0.gguf")

    def test_sravaani15_gguf_inference_uses_native_mono_float32_pcm(self):
        import numpy as np

        class FakeSession:
            def __init__(self):
                self.audio = None

            def run(self, audio):
                self.audio = audio
                return SimpleNamespace(text="ନମସ୍କାର")

        session = FakeSession()
        hypothesis, elapsed = bench._transcribe_sravaani15_gguf(
            {"session": session}, np.zeros(16000, dtype=np.float64)
        )
        self.assertEqual(hypothesis, "ନମସ୍କାର")
        self.assertEqual(session.audio.dtype, np.float32)
        self.assertEqual(session.audio.ndim, 1)
        self.assertEqual(session.audio.shape[0], 16000)
        self.assertGreaterEqual(elapsed, 0.0)
        with self.assertRaisesRegex(ValueError, "mono"):
            bench._transcribe_sravaani15_gguf(
                {"session": session}, np.zeros((2, 16000), dtype=np.float32)
            )

    def test_sravaani15_gguf_runner_covers_all_four_target_languages(self):
        import numpy as np

        class FakeTorch:
            @staticmethod
            def set_num_threads(_value):
                return None

            @staticmethod
            def set_num_interop_threads(_value):
                return None

        class FakeClosable:
            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        samples = {
            info["name"]: [
                {
                    "id": i,
                    "transcription": "sample transcript",
                    "audio": {"bytes": f"{info['name']}-{i}".encode()},
                }
                for i in range(2)
            ]
            for info in bench.LANGUAGES.values()
        }
        calls = []
        pack = {
            "model": FakeClosable(), "session": FakeClosable(),
            "model_path": "/tmp/sravaani.gguf", "model_sha256": "a" * 64,
            "backend": "cpu", "library_version": "0.6.0", "library_commit": "abc",
        }

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("sys.modules", {"torch": FakeTorch, "soundfile": SimpleNamespace()}),
            patch.object(bench, "audio_to_array", return_value=np.zeros(16000, dtype=np.float32)),
            patch.object(bench, "transcribe_one", return_value=("sample transcript", 0.1, None)),
            patch.object(bench, "load_pravega", return_value=(object(), "local")) as load_pravega,
            patch.object(bench, "_load_sravaani15_gguf", return_value=pack) as load_gguf,
            patch.object(
                bench, "_transcribe_sravaani15_gguf",
                side_effect=lambda _pack, _audio: calls.append(1) or ("sample transcript", 0.1),
            ),
        ):
            result = bench.run_benchmark(
                samples,
                {language: 2 for language in samples},
                Path(tmp) / "out",
                ["pravega_beam", "sravaani15_gguf_q8"],
                sample_count=2,
                seed=20261229,
                threads=2,
                bootstrap_replicates=100,
            )

        self.assertEqual(load_pravega.call_count, 4)
        load_gguf.assert_called_once_with(False, 2)
        self.assertEqual(len(calls), 8)
        metrics = result["metrics"]["sravaani15_gguf_q8"]
        self.assertTrue(metrics["coverage_complete"])
        self.assertEqual(metrics["coverage_languages"], [
            "assamese", "bengali", "hindi", "odia"
        ])
        self.assertEqual(metrics["macro_WER"], 0.0)
        comparison = result["paired_sentence_group_bootstrap"]["comparisons"]["sravaani15_gguf_q8"]
        self.assertEqual(comparison["shared_languages"], [
            "assamese", "bengali", "hindi", "odia"
        ])
        self.assertEqual(
            result["model_runtime_details"]["sravaani15_gguf_q8"]["model_file_sha256"],
            "a" * 64,
        )
        self.assertTrue(pack["session"].closed)
        self.assertTrue(pack["model"].closed)


    def test_partial_coverage_has_only_shared_language_comparison(self):
        baseline, candidate = [], []
        for language in bench.LANGUAGES.values():
            for i in range(3):
                baseline.append(make_scored("base", language["name"], i, 2))
                if language["name"] in {"bengali", "hindi"}:
                    candidate.append(make_scored("candidate", language["name"], i, 1))
        result = bench.paired_sentence_bootstrap(
            {"pravega_beam": baseline, "sravaani": candidate},
            "pravega_beam", 100, 99
        )
        comp = result["comparisons"]["sravaani"]
        self.assertIsNone(comp["macro_improvement_percentage_points"])
        self.assertEqual(comp["shared_languages"], ["bengali", "hindi"])
        self.assertAlmostEqual(
            comp["shared_language_macro_improvement_percentage_points"], 10.0
        )


    def test_gemini_transcribe_1_is_external_and_all_four_languages_are_explicit(self):
        self.assertEqual(bench.MODEL_GEMINI_ID, "gemini-transcribe-1")
        self.assertEqual(bench.GEMINI_LANGUAGE_CODES, {
            "assamese": "as-IN",
            "bengali": "bn-IN",
            "hindi": "hi-IN",
            "odia": "or-IN",
        })
        self.assertEqual(bench.GEMINI_LANGUAGE_READINESS, {
            "assamese": "experimental",
            "bengali": "experimental",
            "hindi": "supported",
            "odia": "experimental",
        })
        self.assertIn("gemini_transcribe_1", bench.MODEL_NAMES)
        self.assertNotIn("gemini_transcribe_1", bench.DEFAULT_MODEL_NAMES)

    def test_gemini_api_requires_explicit_external_api_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("os.environ", {"GEMINI_API_KEY": "test-key"}):
                with self.assertRaisesRegex(ValueError, "external hosted API"):
                    bench.run_benchmark(
                        {}, {}, Path(tmp) / "out", ["gemini_transcribe_1"],
                        sample_count=1, seed=1,
                    )

    def test_gemini_transcribe_uses_verbatim_mode_and_indic_language_hint(self):
        class FakeSoundFile:
            @staticmethod
            def write(path, audio, samplerate, format, subtype):
                if samplerate != 16000 or format != "WAV" or subtype != "PCM_16":
                    raise AssertionError("unexpected WAV encoding")
                with open(path, "wb") as handle:
                    handle.write(b"fake-wav-bytes")

        class FakeFiles:
            def __init__(self):
                self.uploaded_path = None
                self.deleted_name = None

            def upload(self, file):
                self.uploaded_path = file
                if not Path(file).exists():
                    raise AssertionError("WAV file must exist during upload")
                return SimpleNamespace(
                    uri="https://example.invalid/audio.wav",
                    mime_type="audio/wav",
                    name="files/fleurs-audio",
                )

            def delete(self, name):
                self.deleted_name = name

        class FakeInteractions:
            def __init__(self):
                self.args = None

            def create(self, **kwargs):
                self.args = kwargs
                return SimpleNamespace(output_text="অসমীয়া বাক্য")

        client = SimpleNamespace(files=FakeFiles(), interactions=FakeInteractions())
        with patch.dict("sys.modules", {"soundfile": FakeSoundFile}):
            hypothesis, elapsed = bench._transcribe_gemini(
                client, [0.0] * 16000, "assamese"
            )
        self.assertEqual(hypothesis, "অসমীয়া বাক্য")
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertEqual(client.files.deleted_name, "files/fleurs-audio")
        args = client.interactions.args
        self.assertEqual(args["model"], "gemini-transcribe-1")
        self.assertFalse(args["store"])
        self.assertFalse(args["background"])
        self.assertEqual(args["input"], [{
            "type": "audio",
            "uri": "https://example.invalid/audio.wav",
            "mime_type": "audio/wav",
        }])
        config = args["generation_config"]["transcription_config"]
        self.assertEqual(config, {
            "language_codes": ["as-IN"],
            "mode": {"type": "verbatim"},
        })


    def test_indicconformer_checkpoint_is_pinned_and_declares_all_four_languages(self):
        self.assertEqual(bench.MODEL_INDICCONFORMER_ID,
                         "yashwork-byte/indic-conformer-600m-int8-onnx")
        self.assertEqual(len(bench.MODEL_INDICCONFORMER_REVISION), 40)
        self.assertEqual(set(bench.INDICCONFORMER_REQUIRED_LANGUAGE_CODES),
                         {"as", "bn", "hi", "or"})
        self.assertEqual(bench.INDICCONFORMER_LANGUAGE_CODES, {
            "assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or",
        })
        self.assertIn("indicconformer_int8_ctc", bench.MODEL_NAMES)
        self.assertIn("indicconformer_int8_rnnt", bench.MODEL_NAMES)
        self.assertNotIn("indicconformer_int8_ctc", bench.DEFAULT_MODEL_NAMES)
        self.assertNotIn("indicconformer_int8_rnnt", bench.DEFAULT_MODEL_NAMES)

    def test_indicconformer_loader_pins_checkpoint_and_checks_required_language_assets(self):
        import tempfile
        import types

        class FakeTorch:
            class cuda:
                @staticmethod
                def is_available():
                    return False

        class FakeConfig:
            def __init__(self, ts_folder, onnx_intra_op_threads=1):
                self.ts_folder = ts_folder
                self.onnx_intra_op_threads = onnx_intra_op_threads

        class FakeModel:
            def __init__(self, config):
                self.config = config
                self.d = "cpu"
                self.evaluated = False

            def eval(self):
                self.evaluated = True
                return self

        calls = {}
        def snapshot_download(**kwargs):
            calls.update(kwargs)
            return tmp

        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp) / "assets"
            assets.mkdir()
            required = [
                "preprocessor.ts", "vocab.json", "language_masks.json", "encoder.onnx",
                "ctc_decoder.onnx", "rnnt_decoder.onnx", "joint_enc.onnx",
                "joint_pred.onnx", "joint_pre_net.onnx",
                *[f"joint_post_net_{code}.onnx"
                  for code in bench.INDICCONFORMER_REQUIRED_LANGUAGE_CODES],
            ]
            for name in required:
                (assets / name).write_bytes(b"test")
            fake_vendor = types.ModuleType("sovereign_fast.indicconformer_model_onnx")
            fake_vendor.IndicASRConfig = FakeConfig
            fake_vendor.IndicASRModel = FakeModel
            fake_hub = types.ModuleType("huggingface_hub")
            fake_hub.snapshot_download = snapshot_download
            with patch.dict("sys.modules", {
                "torch": FakeTorch,
                "huggingface_hub": fake_hub,
                "sovereign_fast.indicconformer_model_onnx": fake_vendor,
            }):
                loaded = bench._load_indicconformer_int8(offline=False)

        self.assertTrue(loaded.evaluated)
        self.assertEqual(loaded.config.onnx_intra_op_threads, 1)
        self.assertEqual(calls["repo_id"], bench.MODEL_INDICCONFORMER_ID)
        self.assertEqual(calls["revision"], bench.MODEL_INDICCONFORMER_REVISION)
        self.assertEqual(calls["repo_type"], "model")
        self.assertEqual(calls["allow_patterns"], ["assets/**"])
        self.assertFalse(calls["local_files_only"])

    def test_indicconformer_transcription_uses_language_code_and_decoder(self):
        import numpy as np
        import torch

        class FakeModel:
            def __init__(self):
                self.args = None

            def __call__(self, wav, lang_code, decoding):
                self.args = (tuple(wav.shape), wav.dtype, lang_code, decoding)
                return "ନମସ୍କାର"

        model = FakeModel()
        hypothesis, elapsed = bench._transcribe_indicconformer_int8(
            model, np.zeros(1000, dtype=np.float32), "odia", "rnnt"
        )
        self.assertEqual(hypothesis, "ନମସ୍କାର")
        self.assertEqual(model.args, ((1, 1600), torch.float32, "or", "rnnt"))
        self.assertGreaterEqual(elapsed, 0.0)

    def test_indicconformer_runner_uses_same_four_language_clips_and_both_heads(self):
        import numpy as np

        class FakeTorch:
            @staticmethod
            def set_num_threads(_value):
                return None

            @staticmethod
            def set_num_interop_threads(_value):
                return None

        samples = {
            info["name"]: [
                {
                    "id": i,
                    "transcription": "sample transcript",
                    "audio": {"bytes": f"{info['name']}-{i}".encode()},
                }
                for i in range(2)
            ]
            for info in bench.LANGUAGES.values()
        }
        calls = []
        with tempfile.TemporaryDirectory() as tmp, \
             patch.dict("sys.modules", {"torch": FakeTorch, "soundfile": SimpleNamespace()}), \
             patch.object(bench, "audio_to_array", return_value=np.zeros(16000, dtype=np.float32)), \
             patch.object(bench, "load_pravega", return_value=(object(), "local")) as load_pravega, \
             patch.object(bench, "transcribe_one", return_value=("sample transcript", 0.1, None)), \
             patch.object(bench, "_load_indicconformer_int8", return_value=object()) as load_indic, \
             patch.object(bench, "_transcribe_indicconformer_int8",
                          side_effect=lambda _model, _audio, lang, dec: (
                              calls.append((lang, dec)) or ("sample transcript", 0.1)
                          )):
            result = bench.run_benchmark(
                samples,
                {language: 2 for language in samples},
                Path(tmp) / "out",
                ["pravega_beam", "indicconformer_int8_ctc", "indicconformer_int8_rnnt"],
                sample_count=2,
                seed=20261229,
                threads=2,
                bootstrap_replicates=100,
            )
        self.assertEqual(load_indic.call_count, 2)
        self.assertEqual(load_pravega.call_count, 4)
        self.assertEqual(len(calls), 16)
        self.assertEqual({dec for _, dec in calls}, {"ctc", "rnnt"})
        self.assertEqual({lang for lang, _ in calls}, {
            "assamese", "bengali", "hindi", "odia"
        })
        for name in ("indicconformer_int8_ctc", "indicconformer_int8_rnnt"):
            self.assertTrue(result["metrics"][name]["coverage_complete"])
            self.assertEqual(result["metrics"][name]["macro_WER"], 0.0)
            self.assertEqual(result["model_language_coverage"][name]["decoder"],
                             "CTC" if name.endswith("_ctc") else "RNNT")
        self.assertFalse(result["test_accessed"])
        self.assertFalse(result["speaker_disjoint"])


    def test_vendored_indicconformer_loader_discovers_only_present_language_heads(self):
        import importlib.util
        import json
        import sys
        import tempfile
        import types

        class FakePretrainedConfig:
            def __init__(self, **kwargs):
                pass

        class FakePreTrainedModel:
            def __init__(self, config):
                self.config = config

        class FakeTorch:
            class cuda:
                @staticmethod
                def is_available():
                    return False

            class jit:
                @staticmethod
                def load(path, map_location):
                    return ("preprocessor", path, map_location)

            @staticmethod
            def device(name):
                return name

        calls = []
        class FakeSessionOptions:
            def __init__(self):
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.execution_mode = None
                self.graph_optimization_level = None

        class FakeOrt:
            SessionOptions = FakeSessionOptions
            ExecutionMode = types.SimpleNamespace(ORT_SEQUENTIAL="sequential")
            GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_ALL="all")

            @staticmethod
            def get_available_providers():
                return ["CPUExecutionProvider"]

            @staticmethod
            def InferenceSession(path, sess_options, providers):
                calls.append((Path(path).name, providers, sess_options))
                return Path(path).name

        fake_transformers = types.ModuleType("transformers")
        fake_transformers.PretrainedConfig = FakePretrainedConfig
        fake_transformers.PreTrainedModel = FakePreTrainedModel
        fake_transformers.AutoModel = object()
        fake_transformers.AutoConfig = object()
        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.SessionOptions = FakeOrt.SessionOptions
        fake_ort.ExecutionMode = FakeOrt.ExecutionMode
        fake_ort.GraphOptimizationLevel = FakeOrt.GraphOptimizationLevel
        fake_ort.get_available_providers = FakeOrt.get_available_providers
        fake_ort.InferenceSession = FakeOrt.InferenceSession
        fake_hub = types.ModuleType("huggingface_hub")
        fake_hub.snapshot_download = lambda **_kwargs: None

        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp) / "assets"
            assets.mkdir()
            for name in (
                "preprocessor.ts", "encoder.onnx", "ctc_decoder.onnx",
                "rnnt_decoder.onnx", "joint_enc.onnx", "joint_pred.onnx",
                "joint_pre_net.onnx",
                "joint_post_net_as.onnx", "joint_post_net_bn.onnx",
                "joint_post_net_hi.onnx", "joint_post_net_or.onnx",
            ):
                (assets / name).write_bytes(b"test")
            (assets / "vocab.json").write_text(
                json.dumps({"as": [], "bn": [], "hi": [], "or": []}),
                encoding="utf-8",
            )
            (assets / "language_masks.json").write_text(
                json.dumps({"as": [], "bn": [], "hi": [], "or": [], "sat": []}),
                encoding="utf-8",
            )

            fake_package = types.ModuleType("sovereign_fast")
            fake_package.__path__ = []
            with patch.dict("sys.modules", {
                "torch": FakeTorch,
                "transformers": fake_transformers,
                "onnxruntime": fake_ort,
                "huggingface_hub": fake_hub,
                "sovereign_fast": fake_package,
            }):
                spec = importlib.util.spec_from_file_location(
                    "sovereign_test_indicconformer_model",
                    Path(__file__).resolve().parents[1] /
                    "sovereign_fast" / "indicconformer_model_onnx.py",
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                config = module.IndicASRConfig(ts_folder=tmp)
                model = module.IndicASRModel(config)

        loaded_heads = {name for name, _providers, _options in calls
                        if name.startswith("joint_post_net_")}
        self.assertEqual(loaded_heads, {
            "joint_post_net_as.onnx", "joint_post_net_bn.onnx",
            "joint_post_net_hi.onnx", "joint_post_net_or.onnx",
        })
        self.assertNotIn("joint_post_net_sat.onnx", loaded_heads)
        self.assertEqual(set(model.available_languages), {"as", "bn", "hi", "or"})
        self.assertEqual(model.d, "cpu")
        self.assertTrue(calls)
        for _name, providers, options in calls:
            self.assertEqual(providers, ["CPUExecutionProvider"])
            self.assertEqual(options.intra_op_num_threads, 1)
            self.assertEqual(options.inter_op_num_threads, 1)
            self.assertEqual(options.execution_mode, "sequential")
        with self.assertRaisesRegex(ValueError, "between 1 and 64"):
            module.IndicASRConfig(ts_folder=tmp, onnx_intra_op_threads=0)

if __name__ == "__main__":
    unittest.main(verbosity=2)
