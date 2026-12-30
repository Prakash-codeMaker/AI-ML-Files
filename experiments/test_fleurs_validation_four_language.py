import builtins
import hashlib
import json
import random

# Import binary extension modules before tests patch sys.modules with fake backends.
# patch.dict restores its full initial snapshot, so modules first imported inside
# a patched context would otherwise be removed and reinitialised by later tests.
import numpy as np
import torch
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import run_fleurs_validation_four_language as bench


@contextmanager
def fake_imports(replacements):
    """Intercept optional imports without mutating process-wide sys.modules."""
    original_import = builtins.__import__

    def intercepted(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in replacements:
            return replacements[name]
        return original_import(name, globals, locals, fromlist, level)

    with patch("builtins.__import__", side_effect=intercepted):
        yield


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
        with (
            tempfile.TemporaryDirectory() as tmp,
            fake_imports({"torch": FakeTorch, "soundfile": SimpleNamespace()}),
            patch.object(bench, "audio_to_array", return_value=[0.0] * 16000),
            patch.object(bench, "load_pravega", return_value=(object(), "local")) as load_pravega,
            patch.object(bench, "transcribe_one", return_value=("sample transcript", 0.1, None)),
            patch.object(bench, "_load_whisper", return_value=(object(), object())) as load_whisper,
            patch.object(
                bench, "_transcribe_whisper",
                side_effect=lambda _pack, _audio, lang: (
                    calls.append(lang) or ("sample transcript", 0.1)
                ),
            ),
        ):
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
        with fake_imports({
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
        with (
            tempfile.TemporaryDirectory() as tmp,
            fake_imports({"torch": FakeTorch, "soundfile": SimpleNamespace()}),
            patch.object(bench, "audio_to_array", return_value=np.zeros(16000, dtype=np.float32)),
            patch.object(bench, "load_pravega", return_value=(object(), "local")) as load_pravega,
            patch.object(bench, "transcribe_one", return_value=("sample transcript", 0.1, None)),
            patch.object(bench, "_load_vakya", return_value=object()) as load_vakya,
            patch.object(
                bench, "_transcribe_vakya",
                side_effect=lambda _model, _audio, lang: (
                    calls.append(lang) or ("sample transcript", 0.1)
                ),
            ),
        ):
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


    def test_gemini_transcribe_models_are_external_and_languages_are_explicit(self):
        self.assertEqual(bench.MODEL_GEMINI_ID, "gemini-transcribe-1")
        self.assertEqual(bench.MODEL_GEMINI_35_ID, "gemini-3.5-transcribe")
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
        self.assertIn("gemini_35_transcribe", bench.MODEL_NAMES)
        self.assertNotIn("gemini_transcribe_1", bench.DEFAULT_MODEL_NAMES)
        self.assertNotIn("gemini_35_transcribe", bench.DEFAULT_MODEL_NAMES)

    def test_gemini_api_requires_explicit_external_api_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("os.environ", {"GOOGLE_CLOUD_PROJECT": "test-project"}):
                with self.assertRaisesRegex(ValueError, "external hosted API"):
                    bench.run_benchmark(
                        {}, {}, Path(tmp) / "out", ["gemini_35_transcribe"],
                        sample_count=1, seed=1,
                    )

    def test_gemini_api_requires_auth_after_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaisesRegex(ValueError, "GOOGLE_API_KEY"):
                    bench.run_benchmark(
                        {}, {}, Path(tmp) / "out", ["gemini_35_transcribe"],
                        sample_count=1, seed=1, allow_gemini_api=True,
                    )

    def test_gemini_loader_accepts_google_api_key_without_project(self):
        class FakeGenAI:
            called = None

            @classmethod
            def Client(cls, **kwargs):
                cls.called = kwargs
                return "fake-client"

        fake_google = SimpleNamespace(genai=FakeGenAI)
        with fake_imports({"google": fake_google}):
            with patch.dict("os.environ", {
                "GOOGLE_API_KEY": "fake-google-api-key",
            }, clear=True):
                client = bench._load_gemini()

        self.assertEqual(client, "fake-client")
        self.assertEqual(FakeGenAI.called, {
            "enterprise": True,
            "api_key": "fake-google-api-key",
        })

    def test_gemini_loader_accepts_adc_project_without_api_key(self):
        class FakeGenAI:
            called = None

            @classmethod
            def Client(cls, **kwargs):
                cls.called = kwargs
                return "fake-client"

        fake_google = SimpleNamespace(genai=FakeGenAI)
        with fake_imports({"google": fake_google}):
            with patch.dict("os.environ", {
                "GOOGLE_CLOUD_PROJECT": "sovereign-test-project",
                "GOOGLE_CLOUD_LOCATION": "us",
            }, clear=True):
                client = bench._load_gemini()

        self.assertEqual(client, "fake-client")
        self.assertEqual(FakeGenAI.called, {
            "enterprise": True,
            "project": "sovereign-test-project",
            "location": "us",
        })


    def test_gemini_loader_rejects_unsupported_region_for_current_transcribe(self):
        class FakeGenAI:
            @classmethod
            def Client(cls, **kwargs):
                raise AssertionError("client must not be constructed for an unsupported region")

        fake_google = SimpleNamespace(genai=FakeGenAI)
        with fake_imports({"google": fake_google}):
            with patch.dict("os.environ", {
                "GOOGLE_CLOUD_PROJECT": "sovereign-test-project",
                "GOOGLE_CLOUD_LOCATION": "global",
            }, clear=True):
                with self.assertRaisesRegex(ValueError, "available only in Google Cloud regions"):
                    bench._load_gemini()

    def test_gemini_35_sync_transcription_uses_verbatim_and_language_hint(self):
        class FakeSoundFile:
            @staticmethod
            def write(buffer, audio, samplerate, format, subtype):
                if samplerate != 16000 or format != "WAV" or subtype != "PCM_16":
                    raise AssertionError("unexpected WAV encoding")
                buffer.write(b"fake-wav-bytes")

        class FakeAudioConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class FakeGenerateConfig:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        class FakePart:
            @staticmethod
            def from_bytes(data, mime_type):
                return {"data": data, "mime_type": mime_type}

        class FakeTypes:
            AudioTranscriptionConfig = FakeAudioConfig
            GenerateContentConfig = FakeGenerateConfig
            Part = FakePart

        class FakeModels:
            def __init__(self):
                self.args = None

            def generate_content(self, **kwargs):
                self.args = kwargs
                return SimpleNamespace(text="অসমীয়া বাক্য", parts=[])

        client = SimpleNamespace(models=FakeModels())
        with fake_imports({"soundfile": FakeSoundFile}):
            hypothesis, elapsed = bench._transcribe_gemini_35(
                (client, FakeTypes), [0.0] * 16000, "assamese"
            )
        self.assertEqual(hypothesis, "অসমীয়া বাক্য")
        self.assertGreaterEqual(elapsed, 0.0)
        args = client.models.args
        self.assertEqual(args["model"], "gemini-3.5-transcribe")
        self.assertEqual(args["contents"][0]["mime_type"], "audio/wav")
        self.assertEqual(args["contents"][0]["data"], b"fake-wav-bytes")
        config = args["config"].kwargs["audio_transcription_config"]
        self.assertEqual(config.kwargs, {
            "mode": "VERBATIM",
            "language_codes": ["as-IN"],
        })

        with fake_imports({"soundfile": FakeSoundFile}):
            current_hypothesis, current_elapsed = bench._transcribe_gemini(
                (client, FakeTypes), [0.0] * 16000, "assamese",
            )
        self.assertEqual(current_hypothesis, "অসমীয়া বাক্য")
        self.assertGreaterEqual(current_elapsed, 0.0)
        self.assertEqual(client.models.args["model"], "gemini-transcribe-1")
        current_config = client.models.args["config"].kwargs["audio_transcription_config"]
        self.assertEqual(current_config.kwargs, {
            "mode": "VERBATIM",
            "language_codes": ["as-IN"],
        })



    def test_indicconformer_checkpoint_is_pinned_and_declares_four_target_languages(self):
        self.assertEqual(
            bench.MODEL_INDICCONFORMER_ID,
            "yashwork-byte/indic-conformer-600m-int8-onnx",
        )
        self.assertEqual(len(bench.MODEL_INDICCONFORMER_REVISION), 40)
        self.assertEqual(bench.INDICCONFORMER_LANGUAGE_CODES, {
            "assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or",
        })
        self.assertEqual(set(bench.INDICCONFORMER_REQUIRED_LANGUAGE_CODES),
                         {"as", "bn", "hi", "or"})
        self.assertIn("indicconformer_int8_ctc", bench.MODEL_NAMES)
        self.assertIn("indicconformer_int8_rnnt", bench.MODEL_NAMES)
        self.assertNotIn("indicconformer_int8_ctc", bench.DEFAULT_MODEL_NAMES)
        self.assertNotIn("indicconformer_int8_rnnt", bench.DEFAULT_MODEL_NAMES)

    def test_indicconformer_loader_pins_snapshot_checks_assets_and_forces_cpu(self):
        import sys
        import types

        class FakeConfig:
            def __init__(self, ts_folder, device):
                self.ts_folder = ts_folder
                self.device = device

        class FakeModel:
            def __init__(self, config):
                self.config = config
                self.d = config.device
                self.available_languages = ["as", "bn", "hi", "or"]
                self.evaluated = False

            def eval(self):
                self.evaluated = True
                return self

        calls = {}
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

            def snapshot_download(**kwargs):
                calls.update(kwargs)
                return tmp

            fake_hub.snapshot_download = snapshot_download
            fake_ort = types.ModuleType("onnxruntime")
            fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]

            with fake_imports({
                "huggingface_hub": fake_hub,
                "onnxruntime": fake_ort,
                "sovereign_fast.indicconformer_model_onnx": fake_vendor,
            }):
                loaded = bench._load_indicconformer_int8(offline=True)

        self.assertTrue(loaded.evaluated)
        self.assertEqual(loaded.config.device, "cpu")
        self.assertEqual(calls["repo_id"], bench.MODEL_INDICCONFORMER_ID)
        self.assertEqual(calls["revision"], bench.MODEL_INDICCONFORMER_REVISION)
        self.assertEqual(calls["repo_type"], "model")
        self.assertEqual(calls["allow_patterns"], ["assets/**"])
        self.assertTrue(calls["local_files_only"])

    def test_indicconformer_loader_rejects_missing_cpu_provider(self):
        import sys
        import types

        fake_ort = types.ModuleType("onnxruntime")
        fake_ort.get_available_providers = lambda: ["CUDAExecutionProvider"]
        fake_hub = types.ModuleType("huggingface_hub")
        fake_hub.snapshot_download = lambda **_kwargs: self.fail(
            "Model download must not be reached when CPUExecutionProvider is unavailable"
        )
        fake_vendor = types.ModuleType("sovereign_fast.indicconformer_model_onnx")
        fake_vendor.IndicASRConfig = object
        fake_vendor.IndicASRModel = object
        with fake_imports({
            "onnxruntime": fake_ort,
            "huggingface_hub": fake_hub,
            "sovereign_fast.indicconformer_model_onnx": fake_vendor,
        }):
            with self.assertRaisesRegex(RuntimeError, "CPUExecutionProvider"):
                bench._load_indicconformer_int8(offline=True)

    def test_indicconformer_transcription_uses_explicit_language_and_decoder(self):
        import numpy as np
        import torch

        class FakeModel:
            def __init__(self):
                self.args = None

            def __call__(self, wav, lang_code, decoding):
                self.args = (tuple(wav.shape), wav.dtype, lang_code, decoding)
                return "ଓଡ଼ିଆ"

        model = FakeModel()
        hypothesis, elapsed = bench._transcribe_indicconformer_int8(
            model, np.zeros(1000, dtype=np.float32), "odia", "rnnt"
        )
        self.assertEqual(hypothesis, "ଓଡ଼ିଆ")
        self.assertEqual(model.args, ((1, 1600), torch.float32, "or", "rnnt"))
        self.assertGreaterEqual(elapsed, 0.0)
        with self.assertRaisesRegex(ValueError, "does not declare support"):
            bench._transcribe_indicconformer_int8(
                model, np.zeros(1600, dtype=np.float32), "urdu", "ctc"
            )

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
        with (
            tempfile.TemporaryDirectory() as tmp,
            fake_imports({"torch": FakeTorch, "soundfile": SimpleNamespace()}),
            patch.object(bench, "audio_to_array", return_value=np.zeros(16000, dtype=np.float32)),
            patch.object(bench, "load_pravega", return_value=(object(), "local")) as load_pravega,
            patch.object(bench, "transcribe_one", return_value=("sample transcript", 0.1, None)),
            patch.object(bench, "_load_indicconformer_int8", return_value=object()) as load_indic,
            patch.object(
                bench,
                "_transcribe_indicconformer_int8",
                side_effect=lambda _model, _audio, lang, dec: (
                    calls.append((lang, dec)) or ("sample transcript", 0.1)
                ),
            ),
        ):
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
            self.assertEqual(
                result["model_language_coverage"][name]["decoder"],
                "CTC" if name.endswith("_ctc") else "RNNT",
            )
        self.assertFalse(result["test_accessed"])
        self.assertFalse(result["speaker_disjoint"])


    def test_indicconformer_120m_is_pinned_and_not_default(self):
        self.assertEqual(
            bench.MODEL_INDICCONFORMER_120M_ID,
            "sulabhkatiyar/indicconformer-120m-onnx",
        )
        self.assertEqual(
            bench.MODEL_INDICCONFORMER_120M_REVISION,
            "16f1697d0631c9bb88e371fca24577efe0aa8617",
        )
        self.assertEqual(set(bench.INDICCONFORMER_120M_LANGUAGE_CODES), {
            "assamese", "bengali", "gujarati", "hindi", "kannada", "malayalam",
            "marathi", "odia", "punjabi", "tamil", "telugu", "urdu",
        })
        self.assertIn("indicconformer_120m_ctc", bench.MODEL_NAMES)
        self.assertNotIn("indicconformer_120m_ctc", bench.DEFAULT_MODEL_NAMES)

    def test_indicconformer_120m_loader_uses_pinned_lazy_cpu_backend(self):
        class FakeRuntime:
            def __init__(self, threads, offline):
                self.threads, self.offline = threads, offline
                self.model_load_seconds = {}
                self.model_file_bytes = {}
                self.loaded_language = None

        fake_vendor = SimpleNamespace(IndicConformer120MCPU=FakeRuntime)
        with fake_imports({"sovereign_fast.indicconformer_120m_onnx": fake_vendor}):
            model = bench._load_indicconformer_120m_ctc(threads=3, offline=True)
        self.assertEqual(model.threads, 3)
        self.assertTrue(model.offline)
        hypothesis, elapsed = bench._transcribe_indicconformer_120m_ctc(
            SimpleNamespace(transcribe=lambda _audio, _language: "ଓଡ଼ିଆ"),
            np.zeros(16000, dtype=np.float32),
            "odia",
        )
        self.assertEqual(hypothesis, "ଓଡ଼ିଆ")
        self.assertGreaterEqual(elapsed, 0.0)

    def test_indicconformer_120m_runner_loads_one_language_session_at_a_time(self):
        class FakeTorch:
            @staticmethod
            def set_num_threads(_value):
                return None

            @staticmethod
            def set_num_interop_threads(_value):
                return None

        class FakeRuntime:
            def __init__(self):
                self.model_load_seconds = {}
                self.model_file_bytes = {}
                self.loaded_language = None
                self.calls = []
                self.closed = False

            def load_language(self, language):
                self.loaded_language = language
                self.calls.append(("load", language))
                self.model_load_seconds[language] = 0.02
                self.model_file_bytes[language] = 493000000

            def transcribe(self, audio, language):
                if self.loaded_language != language:
                    raise AssertionError("requested language model was not loaded")
                self.calls.append(("transcribe", language))
                return "sample transcript"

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
        instances = []
        def loader(threads, offline):
            runtime = FakeRuntime()
            instances.append(runtime)
            return runtime

        with (
            tempfile.TemporaryDirectory() as tmp,
            fake_imports({"torch": FakeTorch, "soundfile": SimpleNamespace()}),
            patch.object(bench, "audio_to_array", return_value=np.zeros(16000, dtype=np.float32)),
            patch.object(bench, "load_pravega", return_value=(object(), "local")),
            patch.object(bench, "transcribe_one", return_value=("sample transcript", 0.1, None)),
            patch.object(bench, "_load_indicconformer_120m_ctc", side_effect=loader),
        ):
            result = bench.run_benchmark(
                samples,
                {language: 2 for language in samples},
                Path(tmp) / "out",
                ["pravega_beam", "indicconformer_120m_ctc"],
                sample_count=2,
                seed=20261229,
                threads=2,
                bootstrap_replicates=100,
            )
        runtime = instances[0]
        self.assertTrue(runtime.closed)
        self.assertEqual(
            [x for x in runtime.calls if x[0] == "load"],
            [("load", "assamese"), ("load", "bengali"), ("load", "hindi"), ("load", "odia")],
        )
        self.assertEqual(len([x for x in runtime.calls if x[0] == "transcribe"]), 8)
        self.assertEqual(result["model_load_seconds"]["indicconformer_120m_ctc"], {
            "all_languages": result["model_load_seconds"]["indicconformer_120m_ctc"]["all_languages"],
            "assamese": 0.02, "bengali": 0.02, "hindi": 0.02, "odia": 0.02,
        })
        self.assertEqual(result["model_language_coverage"]["indicconformer_120m_ctc"]["decoder"], "CTC")
        self.assertEqual(result["model_language_coverage"]["indicconformer_120m_ctc"]["device"], "CPUExecutionProvider")
        self.assertEqual(result["model_language_coverage"]["indicconformer_120m_ctc"]["per_language_onnx_size_mb_approx"], 470)
        self.assertTrue(result["metrics"]["indicconformer_120m_ctc"]["coverage_complete"])
        self.assertFalse(result["test_accessed"])
        self.assertFalse(result["speaker_disjoint"])


    def test_saaras_v4_is_an_explicit_external_four_language_comparator(self):
        self.assertIn("saaras_v4", bench.MODEL_NAMES)
        self.assertNotIn("saaras_v4", bench.DEFAULT_MODEL_NAMES)
        self.assertEqual(bench.MODEL_SAARAS_ID, "saaras:v4")
        self.assertEqual(bench.SAARAS_LANGUAGE_CODES, {
            "assamese": "as-IN",
            "bengali": "bn-IN",
            "hindi": "hi-IN",
            "odia": "od-IN",
        })

    def test_saaras_requires_explicit_external_api_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaisesRegex(ValueError, "external hosted API"):
                    bench.run_benchmark(
                        {}, {}, Path(tmp) / "out", ["saaras_v4"],
                        sample_count=1, seed=1,
                    )

    def test_saaras_requires_api_key_after_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaisesRegex(ValueError, "SARVAM_API_KEY"):
                    bench.run_benchmark(
                        {}, {}, Path(tmp) / "out", ["saaras_v4"],
                        sample_count=1, seed=1, allow_saaras_api=True,
                    )

    def test_saaras_loader_uses_local_subscription_key(self):
        class FakeSarvamAI:
            called = None

            def __init__(self, **kwargs):
                type(self).called = kwargs

        with fake_imports({"sarvamai": SimpleNamespace(SarvamAI=FakeSarvamAI)}):
            with patch.dict("os.environ", {
                "SARVAM_API_KEY": "fake-sarvam-key",
            }, clear=True):
                client = bench._load_saaras()

        self.assertIsInstance(client, FakeSarvamAI)
        self.assertEqual(FakeSarvamAI.called, {
            "api_subscription_key": "fake-sarvam-key",
        })

    def test_saaras_transcription_uses_native_transcribe_mode_and_odia_code(self):
        calls = {}

        class FakeSoundFile:
            @staticmethod
            def write(file, audio, samplerate, format, subtype):
                if samplerate != 16000 or format != "WAV" or subtype != "PCM_16":
                    raise AssertionError("unexpected Saaras WAV format")
                file.write(b"fake-wav-payload")

        class FakeSpeechToText:
            def transcribe(self, **kwargs):
                calls.update(kwargs)
                calls["payload"] = kwargs["file"].read()
                return SimpleNamespace(transcript="ଓଡ଼ିଆ ପରୀକ୍ଷା")

        client = SimpleNamespace(speech_to_text=FakeSpeechToText())
        with fake_imports({"soundfile": FakeSoundFile}):
            hypothesis, elapsed = bench._transcribe_saaras(
                client, np.zeros(16000, dtype=np.float32), "odia"
            )

        self.assertEqual(hypothesis, "ଓଡ଼ିଆ ପରୀକ୍ଷା")
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertEqual(calls["model"], "saaras:v4")
        self.assertEqual(calls["mode"], "transcribe")
        self.assertEqual(calls["language_code"], "od-IN")
        self.assertEqual(calls["payload"], b"fake-wav-payload")

    def test_saaras_rest_rejects_audio_longer_than_30_seconds_before_request(self):
        calls = []

        class FakeSpeechToText:
            def transcribe(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(transcript="should not run")

        client = SimpleNamespace(speech_to_text=FakeSpeechToText())
        with self.assertRaisesRegex(ValueError, "at most 30 seconds"):
            bench._transcribe_saaras(
                client, np.zeros(30 * 16000 + 1, dtype=np.float32), "hindi"
            )
        self.assertEqual(calls, [])

    def test_saaras_batch_preflight_rejects_all_overlimit_clips_before_api(self):
        class FakeTorch:
            @staticmethod
            def set_num_threads(_value):
                return None

            @staticmethod
            def set_num_interop_threads(_value):
                return None

        samples = {
            info["name"]: [{
                "id": index,
                "transcription": "sample transcript",
                "audio": {"bytes": f"{info['name']}-{index}".encode()},
            } for index in range(1)]
            for info in bench.LANGUAGES.values()
        }
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", {"SARVAM_API_KEY": "test-key"}, clear=True),
            fake_imports({"soundfile": SimpleNamespace(), "torch": FakeTorch}),
            patch.object(bench, "source_audio_sha256", return_value="a" * 64),
            patch.object(
                bench, "audio_to_array",
                return_value=np.zeros(31 * 16000, dtype=np.float32),
            ),
            patch.object(bench, "_load_saaras") as loader,
        ):
            with self.assertRaisesRegex(ValueError, "preflight found"):
                bench.run_benchmark(
                    samples,
                    {language: 1 for language in samples},
                    Path(tmp) / "out",
                    ["pravega_beam", "saaras_v4"],
                    sample_count=1,
                    seed=1,
                    allow_saaras_api=True,
                )
            loader.assert_not_called()


    def test_official_sravaani_15_is_pinned_and_not_in_default_models(self):
        self.assertIn("sravaani_15_official", bench.MODEL_NAMES)
        self.assertNotIn("sravaani_15_official", bench.DEFAULT_MODEL_NAMES)
        self.assertEqual(
            bench.MODEL_SRAVAANI15_ID,
            "ARTPARK-IISc/SraVaani-1.5",
        )
        self.assertEqual(
            bench.MODEL_SRAVAANI15_REVISION,
            "5b421b22c0476987a216619b3705981d294826ad",
        )
        self.assertEqual(bench.SRAVAANI15_LANGUAGE_CODES, {
            "assamese": "as",
            "bengali": "bn",
            "hindi": "hi",
            "odia": "or",
        })

    def test_official_sravaani_15_requires_explicit_gated_download_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaisesRegex(ValueError, "gated"):
                    bench.run_benchmark(
                        {}, {}, Path(tmp) / "out",
                        ["sravaani_15_official"],
                        sample_count=1, seed=1,
                    )

    def test_official_sravaani_15_requires_authorized_hf_token(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict("os.environ", {}, clear=True):
                with self.assertRaisesRegex(ValueError, "HF_TOKEN"):
                    bench.run_benchmark(
                        {}, {}, Path(tmp) / "out",
                        ["sravaani_15_official"],
                        sample_count=1, seed=1,
                        allow_sravaani15_official=True,
                    )

    def test_official_sravaani_15_loader_pins_revision_and_uses_local_hf_token(self):
        calls = {}

        class FakeModel:
            def to(self, device):
                calls["device"] = device
                return self

            def eval(self):
                calls["eval"] = True
                return self

        class FakeAutoModel:
            @staticmethod
            def from_pretrained(*args, **kwargs):
                calls["repo"] = args[0]
                calls.update(kwargs)
                return FakeModel()

        with fake_imports({"transformers": SimpleNamespace(AutoModel=FakeAutoModel)}):
            with patch.dict("os.environ", {"HF_TOKEN": "fake-hf-token"}, clear=True):
                model = bench._load_sravaani15_official(offline=False)

        self.assertIsInstance(model, FakeModel)
        self.assertEqual(calls["repo"], "ARTPARK-IISc/SraVaani-1.5")
        self.assertEqual(calls["revision"], "5b421b22c0476987a216619b3705981d294826ad")
        self.assertEqual(calls["token"], "fake-hf-token")
        self.assertTrue(calls["trust_remote_code"])
        self.assertFalse(calls["local_files_only"])
        self.assertEqual(calls["device"], "cpu")
        self.assertTrue(calls["eval"])

    def test_official_sravaani_15_transcribes_with_language_restriction(self):
        calls = {}

        class FakeSoundFile:
            @staticmethod
            def write(file, audio, samplerate, format, subtype):
                calls["sample_rate"] = samplerate
                calls["format"] = format
                calls["subtype"] = subtype
                Path(file).write_bytes(b"fake-sravaani-wav")

        class FakeModel:
            def transcribe(self, files, **kwargs):
                calls["file_exists"] = Path(files[0]).is_file()
                calls["file_payload"] = Path(files[0]).read_bytes()
                calls.update(kwargs)
                return [SimpleNamespace(text="ଓଡ଼ିଆ ଉଦାହରଣ")]

        with fake_imports({"soundfile": FakeSoundFile}):
            hypothesis, elapsed = bench._transcribe_sravaani15_official(
                FakeModel(), np.zeros(16000, dtype=np.float32), "odia",
            )

        self.assertEqual(hypothesis, "ଓଡ଼ିଆ ଉଦାହରଣ")
        self.assertGreaterEqual(elapsed, 0.0)
        self.assertTrue(calls["file_exists"])
        self.assertEqual(calls["file_payload"], b"fake-sravaani-wav")
        self.assertEqual(calls["languages"], ["or"])
        self.assertTrue(calls["return_hypotheses"])
        self.assertEqual(calls["sample_rate"], 16000)
        self.assertEqual(calls["format"], "WAV")
        self.assertEqual(calls["subtype"], "PCM_16")

if __name__ == "__main__":
    unittest.main(verbosity=2)
