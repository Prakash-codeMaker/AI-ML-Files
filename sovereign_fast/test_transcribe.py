import builtins
import json
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import transcribe as cli
from transcribe import normalize_language, resolve_engine, transcribe_one, load_indicconformer_int8, load_indicconformer_120m


@contextmanager
def fake_imports(replacements):
    """Intercept test-only dependencies without mutating process-wide sys.modules."""
    original_import = builtins.__import__

    def intercepted(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in replacements:
            return replacements[name]
        return original_import(name, globals, locals, fromlist, level)

    with patch("builtins.__import__", side_effect=intercepted):
        yield


class LanguageResolutionTests(unittest.TestCase):
    def test_all_twelve_language_names(self):
        expected = {
            "Assamese": "assamese", "Bengali": "bengali",
            "Gujarati": "gujarati", "Hindi": "hindi",
            "Kannada": "kannada", "Malayalam": "malayalam",
            "Marathi": "marathi", "Odia": "odia", "Punjabi": "punjabi",
            "Tamil": "tamil", "Telugu": "telugu", "Urdu": "urdu",
        }
        for source, target in expected.items():
            with self.subTest(source=source):
                self.assertEqual(normalize_language(source), target)

    def test_language_codes(self):
        for code, language in {
            "as": "assamese", "bn": "bengali", "gu": "gujarati",
            "hi": "hindi", "kn": "kannada", "ml": "malayalam",
            "mr": "marathi", "or": "odia", "pa": "punjabi",
            "ta": "tamil", "te": "telugu", "ur": "urdu",
        }.items():
            with self.subTest(code=code):
                self.assertEqual(normalize_language(code), language)

    def test_unknown_language_is_rejected(self):
        with self.assertRaises(ValueError):
            normalize_language("English")


class RoutingTests(unittest.TestCase):
    def test_fast_mode_uses_int8_for_supported_languages(self):
        for language in ("Bengali", "Hindi", "Kannada", "Malayalam",
                         "Marathi", "Punjabi", "Tamil", "Telugu"):
            route = resolve_engine(language, "fast")
            with self.subTest(language=language):
                self.assertEqual(route["backend"], "sravaani_int8")
                self.assertEqual(route["decoder"], "greedy")

    def test_fast_mode_falls_back_to_pravega_for_other_four(self):
        for language in ("Assamese", "Gujarati", "Odia", "Urdu"):
            route = resolve_engine(language, "fast")
            with self.subTest(language=language):
                self.assertEqual(route["backend"], "pravega")
                self.assertEqual(route["decoder"], "greedy")

    def test_streaming_mode_uses_pravega_streaming_for_all_languages(self):
        for language in ("Assamese", "Bengali", "Gujarati", "Hindi",
                         "Kannada", "Malayalam", "Marathi", "Odia",
                         "Punjabi", "Tamil", "Telugu", "Urdu"):
            route = resolve_engine(language, "streaming")
            with self.subTest(language=language):
                self.assertEqual(route["backend"], "pravega_streaming")
                self.assertEqual(route["decoder"], "greedy")

    def test_balanced_mode_uses_pravega_greedy_for_all_languages(self):
        for language in ("Bengali", "Assamese", "Urdu"):
            route = resolve_engine(language, "balanced")
            with self.subTest(language=language):
                self.assertEqual(route["backend"], "pravega")
                self.assertEqual(route["decoder"], "greedy")

    def test_accuracy_mode_uses_pravega_beam(self):
        route = resolve_engine("hi", "accuracy")
        self.assertEqual(route["backend"], "pravega")
        self.assertEqual(route["decoder"], "beam")

    def test_invalid_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_engine("Hindi", "turbo")

    def test_indiccontext_preview_mode_is_exposed_by_cli_parser(self):
        args = cli.build_parser().parse_args([
            "recording.wav", "--language", "Hindi", "--mode", "indiccontext-preview",
        ])
        self.assertEqual(args.mode, "indiccontext-preview")
        self.assertEqual(args.language, "Hindi")




class _FakeStreamingSession:
    def __init__(self):
        self.text = ""
        self.accepted = []

    def accept(self, chunk):
        self.accepted.append(len(chunk))
        self.text = f"partial-{len(self.accepted)}"

    def finish(self):
        return "final transcript"


class _FakeStreamingModel:
    def __init__(self):
        self.session = _FakeStreamingSession()
        self.language = None

    def stream(self, language):
        self.language = language
        return self.session


class StreamingExecutionTests(unittest.TestCase):
    def test_emits_incremental_partials_and_measures_first_partial(self):
        model = _FakeStreamingModel()
        route = resolve_engine("Hindi", "streaming")
        updates = []
        audio = [0.0] * 11000  # 2 full 320 ms chunks and one final partial chunk
        text, elapsed, first_partial_ms = transcribe_one(
            model, route, audio, duration=11000 / 16000,
            on_partial=updates.append,
        )
        self.assertEqual(model.language, "hi")
        self.assertEqual(model.session.accepted, [5120, 5120, 760])
        self.assertEqual(text, "final transcript")
        self.assertEqual(updates, ["partial-1", "partial-2", "partial-3", "final transcript"])
        self.assertIsNotNone(first_partial_ms)
        self.assertGreaterEqual(first_partial_ms, 0.0)
        self.assertGreaterEqual(elapsed * 1000.0, first_partial_ms)



class IndicConformerRoutingTests(unittest.TestCase):
    def test_explicit_indicconformer_modes_cover_only_the_four_measured_languages(self):
        for language, code in {
            "Assamese": "as", "Bengali": "bn", "Hindi": "hi", "Odia": "or",
        }.items():
            for mode, decoder in (
                ("indicconformer-ctc", "ctc"),
                ("indicconformer-rnnt", "rnnt"),
            ):
                with self.subTest(language=language, mode=mode):
                    route = resolve_engine(language, mode)
                    self.assertEqual(route["backend"], "indicconformer_int8")
                    self.assertEqual(route["decoder"], decoder)
                    self.assertEqual(route["language"], language.lower())
        for language in ("Gujarati", "Punjabi", "Tamil", "Urdu"):
            with self.subTest(language=language):
                with self.assertRaisesRegex(ValueError, "supports only"):
                    resolve_engine(language, "indicconformer-ctc")

    def test_indiccontext_preview_routes_rnnt_for_bengali_hindi_and_pravega_fallbacks(self):
        for language in ("Bengali", "Hindi"):
            with self.subTest(language=language):
                route = resolve_engine(language, "indiccontext-preview")
                self.assertEqual(route["backend"], "indicconformer_int8")
                self.assertEqual(route["decoder"], "rnnt")
        for language in ("Assamese", "Odia"):
            with self.subTest(language=language):
                route = resolve_engine(language, "indiccontext-preview")
                self.assertEqual(route["backend"], "pravega")
                self.assertEqual(route["decoder"], "beam")
        for language in ("Gujarati", "Punjabi", "Tamil"):
            with self.subTest(language=language):
                with self.assertRaisesRegex(ValueError, "limited to"):
                    resolve_engine(language, "indiccontext-preview")

    def test_fast_and_accuracy_defaults_are_unchanged(self):
        self.assertEqual(resolve_engine("Hindi", "fast")["backend"], "sravaani_int8")
        self.assertEqual(resolve_engine("Odia", "fast")["backend"], "pravega")
        self.assertEqual(resolve_engine("Hindi", "accuracy")["backend"], "pravega")
        self.assertEqual(resolve_engine("Hindi", "accuracy")["decoder"], "beam")

    def test_indicconformer_inference_passes_language_and_decoder_on_cpu_tensor(self):
        import numpy as np

        class FakeTensor:
            def __init__(self, array):
                self.array = array
                self.dtype = "float32"
                self.shape = array.shape

            def float(self):
                return self

            def unsqueeze(self, axis):
                self.shape = (1, *self.shape)
                return self

        class FakeTorch:
            @staticmethod
            def from_numpy(array):
                return FakeTensor(array)

            class inference_mode:
                def __enter__(self):
                    return self

                def __exit__(self, *_args):
                    return False

        class FakeModel:
            def __init__(self):
                self.args = None

            def __call__(self, wav, language_code, decoding):
                self.args = (wav.shape, language_code, decoding)
                return "नमस्कार"

        model = FakeModel()
        route = resolve_engine("Hindi", "indicconformer-ctc")
        with fake_imports({"torch": FakeTorch}):
            text, elapsed, first_partial = transcribe_one(
                model, route, np.zeros(1000, dtype=np.float32), duration=0.1,
            )
        self.assertEqual(text, "नमस्कार")
        self.assertEqual(model.args, ((1, 1600), "hi", "ctc"))
        self.assertIsNone(first_partial)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_indicconformer_loader_pins_public_revision_and_requires_cpu_provider(self):
        import sys
        import tempfile
        import types

        class FakeTorch:
            @staticmethod
            def set_num_threads(_threads):
                return None

            @staticmethod
            def set_num_interop_threads(_threads):
                return None

        class FakeModel:
            def __init__(self, config):
                self.config = config
                self.d = "cpu"
                self.available_languages = ["as", "bn", "hi", "or"]

            def eval(self):
                self.evaluated = True
                return self

        calls = {}
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp) / "assets"
            assets.mkdir()
            for filename in cli.INDICCONFORMER_REQUIRED_ASSETS:
                (assets / filename).write_bytes(b"test")

            class FakeConfig:
                def __init__(self, ts_folder, device, onnx_intra_op_threads):
                    self.ts_folder, self.device = ts_folder, device
                    self.onnx_intra_op_threads = onnx_intra_op_threads

            fake_vendor = types.ModuleType("indicconformer_model_onnx")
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
                "torch": FakeTorch,
                "huggingface_hub": fake_hub,
                "onnxruntime": fake_ort,
                "indicconformer_model_onnx": fake_vendor,
            }):
                model, model_path = load_indicconformer_int8("ctc", threads=2, offline=True)

        self.assertEqual(model_path, tmp)
        self.assertEqual(model.config.device, "cpu")
        self.assertEqual(model.config.onnx_intra_op_threads, 2)
        self.assertTrue(model.evaluated)
        self.assertEqual(calls["repo_id"], cli.INDICCONFORMER_REPO)
        self.assertEqual(calls["revision"], cli.INDICCONFORMER_REV)
        self.assertEqual(calls["allow_patterns"], ["assets/**"])
        self.assertTrue(calls["local_files_only"])



class IndicConformer120MTests(unittest.TestCase):
    def test_explicit_120m_route_covers_all_twelve_declared_languages_only(self):
        expected = {
            "Assamese": "as", "Bengali": "bn", "Gujarati": "gu", "Hindi": "hi",
            "Kannada": "kn", "Malayalam": "ml", "Marathi": "mr", "Odia": "or",
            "Punjabi": "pa", "Tamil": "ta", "Telugu": "te", "Urdu": "ur",
        }
        for language, code in expected.items():
            route = resolve_engine(language, "indicconformer-120m")
            with self.subTest(language=language):
                self.assertEqual(route["backend"], "indicconformer_120m_ctc")
                self.assertEqual(route["decoder"], "ctc")
                self.assertEqual(route["language"], language.lower())
                self.assertEqual(cli.INDICCONFORMER_120M_LANGUAGES[route["language"]], code)
        with self.assertRaises(ValueError):
            resolve_engine("English", "indicconformer-120m")

    def test_fast_default_remains_unchanged_after_120m_candidate(self):
        self.assertEqual(resolve_engine("Hindi", "fast")["backend"], "sravaani_int8")
        self.assertEqual(resolve_engine("Assamese", "fast")["backend"], "pravega")
        self.assertEqual(resolve_engine("Odia", "accuracy")["backend"], "pravega")
        self.assertEqual(resolve_engine("Hindi", "balanced")["decoder"], "greedy")

    def test_nemo_preprocessor_matches_documented_shape_and_parameters(self):
        import numpy as np
        from indicconformer_120m_onnx import nemo_mel_spectrogram

        class FakeFeatures:
            def __init__(self):
                self.kwargs = None
                self.audio = None

            def melspectrogram(self, **kwargs):
                self.kwargs = kwargs
                self.audio = kwargs["y"].copy()
                values = np.tile(np.linspace(0.1, 1.0, 12, dtype=np.float32), (80, 1))
                return values

        features = FakeFeatures()
        fake_librosa = types.SimpleNamespace(feature=features)
        output = nemo_mel_spectrogram(
            np.asarray([1.0, 0.5, 0.25, 0.125], dtype=np.float32),
            fake_librosa, np,
        )
        self.assertEqual(output.shape, (80, 12))
        self.assertEqual(output.dtype, np.float32)
        self.assertTrue(np.isfinite(output).all())
        self.assertEqual(features.kwargs["n_fft"], 512)
        self.assertEqual(features.kwargs["hop_length"], 160)
        self.assertEqual(features.kwargs["win_length"], 400)
        self.assertEqual(features.kwargs["n_mels"], 80)
        self.assertEqual(features.kwargs["norm"], "slaney")
        self.assertEqual(features.kwargs["power"], 2.0)
        self.assertEqual(features.kwargs["fmax"], 8000)
        self.assertAlmostEqual(float(features.audio[1]), 0.5 - 0.97 * 1.0, places=6)

    def test_ctc_greedy_decoder_collapses_repeats_and_blanks(self):
        import numpy as np
        from indicconformer_120m_onnx import ctc_greedy_decode

        vocab = ["▁nam", "aste", "▁duniya"]
        ids = [0, 0, 3, 1, 1, 2, 3]
        logits = np.full((1, len(ids), len(vocab) + 1), -5.0, dtype=np.float32)
        for row, token in enumerate(ids):
            logits[0, row, token] = 5.0
        self.assertEqual(ctc_greedy_decode(logits, vocab, np), "namaste duniya")

    def test_120m_runtime_pins_files_and_keeps_only_selected_language_loaded(self):
        import numpy as np
        from indicconformer_120m_onnx import (
            IndicConformer120MCPU, REPO_ID, REVISION,
        )

        calls = []
        class FakeSessionOptions:
            pass

        class FakeSession:
            def __init__(self, model_path, sess_options, providers):
                self.model_path = model_path
                self.providers = providers
                self.closed = False

            def get_providers(self):
                return self.providers

            def get_inputs(self):
                return [types.SimpleNamespace(name="audio_signal"),
                        types.SimpleNamespace(name="length")]

            def get_outputs(self):
                return [types.SimpleNamespace(name="logits")]

            def run(self, _outputs, inputs):
                self.inputs = inputs
                ids = [0, 1, 2, 3]
                # CTC contract: output dimension is len(vocab) + one final blank class.
                logits = np.full((1, len(ids), 5), -4.0, dtype=np.float32)
                for row, token in enumerate(ids):
                    logits[0, row, token] = 4.0
                return [logits]

        class FakeOrt:
            SessionOptions = FakeSessionOptions
            ExecutionMode = types.SimpleNamespace(ORT_SEQUENTIAL=1)
            GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_ALL=1)
            @staticmethod
            def get_available_providers():
                return ["CPUExecutionProvider"]
            @staticmethod
            def InferenceSession(model_path, sess_options, providers):
                session = FakeSession(model_path, sess_options, providers)
                calls.append(("session", Path(model_path).parent.name, providers))
                return session

        class FakeFeatures:
            @staticmethod
            def melspectrogram(**kwargs):
                return np.tile(np.linspace(0.1, 1.0, 16, dtype=np.float32), (80, 1))

        fake_librosa = types.SimpleNamespace(feature=FakeFeatures())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def download(repo_id, filename, revision, repo_type, local_files_only):
                self.assertEqual(repo_id, REPO_ID)
                self.assertEqual(revision, REVISION)
                self.assertEqual(repo_type, "model")
                self.assertTrue(local_files_only)
                target = root / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                if filename.endswith("vocab.json"):
                    target.write_text(json.dumps(["▁hi", "▁nam", "▁or", "▁iya"]), encoding="utf-8")
                else:
                    target.write_bytes(b"onnx-test-placeholder")
                calls.append(("download", filename))
                return str(target)

            fake_hub = types.ModuleType("huggingface_hub")
            fake_hub.hf_hub_download = download
            with fake_imports({
                "onnxruntime": FakeOrt,
                "librosa": fake_librosa,
                "huggingface_hub": fake_hub,
            }):
                runtime = IndicConformer120MCPU(threads=2, offline=True)
                first = runtime.transcribe(np.ones(16000, dtype=np.float32), "hindi")
                self.assertEqual(first, "hi nam or iya")
                first_session = runtime.session
                runtime.transcribe(np.ones(16000, dtype=np.float32), "hindi")
                self.assertIs(runtime.session, first_session)
                self.assertEqual(runtime.loaded_language, "hindi")
                runtime.transcribe(np.ones(16000, dtype=np.float32), "odia")
                self.assertEqual(runtime.loaded_language, "odia")
                self.assertIsNot(runtime.session, first_session)
                self.assertEqual(len([x for x in calls if x[0] == "session"]), 2)
                self.assertEqual(runtime.model_file_bytes["hindi"], len(b"onnx-test-placeholder"))
                self.assertGreaterEqual(runtime.model_load_seconds["hindi"], 0.0)
                self.assertEqual(runtime.session.get_providers(), ["CPUExecutionProvider"])
                runtime.close()

    def test_cli_120m_mode_uses_transcribe_and_returns_native_script(self):
        class FakeModel:
            def __init__(self):
                self.args = None

            def transcribe(self, audio, language):
                self.args = (audio, language)
                return "ଓଡ଼ିଆ"

        import numpy as np
        model = FakeModel()
        route = resolve_engine("Odia", "indicconformer-120m")
        with patch.object(cli, "time", cli.time):
            text, elapsed, partial = transcribe_one(
                model, route, np.zeros(16000, dtype=np.float32), duration=1.0,
            )
        self.assertEqual(text, "ଓଡ଼ିଆ")
        self.assertEqual(model.args[1], "odia")
        self.assertIsNone(partial)
        self.assertGreaterEqual(elapsed, 0.0)




class IndicConformer120MCLITests(unittest.TestCase):
    def test_120m_mode_route_is_explicit_for_all_twelve_languages(self):
        expected = {
            "Assamese": "as", "Bengali": "bn", "Gujarati": "gu", "Hindi": "hi",
            "Kannada": "kn", "Malayalam": "ml", "Marathi": "mr", "Odia": "or",
            "Punjabi": "pa", "Tamil": "ta", "Telugu": "te", "Urdu": "ur",
        }
        for name, code in expected.items():
            route = resolve_engine(name, "indicconformer-120m")
            self.assertEqual(route["backend"], "indicconformer_120m_ctc")
            self.assertEqual(route["decoder"], "ctc")
            self.assertEqual(route["language"], name.lower())
            self.assertEqual(cli.INDICCONFORMER_120M_LANGUAGES[route["language"]], code)
        with self.assertRaises(ValueError):
            resolve_engine("English", "indicconformer-120m")

    def test_120m_loader_pins_revision_and_selects_cpu_session(self):
        class FakeRuntime:
            def __init__(self, threads, offline):
                self.threads = threads
                self.offline = offline
                self.loaded = None

            def load_language(self, language):
                self.loaded = language
                return f"/cache/{language}/model.onnx"

        fake_module = types.SimpleNamespace(IndicConformer120MCPU=FakeRuntime)
        with fake_imports({"indicconformer_120m_onnx": fake_module}):
            model, model_path = load_indicconformer_120m("Odia", threads=2, offline=True)

        self.assertEqual(model.threads, 2)
        self.assertTrue(model.offline)
        self.assertEqual(model.loaded, "odia")
        self.assertEqual(model_path, "/cache/odia/model.onnx")
        self.assertEqual(cli.INDICCONFORMER_120M_REPO, "sulabhkatiyar/indicconformer-120m-onnx")
        self.assertEqual(cli.INDICCONFORMER_120M_REV, "16f1697d0631c9bb88e371fca24577efe0aa8617")

    def test_transcribe_one_dispatches_to_120m_native_script_backend(self):
        import numpy as np

        class FakeModel:
            def __init__(self):
                self.args = None

            def transcribe(self, audio, language):
                self.args = (audio.shape, language)
                return "ଓଡ଼ିଆ"

        model = FakeModel()
        route = resolve_engine("Odia", "indicconformer-120m")
        text, elapsed, partial = transcribe_one(
            model, route, np.zeros(16000, dtype=np.float32), duration=1.0,
        )
        self.assertEqual(text, "ଓଡ଼ିଆ")
        self.assertEqual(model.args, ((16000,), "odia"))
        self.assertIsNone(partial)
        self.assertGreaterEqual(elapsed, 0.0)

    def test_existing_fast_route_is_not_changed_by_120m_mode(self):
        for language in ("Bengali", "Hindi", "Kannada", "Malayalam",
                         "Marathi", "Punjabi", "Tamil", "Telugu"):
            self.assertEqual(resolve_engine(language, "fast")["backend"], "sravaani_int8")
        for language in ("Assamese", "Gujarati", "Odia", "Urdu"):
            self.assertEqual(resolve_engine(language, "fast")["backend"], "pravega")




class IndicConformer120MRuntimeTests(unittest.TestCase):
    def test_neMo_mel_features_are_80_bin_normalized_float32(self):
        import numpy as np
        from indicconformer_120m_onnx import nemo_mel_spectrogram

        class FakeFeatures:
            def __init__(self):
                self.kwargs = None
                self.audio = None

            def melspectrogram(self, **kwargs):
                self.kwargs = kwargs
                self.audio = kwargs["y"].copy()
                return np.tile(np.linspace(0.1, 1.0, 12, dtype=np.float32), (80, 1))

        features = FakeFeatures()
        result = nemo_mel_spectrogram(
            np.asarray([1.0, 0.5, 0.25, 0.125], dtype=np.float32),
            types.SimpleNamespace(feature=features),
            np,
        )
        self.assertEqual(result.shape, (80, 12))
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isfinite(result).all())
        self.assertEqual(features.kwargs["n_fft"], 512)
        self.assertEqual(features.kwargs["hop_length"], 160)
        self.assertEqual(features.kwargs["win_length"], 400)
        self.assertEqual(features.kwargs["n_mels"], 80)
        self.assertEqual(features.kwargs["norm"], "slaney")
        self.assertEqual(features.kwargs["power"], 2.0)
        self.assertAlmostEqual(float(features.audio[1]), 0.5 - 0.97, places=6)

    def test_ctc_decoder_collapses_repeats_and_removes_blank(self):
        import numpy as np
        from indicconformer_120m_onnx import ctc_greedy_decode

        vocab = ["▁nam", "aste", "▁duniya"]
        ids = [0, 0, 3, 1, 1, 2, 3]
        logits = np.full((1, len(ids), len(vocab) + 1), -5.0, dtype=np.float32)
        for row, token in enumerate(ids):
            logits[0, row, token] = 5.0
        self.assertEqual(ctc_greedy_decode(logits, vocab, np), "namaste duniya")

    def test_120m_runtime_is_pinned_cpu_only_and_lazy_per_language(self):
        import numpy as np
        from indicconformer_120m_onnx import IndicConformer120MCPU, REPO_ID, REVISION

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            downloads = []
            sessions = []

            class FakeSessionOptions:
                intra_op_num_threads = 0
                inter_op_num_threads = 0
                execution_mode = None
                graph_optimization_level = None

            class FakeSession:
                def __init__(self, model_path, sess_options, providers):
                    self.model_path = model_path
                    self.providers = providers
                    self.inputs = None
                    sessions.append(self)

                def get_providers(self):
                    return self.providers

                def get_inputs(self):
                    return [types.SimpleNamespace(name="audio_signal"),
                            types.SimpleNamespace(name="length")]

                def get_outputs(self):
                    return [types.SimpleNamespace(name="logits")]

                def run(self, _outputs, inputs):
                    self.inputs = inputs
                    token_ids = [0, 1, 3]
                    logits = np.full((1, len(token_ids), 4), -3.0, dtype=np.float32)
                    for row, token in enumerate(token_ids):
                        logits[0, row, token] = 3.0
                    return [logits]

            class FakeOrt:
                SessionOptions = FakeSessionOptions
                ExecutionMode = types.SimpleNamespace(ORT_SEQUENTIAL=1)
                GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_ALL=1)

                @staticmethod
                def get_available_providers():
                    return ["CPUExecutionProvider"]

                @staticmethod
                def InferenceSession(model_path, sess_options, providers):
                    return FakeSession(model_path, sess_options, providers)

            class FakeFeatures:
                @staticmethod
                def melspectrogram(**kwargs):
                    return np.tile(
                        np.linspace(0.1, 1.0, 12, dtype=np.float32),
                        (80, 1),
                    )

            fake_librosa = types.SimpleNamespace(feature=FakeFeatures())

            def fake_download(repo_id, filename, revision, repo_type, local_files_only):
                self.assertEqual(repo_id, REPO_ID)
                self.assertEqual(revision, REVISION)
                self.assertEqual(repo_type, "model")
                self.assertTrue(local_files_only)
                path = root / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                if filename.endswith("vocab.json"):
                    path.write_text(json.dumps(["▁ନମ", "ସ୍ତେ", "▁ଓଡ଼ିଆ"]), encoding="utf-8")
                else:
                    path.write_bytes(b"fake-onnx")
                downloads.append(filename)
                return str(path)

            fake_hub = types.SimpleNamespace(hf_hub_download=fake_download)
            with fake_imports({
                "librosa": fake_librosa,
                "onnxruntime": FakeOrt,
                "huggingface_hub": fake_hub,
            }):
                runtime = IndicConformer120MCPU(threads=2, offline=True)
                first = runtime.transcribe(np.ones(16000, dtype=np.float32), "assamese")
                first_session = runtime.session
                runtime.transcribe(np.ones(16000, dtype=np.float32), "assamese")
                self.assertIs(runtime.session, first_session)
                runtime.transcribe(np.ones(16000, dtype=np.float32), "odia")
                self.assertEqual(runtime.loaded_language, "odia")
                self.assertEqual(runtime.session.get_providers(), ["CPUExecutionProvider"])
                self.assertEqual(len(sessions), 2)
                self.assertEqual(len(downloads), 4)
                self.assertEqual(runtime.model_file_bytes["assamese"], len(b"fake-onnx"))
                self.assertGreaterEqual(runtime.model_load_seconds["assamese"], 0.0)
                self.assertIsNotNone(first)
                runtime.close()

    def test_120m_runtime_rejects_missing_cpu_provider(self):
        import sys
        import types
        from indicconformer_120m_onnx import IndicConformer120MCPU

        class FakeSessionOptions:
            pass

        class FakeOrt:
            SessionOptions = FakeSessionOptions
            ExecutionMode = types.SimpleNamespace(ORT_SEQUENTIAL=1)
            GraphOptimizationLevel = types.SimpleNamespace(ORT_ENABLE_ALL=1)

            @staticmethod
            def get_available_providers():
                return ["CUDAExecutionProvider"]

        fake_librosa = types.SimpleNamespace(feature=types.SimpleNamespace())
        fake_hub = types.SimpleNamespace(hf_hub_download=lambda **_kwargs: self.fail("download must not occur"))
        with fake_imports({
            "librosa": fake_librosa,
            "onnxruntime": FakeOrt,
            "huggingface_hub": fake_hub,
        }):
            with self.assertRaisesRegex(RuntimeError, "CPUExecutionProvider"):
                IndicConformer120MCPU(threads=2, offline=True)



if __name__ == "__main__":
    unittest.main()
