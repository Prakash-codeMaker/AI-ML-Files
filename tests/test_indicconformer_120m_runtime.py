"""Synthetic tests for the pinned IndicConformer-120M CPU ONNX runtime.

No model download, audio, network access or inference is performed.
"""
from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from sovereign_fast.indicconformer_120m_onnx import (
    IndicConformer120MCPU,
    LANGUAGE_CODES,
    REVISION,
    REPO_ID,
    ctc_greedy_decode,
)


class FakeLogits:
    ndim = 2
    shape = (8, 3)


class FakeNumpy:
    @staticmethod
    def asarray(value):
        return value

    @staticmethod
    def argmax(value, axis=-1):
        return [0, 0, 2, 1, 1, 2, 0, 2]


class FakeSession:
    def __init__(self, providers):
        self._providers = providers

    def get_providers(self):
        return self._providers

    def get_inputs(self):
        return [types.SimpleNamespace(name="audio_signal"), types.SimpleNamespace(name="length")]

    def get_outputs(self):
        return [types.SimpleNamespace(name="logits")]


class FakeORT:
    def get_available_providers(self):
        return ["CPUExecutionProvider"]

    class SessionOptions:
        pass

    class ExecutionMode:
        ORT_SEQUENTIAL = 1

    class GraphOptimizationLevel:
        ORT_ENABLE_ALL = 1

    def __init__(self, providers=None):
        self.providers = providers or ["CPUExecutionProvider"]
        self.sessions = []

    def InferenceSession(self, path, sess_options=None, providers=None):
        session = FakeSession(self.providers)
        self.sessions.append(session)
        return session


class IndicConformer120MRuntimeTests(unittest.TestCase):
    def test_language_map_and_revision_are_pinned(self):
        self.assertEqual(LANGUAGE_CODES["assamese"], "as")
        self.assertEqual(LANGUAGE_CODES["bengali"], "bn")
        self.assertEqual(LANGUAGE_CODES["odia"], "or")
        self.assertEqual(REVISION, "16f1697d0631c9bb88e371fca24577efe0aa8617")
        self.assertEqual(REPO_ID, "sulabhkatiyar/indicconformer-120m-onnx")

    def test_ctc_greedy_repeat_blank_and_bpe_space(self):
        decoded = ctc_greedy_decode(FakeLogits(), ["▁আ", "স"], FakeNumpy)
        self.assertEqual(decoded, "আস আ")

    def test_ctc_rejects_wrong_output_vocabulary_dimension(self):
        class BadLogits:
            ndim = 2
            shape = (3, 4)

        with self.assertRaises(ValueError):
            ctc_greedy_decode(BadLogits(), ["a", "b"], FakeNumpy)

    def _fake_modules(self, temp_root: Path, providers=None):
        calls = []
        ort = FakeORT(providers=providers)

        def download(repo_id, filename, revision, repo_type, local_files_only):
            calls.append((repo_id, filename, revision, repo_type, local_files_only))
            destination = temp_root / filename.replace("/", "__")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if filename.endswith(".onnx"):
                destination.write_bytes(b"synthetic-onnx-placeholder")
            else:
                destination.write_text(json.dumps(["▁test", "token"]), encoding="utf-8")
            return str(destination)

        fake_modules = {
            "numpy": types.SimpleNamespace(),
            "librosa": types.SimpleNamespace(),
            "onnxruntime": ort,
            "huggingface_hub": types.SimpleNamespace(hf_hub_download=download),
        }
        return fake_modules, calls, ort

    def test_lazy_downloads_and_releases_old_language_session(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fake_modules, calls, ort = self._fake_modules(root)
            with patch.dict(sys.modules, fake_modules):
                runtime = IndicConformer120MCPU(threads=2, offline=False)
                try:
                    runtime.load_language("assamese")
                    first_session = runtime.session
                    runtime.load_language("assamese")
                    self.assertIs(runtime.session, first_session)
                    self.assertEqual(len(calls), 2)

                    runtime.load_language("bengali")
                    self.assertEqual(runtime.loaded_language, "bengali")
                    self.assertEqual(len(ort.sessions), 2)
                    self.assertEqual(set(runtime.model_load_seconds), {"assamese", "bengali"})
                    self.assertEqual(len(calls), 4)
                    self.assertEqual(calls[0][0], REPO_ID)
                    self.assertEqual(calls[0][2], REVISION)
                finally:
                    runtime.close()

    def test_rejects_non_cpu_execution_provider(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            fake_modules, _, _ = self._fake_modules(
                root, providers=["CPUExecutionProvider", "CUDAExecutionProvider"]
            )
            with patch.dict(sys.modules, fake_modules):
                runtime = IndicConformer120MCPU(threads=2, offline=False)
                try:
                    with self.assertRaises(RuntimeError):
                        runtime.load_language("assamese")
                finally:
                    runtime.close()

    def test_rejects_unknown_language(self):
        with tempfile.TemporaryDirectory() as temp:
            fake_modules, _, _ = self._fake_modules(Path(temp))
            with patch.dict(sys.modules, fake_modules):
                runtime = IndicConformer120MCPU(threads=2, offline=False)
                try:
                    with self.assertRaises(ValueError):
                        runtime.load_language("hindi-not-in-this-runtime")
                finally:
                    runtime.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
