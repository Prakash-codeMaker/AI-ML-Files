from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

# API contract tests mock inference and do not load the native model bridge.
# Provide a lightweight import-only stub because the distributable bundle
# stages tinyasr_capi.py next to the runtime at packaging time.
_native_binding = types.ModuleType("sovereign_fast.tinyasr_capi")
_native_binding.TinyASRPack = type("TinyASRPack", (), {})
sys.modules.setdefault("sovereign_fast.tinyasr_capi", _native_binding)

RUNTIME_DIR = Path(__file__).resolve().parents[1]
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

import serve_sov_cpu_asr as service  # noqa: E402


class RuntimeApiContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(service.app)

    def test_health_endpoint_is_local_cpu_mode(self) -> None:
        response = self.client.get("/healthz")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {
            "status": "ok",
            "mode": "offline",
            "device": "cpu",
        })

    def test_language_catalog_has_seven_explicit_routes(self) -> None:
        response = self.client.get("/v1/languages")
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(
            {item["code"] for item in payload["languages"]},
            {"as", "bn", "gu", "hi", "mr", "or", "pa"},
        )
        self.assertFalse(payload["automatic_language_detection"])
        benchmarked = {
            item["code"] for item in payload["languages"]
            if item["quality_benchmarked"]
        }
        self.assertEqual(benchmarked, {"as", "bn", "hi", "or"})

    def test_invalid_language_is_rejected_before_inference(self) -> None:
        with patch.object(service, "transcribe_file") as infer:
            response = self.client.post(
                "/v1/transcribe",
                data={"language": "xx"},
                files={"file": ("sample.wav", b"audio", "audio/wav")},
            )
        self.assertEqual(response.status_code, 422)
        infer.assert_not_called()

    def test_unsupported_extension_is_rejected(self) -> None:
        with patch.object(service, "transcribe_file") as infer:
            response = self.client.post(
                "/v1/transcribe",
                data={"language": "hi"},
                files={"file": ("sample.exe", b"not audio", "application/octet-stream")},
            )
        self.assertEqual(response.status_code, 415)
        infer.assert_not_called()

    def test_successful_upload_is_deleted_after_inference(self) -> None:
        captured: dict[str, Path] = {}

        def fake_transcribe(path: str, language: str, **kwargs: object) -> str:
            temporary_file = Path(path)
            self.assertTrue(temporary_file.is_file())
            self.assertEqual(temporary_file.read_bytes(), b"test audio bytes")
            self.assertEqual(language, "hi")
            captured["path"] = temporary_file
            return "नमस्ते"

        with patch.object(service, "transcribe_file", side_effect=fake_transcribe) as infer:
            response = self.client.post(
                "/v1/transcribe",
                data={"language": "hi", "threads": "2", "beam": "4"},
                files={"file": ("sample.wav", b"test audio bytes", "audio/wav")},
            )

        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload["language"], "hi")
        self.assertEqual(payload["text"], "नमस्ते")
        self.assertEqual(payload["runtime"], "local-cpu")
        self.assertTrue(payload["quality_benchmarked"])
        infer.assert_called_once()
        self.assertIn("path", captured)
        self.assertFalse(captured["path"].exists(), "temporary upload file was not deleted")

    def test_empty_upload_is_rejected(self) -> None:
        with patch.object(service, "transcribe_file") as infer:
            response = self.client.post(
                "/v1/transcribe",
                data={"language": "bn"},
                files={"file": ("sample.wav", b"", "audio/wav")},
            )
        self.assertEqual(response.status_code, 400)
        infer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
