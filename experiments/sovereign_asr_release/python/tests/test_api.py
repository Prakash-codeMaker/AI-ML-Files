from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from sovereign_asr.api import create_app


class FakeResult:
    text = "नमस्ते दुनिया"
    def to_dict(self):
        return {
            "text": self.text,
            "language": "hi",
            "language_name": "Hindi",
            "model_id": "test/fake",
            "model_revision": "test",
            "decoder": "ctc",
            "sample_rate": 16000,
            "duration_seconds": 1.0,
            "inference_seconds": 0.01,
            "device": "cpu",
            "warnings": [],
        }


class FakeRecognizer:
    def __init__(self):
        self.calls = []
        self.last_path = None
    def transcribe(self, path, language, decoder):
        self.last_path = Path(path)
        self.calls.append((Path(path).read_bytes(), language, decoder))
        return FakeResult()


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeRecognizer()
        self.client = TestClient(create_app(recognizer=self.fake))

    def test_browser_home_page_is_served(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("SOVEREIGN ASR", response.text)
        self.assertIn("Transcribe audio", response.text)

    def test_health_reports_local_model_state(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")
        self.assertTrue(response.json()["loaded"])
        self.assertEqual(response.json()["supported_languages"], 22)

    def test_models_endpoint(self):
        response = self.client.get("/v1/models")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"][0]["id"], "DictionLabs/indic-conformer-600m-multilingual")

    def test_transcription_json_and_temp_file_cleanup(self):
        response = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("voice.wav", b"fake-wave-bytes", "audio/wav")},
            data={"language": "hi", "response_format": "json"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["text"], "नमस्ते दुनिया")
        self.assertEqual(len(self.fake.calls), 1)
        self.assertIsNotNone(self.fake.last_path)
        self.assertFalse(self.fake.last_path.exists())

    def test_transcription_plain_text(self):
        response = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("voice.wav", b"fake-wave-bytes", "audio/wav")},
            data={"language": "hi", "response_format": "text"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "नमस्ते दुनिया")

    def test_rejects_unsupported_file_extension(self):
        response = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("voice.mp3", b"audio", "audio/mpeg")},
            data={"language": "hi"},
        )
        self.assertEqual(response.status_code, 415)

    def test_rejects_oversized_payload(self):
        response = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("voice.wav", b"x" * (25 * 1024 * 1024 + 1), "audio/wav")},
            data={"language": "hi"},
        )
        self.assertEqual(response.status_code, 413)


if __name__ == "__main__":
    unittest.main()
