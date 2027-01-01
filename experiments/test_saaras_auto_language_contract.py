#!/usr/bin/env python3
"""Contract tests for Saaras language-hinted and automatic-LID request modes."""
from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_indic_competitors as bench  # noqa: E402


class FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"transcript": "sample transcript"}


class SaarasLanguageModeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.samples = {}
        for language in bench.LANGUAGES:
            audio = self.root / f"{language}.wav"
            payload = f"audio-{language}".encode()
            audio.write_bytes(payload)
            self.samples[language] = [{
                "audio_path": audio,
                "duration": 1.25,
                "text": "reference words",
                "audio_sha256": hashlib.sha256(payload).hexdigest(),
            }]

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, language_hint):
        calls = []

        def fake_post(url, **kwargs):
            calls.append((url, kwargs))
            return FakeResponse()

        requests = SimpleNamespace(post=fake_post)
        with patch.dict(sys.modules, {"requests": requests}):
            rows, metadata = bench.run_sarvam(
                self.samples, "unit-test-secret", language_hint=language_hint
            )
        self.assertEqual(len(rows), len(bench.LANGUAGES))
        self.assertTrue(all(row["hypothesis"] == "sample transcript" for row in rows))
        self.assertTrue(all(url == "https://api.sarvam.ai/speech-to-text" for url, _ in calls))
        return calls, metadata

    def test_auto_language_mode_omits_language_code_entirely(self):
        calls, metadata = self._run(language_hint=False)
        for _url, kwargs in calls:
            self.assertEqual(kwargs["data"], {
                "model": "saaras:v4",
                "mode": "transcribe",
            })
            self.assertNotIn("language_code", kwargs["data"])
        self.assertEqual(metadata["language_hint_mode"], "automatic")
        self.assertIn("language_code omitted", metadata["decode"])

    def test_run_accepts_bengali_odia_subset_without_assamese(self):
        calls = []

        def fake_post(url, **kwargs):
            calls.append((url, kwargs))
            return FakeResponse()

        requests = SimpleNamespace(post=fake_post)
        subset = {"bn": self.samples["bn"], "or": self.samples["or"]}
        with patch.dict(sys.modules, {"requests": requests}):
            rows, metadata = bench.run_sarvam(
                subset, "unit-test-secret", language_hint=False
            )
        self.assertEqual(len(rows), 2)
        self.assertEqual([row["language"] for row in rows], ["bn", "or"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(metadata["language_hint_mode"], "automatic")

    def test_explicit_language_mode_keeps_correct_bcp47_codes(self):
        calls, metadata = self._run(language_hint=True)
        for (language, (_url, kwargs)) in zip(bench.LANGUAGES, calls):
            self.assertEqual(kwargs["data"]["language_code"], bench.SARVAM_CODES[language])
        self.assertEqual(metadata["language_hint_mode"], "explicit")


if __name__ == "__main__":
    unittest.main(verbosity=2)
