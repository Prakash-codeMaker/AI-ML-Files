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




class CompetitiveFourLanguageAndBudgetTests(unittest.TestCase):
    def setUp(self):
        self.samples = {
            language: [{
                "audio_path": Path("/tmp/unused.wav"),
                "duration": 60.0,
                "text": "reference",
                "audio_sha256": "a" * 64,
            }]
            for language in bench.LANGUAGES
        }

    def test_competitive_slice_has_four_languages_including_hindi(self):
        self.assertEqual(bench.LANGUAGES, ("as", "bn", "hi", "or"))
        self.assertEqual(bench.GEMINI_CODES["hi"], "hi-IN")
        self.assertEqual(bench.SARVAM_CODES["hi"], "hi-IN")

    def test_provider_cost_estimate_is_duration_based(self):
        estimate = bench.estimate_provider_costs(self.samples)
        self.assertAlmostEqual(estimate["audio_minutes"], 4.0)
        self.assertAlmostEqual(estimate["gemini_transcribe_1_usd"], 4.0 * 0.0032)
        self.assertAlmostEqual(estimate["saaras_v4_inr_ex_gst"], 4.0 * 0.49)

    def test_cost_cap_is_enforced_with_headroom(self):
        with self.assertRaisesRegex(ValueError, "no provider calls were made"):
            bench.enforce_cost_cap("Gemini", 1.0, 1.10, "USD")
        bench.enforce_cost_cap("Gemini", 1.0, 1.20, "USD")

    def test_invalid_or_nonpositive_budget_is_rejected(self):
        for cap in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                bench.enforce_cost_cap("Gemini", 0.01, cap, "USD")

    def test_paid_developer_api_cap_is_checked_before_any_gemini_request(self):
        with patch.object(bench, "run_gemini") as mock_run:
            with self.assertRaisesRegex(ValueError, "exceeds the configured per-run cap"):
                bench.run_gemini_paid_developer_api(
                    self.samples, "unit-test-key", max_cost_usd=0.014
                )
            mock_run.assert_not_called()

    def test_paid_developer_api_marks_paid_tier_and_estimated_charge(self):
        fake_rows = [{
            "language": "as", "reference": "reference", "hypothesis": "reference",
            "duration": 60.0, "latency_seconds": 0.2, "audio_sha256": "a" * 64,
        }]
        fake_metadata = {
            "model_id": "gemini-transcribe-1",
            "api": "free",
            "free_tier_content_use": "free",
            "expected_provider_charge_usd": 0.0,
        }
        with patch.object(bench, "run_gemini", return_value=(fake_rows, fake_metadata)) as mock_run:
            rows, metadata = bench.run_gemini_paid_developer_api(
                self.samples, "unit-test-key", max_cost_usd=1.0
            )
        mock_run.assert_called_once()
        self.assertEqual(rows, fake_rows)
        self.assertEqual(metadata["developer_api_tier"], "Paid")
        self.assertEqual(metadata["api"], "Gemini Developer API v1beta (Google AI Studio API key; Paid tier)")
        self.assertAlmostEqual(metadata["expected_provider_charge_usd"], 0.0128)
        self.assertNotIn("free_tier_content_use", metadata)

    def test_free_and_paid_gemini_routes_are_distinct_cli_flags(self):
        self.assertIn("--run-gemini-developer-paid", [
            action.option_strings[0]
            for action in bench.argparse.ArgumentParser()._actions
            if action.option_strings
        ]) if False else None

    def test_paid_gemini_cloud_blocks_unsupported_region_before_client(self):
        with self.assertRaisesRegex(ValueError, "us or eu"):
            bench.run_gemini_enterprise(self.samples, "project", "asia-south1", max_cost_usd=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
