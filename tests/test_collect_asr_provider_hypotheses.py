#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from collect_asr_provider_hypotheses import (  # noqa: E402
    ContractError, PROVIDERS, collect, load_jsonl, multipart_body, transcribe, validate_audio,
)


def make_wav(seconds: float = 1.0, sample_rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\\x00\\x00" * int(seconds * sample_rate))
    return buffer.getvalue()


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def manifest_row(audio: bytes) -> dict:
    return {
        "clip_id": "dev-001",
        "audio_path": "dev-001.wav",
        "audio_sha256": digest(audio),
        "speaker_hmac": hashlib.sha256(b"speaker-001").hexdigest(),
        "language": "hi",
        "domain": "read_speech",
        "split": "dev",
        "reference": "नमस्ते दुनिया",
        "duration_seconds": 1.0,
        "hypotheses": {"SOVEREIGN_TINYASR": "नमस्ते दुनिया"},
    }


class ProviderCollectorTests(unittest.TestCase):
    def test_test_split_is_refused(self):
        row = manifest_row(make_wav())
        row["split"] = "test"
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "input.jsonl"
            manifest.write_text(json.dumps(row, ensure_ascii=False) + "\\n", encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "only split='dev'"):
                load_jsonl(manifest)

    def test_gnani_refuses_assamese_and_odia_track(self):
        audio = make_wav()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dev-001.wav").write_bytes(audio)
            row = manifest_row(audio)
            row["language"] = "as"
            manifest = root / "input.jsonl"
            manifest.write_text(json.dumps(row, ensure_ascii=False) + "\\n", encoding="utf-8")
            with self.assertRaisesRegex(ContractError, "Hindi/Bengali"):
                collect(
                    provider="gnani", system_name="GNANI_PRISMA_V3",
                    manifest_path=manifest, audio_root=root, output_path=root / "out.jsonl",
                    api_key="test-key", max_clips=1, delay_seconds=0,
                )

    def test_audio_hash_and_wav_contract_are_checked(self):
        audio = make_wav()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.wav"
            path.write_bytes(audio)
            self.assertEqual(validate_audio(path, 1.0, digest(audio)), audio)
            with self.assertRaisesRegex(ContractError, "does not match"):
                validate_audio(path, 1.0, "0" * 64)

    def test_multipart_contains_expected_fields(self):
        body, boundary = multipart_body(
            {"model": "prisma-v3.0", "language_code": "indic-auto"},
            "audio_file", "clip.wav", b"WAVDATA",
        )
        self.assertIn(b'name="model"', body)
        self.assertIn(b"prisma-v3.0", body)
        self.assertIn(b'name="audio_file"', body)
        self.assertIn(b"WAVDATA", body)
        self.assertTrue(body.endswith(f"--{boundary}--\\r\\n".encode()))

    def test_sarvam_adapter_uses_current_endpoint_and_auto_language(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return json.dumps({"transcript": "नमस्ते", "language_code": "hi-IN"}).encode()

        with patch("collect_asr_provider_hypotheses.urllib.request.urlopen", return_value=Response()) as call:
            result = transcribe("sarvam", b"audio", "clip.wav", "unit-test-key")
        self.assertEqual(result["text"], "नमस्ते")
        self.assertEqual(result["provider_model"], "saaras:v4")
        request = call.call_args.args[0]
        self.assertEqual(request.full_url, PROVIDERS["sarvam"]["endpoint"])
        self.assertEqual(request.get_header("Api-subscription-key"), "unit-test-key")
        self.assertIn(b"unknown", request.data)
        self.assertIn(b"transcribe", request.data)

    def test_gnani_adapter_uses_prisma_v3_auto_detection(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self):
                return json.dumps({
                    "success": True, "transcript": "नमस्ते",
                    "detected_language_code": "hi-IN", "end_to_end_latency": 0.4,
                }).encode()

        with patch("collect_asr_provider_hypotheses.urllib.request.urlopen", return_value=Response()) as call:
            result = transcribe("gnani", b"audio", "clip.wav", "unit-test-key")
        self.assertEqual(result["text"], "नमस्ते")
        self.assertEqual(result["detected_language_code"], "hi-IN")
        self.assertEqual(result["provider_end_to_end_latency_seconds"], 0.4)
        request = call.call_args.args[0]
        self.assertEqual(request.full_url, PROVIDERS["gnani"]["endpoint"])
        self.assertEqual(request.get_header("X-api-key-id"), "unit-test-key")
        self.assertIn(b"indic-auto", request.data)

    def test_collect_checkpoint_and_resume_do_not_repeat_completed_upload(self):
        audio = make_wav()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "dev-001.wav").write_bytes(audio)
            manifest = root / "input.jsonl"
            manifest.write_text(json.dumps(manifest_row(audio), ensure_ascii=False) + "\\n", encoding="utf-8")
            output = root / "output.jsonl"
            with patch("collect_asr_provider_hypotheses.transcribe",
                       return_value={"text": "नमस्ते", "latency_seconds": 0.1}) as send:
                done, pending = collect(
                    provider="sarvam", system_name="SARVAM_SAARAS_V4",
                    manifest_path=manifest, audio_root=root, output_path=output,
                    api_key="unit-test-key", max_clips=1, delay_seconds=0,
                )
            self.assertEqual((done, pending), (1, 0))
            self.assertEqual(send.call_count, 1)
            saved = json.loads(output.read_text(encoding="utf-8").strip())
            self.assertEqual(saved["hypotheses"]["SARVAM_SAARAS_V4"]["text"], "नमस्ते")
            with patch("collect_asr_provider_hypotheses.transcribe") as send_again:
                done, pending = collect(
                    provider="sarvam", system_name="SARVAM_SAARAS_V4",
                    manifest_path=manifest, audio_root=root, output_path=output,
                    api_key="unit-test-key", max_clips=1, delay_seconds=0, resume=True,
                )
            self.assertEqual((done, pending), (0, 0))
            send_again.assert_not_called()


if __name__ == "__main__":
    unittest.main()
