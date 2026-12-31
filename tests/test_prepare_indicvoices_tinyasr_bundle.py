from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import wave
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
import prepare_indicvoices_tinyasr_bundle as bundle  # noqa: E402


LANGUAGES = ("assamese", "bengali", "hindi", "odia")


def write_wav(path: Path, *, rate: int = 16000, channels: int = 1, seconds: float = 1.0, marker: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(rate * seconds)
    sample = int(marker).to_bytes(2, "little", signed=True)
    payload = b"".join(sample * channels for _ in range(frames))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(payload)


class PrepareIndicVoicesTinyASRBundleTests(TestCase):
    def make_fixture(self, root: Path, *, source_rate: int = 16000) -> tuple[Path, Path]:
        rows = []
        language_summary = {}
        for language in LANGUAGES:
            language_summary[language] = {
                "train_clips": 1,
                "dev_clips": 1,
                "train_dev_speaker_overlap": 0,
            }
            for split in ("train", "dev"):
                speaker = hashlib.sha256(f"{language}:{split}:speaker".encode()).hexdigest()
                wav_path = root / "audio" / language / f"{split}.wav"
                write_wav(wav_path, rate=source_rate, marker=(LANGUAGES.index(language) + 1) * 10 + (1 if split == "train" else 2))
                audio_hash = hashlib.sha256(wav_path.read_bytes()).hexdigest()
                rows.append({
                    "clip_id": audio_hash,
                    "dataset_id": "ai4bharat/IndicVoices",
                    "dataset_revision": "9db0fe926defd1e8fdbad2a51d20f40dc45355d4",
                    "dataset_revision_scheme": "source-object-manifest-sha1",
                    "license": "CC-BY-4.0",
                    "license_source": "https://huggingface.co/datasets/ai4bharat/IndicVoices",
                    "language": language,
                    "split": split,
                    "audio_path": f"audio/{language}/{split}.wav",
                    "audio_sha256": audio_hash,
                    "duration_seconds": 1.0,
                    "transcript": f"  hello\n  {language}  ",
                    "transcript_source": "gold",
                    "speaker_hmac": speaker,
                    "scenario": "read_speech",
                    "task_name": "transcription",
                })
        manifest = root / "manifest_audited.jsonl"
        with manifest.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")
        audit = root / "audit_summary.json"
        audit.write_text(json.dumps({
            "status": "passed",
            "test_split_accessed_by_this_tool": False,
            "recording_integrity": {
                "train_dev_recording_overlap": 0,
                "source_audio_path_train_dev_overlap": 0,
            },
            "languages": language_summary,
        }), encoding="utf-8")
        return manifest, audit

    def test_builds_four_language_gold_train_dev_and_tokenizer_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, audit = self.make_fixture(root)
            summary = bundle.prepare_bundle(root, manifest, audit)
            self.assertEqual(summary["status"], "tinyasr_indicvoices_bundle_ready")
            self.assertEqual(summary["totals"]["train_examples"], 4)
            self.assertEqual(summary["totals"]["dev_examples"], 4)
            self.assertEqual(summary["totals"]["resampled_clips"], 0)
            for language in LANGUAGES:
                train = json.loads((root / f"train_{language}.jsonl").read_text().splitlines()[0])
                dev = json.loads((root / f"dev_{language}.jsonl").read_text().splitlines()[0])
                self.assertEqual(train["lang"], bundle.LANG_CODES[language])
                self.assertTrue(train["text"].endswith('"'))
                self.assertEqual(train["text"], f'hello {language}"')
                self.assertNotEqual(train["speaker_id"], dev["speaker_id"])
                self.assertEqual(train["samples"], 16000)
                self.assertTrue((root / train["audio"]).is_file())
                self.assertEqual(
                    len((root / "tokenizer_text" / f"{language}.txt").read_text().splitlines()),
                    1,
                )
            summary_text = (root / "tinyasr_bundle_summary.json").read_text()
            self.assertNotIn("hello", summary_text)
            self.assertNotIn("speaker_hmac", summary_text)
            self.assertNotIn('"audio_path":', summary_text)
            self.assertFalse(summary["privacy"]["publisher_test_accessed"])

    def test_normalizes_non_16khz_source_with_ffmpeg(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, audit = self.make_fixture(root, source_rate=8000)

            def fake_ffmpeg(command, **kwargs):
                destination = Path(command[-1])
                source = Path(command[command.index("-i") + 1])
                marker = int(hashlib.sha256(source.read_bytes()).hexdigest()[:4], 16) % 30000 + 1
                write_wav(destination, rate=16000, channels=1, seconds=1.0, marker=marker)
                return None

            with patch.object(bundle.shutil, "which", return_value="/fake/ffmpeg"), patch.object(
                bundle.subprocess, "run", side_effect=fake_ffmpeg
            ):
                summary = bundle.prepare_bundle(root, manifest, audit)
            self.assertEqual(summary["totals"]["resampled_clips"], 8)
            row = json.loads((root / "train_assamese.jsonl").read_text().splitlines()[0])
            self.assertTrue(row["audio"].startswith("audio_16k/"))
            self.assertTrue((root / row["audio"]).is_file())

    def test_rejects_publisher_test_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, audit = self.make_fixture(root)
            lines = manifest.read_text().splitlines()
            row = json.loads(lines[0])
            row["split"] = "test"
            lines[0] = json.dumps(row)
            manifest.write_text("\n".join(lines) + "\n")
            with self.assertRaisesRegex(bundle.BundleError, "TRAIN/DEV rows"):
                bundle.prepare_bundle(root, manifest, audit)

    def test_rejects_actual_speaker_overlap_even_if_summary_claims_zero(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, audit = self.make_fixture(root)
            lines = manifest.read_text().splitlines()
            train = json.loads(lines[0])
            dev = json.loads(lines[1])
            dev["speaker_hmac"] = train["speaker_hmac"]
            lines[1] = json.dumps(dev)
            manifest.write_text("\n".join(lines) + "\n")
            with self.assertRaisesRegex(bundle.BundleError, "speaker leakage"):
                bundle.prepare_bundle(root, manifest, audit)

    def test_rejects_wrong_source_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest, audit = self.make_fixture(root)
            lines = manifest.read_text().splitlines()
            row = json.loads(lines[0])
            row["audio_sha256"] = "0" * 64
            lines[0] = json.dumps(row)
            manifest.write_text("\n".join(lines) + "\n")
            with self.assertRaisesRegex(bundle.BundleError, "source audio SHA-256"):
                bundle.prepare_bundle(root, manifest, audit)


if __name__ == "__main__":
    main()
