from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from prepare_indicvoices_archive_sample import (
    format_v5_training_target,
    prepare_archive_sample,
    scan_and_select,
)
from validate_indicvoices_archive_sample import (
    SampleValidationError,
    validate_sample,
)
from build_indicvoices_tokenizer_text import build_tokenizer_text


SECRET = "0123456789abcdef0123456789abcdef"


def write_sidecar(root: Path, language: str, split: str, stem: str, speaker: str):
    folder = root / language / "v1" / split
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.wav").write_bytes(b"placeholder-source-audio")
    metadata = {
        "speaker_id": speaker,
        "scenario": "extempore",
        "task_name": "travel",
        "verbatim": [
            {"start": 0.25, "end": 2.25, "text": "source transcript", "speaker_id": 0},
            {"start": 2.5, "end": 4.5, "text": "second source", "speaker_id": 0},
        ],
        "normalized": [
            {"text": "नमस्कार मित्रांनो।"},
            {"text": "आज आपण शिकत आहोत."},
        ],
    }
    (folder / f"{stem}.json").write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )


class IndicVoicesArchivePrepTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.source = self.base / "archive"
        self.source.mkdir()
        write_sidecar(self.source, "Assamese", "train", "a1", "RAW-SPEAKER-A")
        write_sidecar(self.source, "Assamese", "train", "a2", "RAW-SPEAKER-B")
        write_sidecar(self.source, "Assamese", "train", "a3", "RAW-SPEAKER-C")
        write_sidecar(self.source, "Assamese", "valid", "heldout", "RAW-HELDOUT")
        write_sidecar(self.source, "Assamese", "test", "publisher-test", "RAW-TEST")

    def tearDown(self):
        self.temp.cleanup()

    def test_v5_eou_marker_is_added_exactly_once(self):
        source, target, added = format_v5_training_target("  নমস্কার\nবন্ধুরা।  ")
        self.assertEqual(source, "  নমস্কার\nবন্ধুরা।  ")
        self.assertEqual(target, 'নমস্কার বন্ধুরা।"')
        self.assertTrue(added)
        source2, target2, added2 = format_v5_training_target('নমস্কার"')
        self.assertEqual(source2, target2)
        self.assertFalse(added2)
        with self.assertRaises(ValueError):
            format_v5_training_target("  ")

    def test_scans_train_only_and_caps_speakers_and_clips(self):
        selected, stats = scan_and_select(
            self.source,
            language="assamese",
            secret=SECRET,
            speakers_per_language=2,
            clips_per_speaker=1,
            min_duration=1.0,
            max_duration=30.0,
        )
        self.assertEqual(stats["sidecars_scanned"], 3)
        self.assertEqual(stats["selected_speakers"], 2)
        self.assertEqual(stats["selected_segments"], 2)
        self.assertTrue(all(item.source_audio.parts[-2] == "train" for item in selected))
        self.assertTrue(all("RAW-" not in item.speaker_hmac for item in selected))
        self.assertTrue(all(item.text.startswith("नमस्कार") or item.text.startswith("आज") for item in selected))

    def test_selection_is_deterministic(self):
        kwargs = dict(
            language="assamese", secret=SECRET,
            speakers_per_language=2, clips_per_speaker=1,
            min_duration=1.0, max_duration=30.0,
        )
        first = scan_and_select(self.source, **kwargs)
        second = scan_and_select(self.source, **kwargs)
        self.assertEqual(
            [(x.cut_id, x.speaker_hmac) for x in first[0]],
            [(x.cut_id, x.speaker_hmac) for x in second[0]],
        )

    def test_end_to_end_local_manifest_with_fake_ffmpeg(self):
        fake_bin = self.base / "bin"
        fake_bin.mkdir()
        fake_ffmpeg = fake_bin / "fake-ffmpeg"
        fake_ffmpeg.write_text(
            "#!/usr/bin/env python3\n"
            "import sys, wave\n"
            "args=sys.argv[1:]\n"
            "duration=float(args[args.index('-t')+1])\n"
            "out=args[-1]\n"
            "frames=int(duration*16000)\n"
            "with wave.open(out,'wb') as w:\n"
            " w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)\n"
            " seed=sum(args[args.index('-i')+1].encode()) + int(float(args[args.index('-ss')+1])*100)\n"
            " w.writeframes(bytes([seed%255,0])*frames)\n",
            encoding="utf-8",
        )
        fake_ffmpeg.chmod(0o755)
        output = self.base / "private-output"
        result = prepare_archive_sample(
            self.source,
            output,
            secret=SECRET,
            languages=["assamese"],
            speakers_per_language=2,
            clips_per_speaker=1,
            min_duration=1.0,
            max_duration=30.0,
            ffmpeg=str(fake_ffmpeg),
        )
        self.assertEqual(result["status"], "archive_sample_materialized")
        manifest = output / "train_assamese.jsonl"
        lines = manifest.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        row = json.loads(lines[0])
        self.assertEqual(
            set(row),
            {"audio", "text", "duration", "lang", "samples",
             "speaker_id", "scenario", "task_name", "id"},
        )
        relative_audio = Path(row["audio"])
        self.assertFalse(relative_audio.is_absolute())
        self.assertNotIn("..", relative_audio.parts)
        audio_path = output / relative_audio
        self.assertTrue(audio_path.is_file())
        self.assertEqual(row["lang"], "as")
        self.assertGreater(row["samples"], 0)
        self.assertEqual(len(row["speaker_id"]), 64)
        self.assertNotIn("RAW-SPEAKER", manifest.read_text(encoding="utf-8"))
        self.assertNotIn("RAW-SPEAKER", (output / "summary.json").read_text(encoding="utf-8"))
        gold_manifest = output / "gold_train_assamese.jsonl"
        gold_rows = [json.loads(line) for line in gold_manifest.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(gold_rows), 2)
        gold = gold_rows[0]
        self.assertEqual(gold["split"], "train")
        self.assertEqual(gold["dataset_id"], "ai4bharat/IndicVoices")
        self.assertRegex(gold["dataset_revision"], r"^archive-v[1-5]$")
        self.assertEqual(gold["license"], "CC-BY-4.0")
        self.assertEqual(len(gold["audio_sha256"]), 64)
        self.assertTrue(gold["text"].endswith('"'))
        self.assertTrue(gold["eou_marker_added"])
        self.assertFalse(gold["source_text"].endswith('"'))
        self.assertNotIn("speaker_id", gold)
        self.assertNotIn("RAW-SPEAKER", gold_manifest.read_text(encoding="utf-8"))
        self.assertTrue((output / gold["audio_path"]).is_file())
        self.assertEqual(relative_audio.as_posix(), gold["audio_path"])
        audit = validate_sample(output, expected_languages=("assamese",))
        self.assertEqual(audit["status"], "indicvoices_sample_valid")
        self.assertEqual(audit["totals"]["rows"], 2)
        with wave.open(str(audio_path), "rb") as audio:
            self.assertEqual(audio.getframerate(), 16000)
            self.assertEqual(audio.getnchannels(), 1)
            self.assertEqual(audio.getsampwidth(), 2)
        with self.assertRaises(FileExistsError):
            prepare_archive_sample(
                self.source, output, secret=SECRET, languages=["assamese"],
                speakers_per_language=2, clips_per_speaker=1,
                min_duration=1.0, max_duration=30.0, ffmpeg=str(fake_ffmpeg),
            )

    def test_gold_train_tokenizer_text_is_private_and_per_language(self):
        fake_bin = self.base / "bin-tokenizer"
        fake_bin.mkdir()
        fake_ffmpeg = fake_bin / "fake-ffmpeg"
        fake_ffmpeg.write_text(
            "#!/usr/bin/env python3\n"
            "import sys, wave\n"
            "args=sys.argv[1:]\n"
            "duration=float(args[args.index('-t')+1])\n"
            "out=args[-1]\n"
            "frames=int(duration*16000)\n"
            "seed=sum(args[args.index('-i')+1].encode()) + int(float(args[args.index('-ss')+1])*100)\n"
            "with wave.open(out,'wb') as w:\n"
            " w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)\n"
            " w.writeframes(bytes([seed%255,0])*frames)\n",
            encoding="utf-8",
        )
        fake_ffmpeg.chmod(0o755)
        sample = self.base / "tokenizer-sample"
        prepare_archive_sample(
            self.source, sample, secret=SECRET, languages=["assamese"],
            speakers_per_language=2, clips_per_speaker=1,
            min_duration=1.0, max_duration=30.0, ffmpeg=str(fake_ffmpeg),
        )
        output = self.base / "tokenizer-text"
        result = build_tokenizer_text(sample, output, languages=("assamese",))
        text_file = output / "assamese.txt"
        lines = text_file.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(line.strip() for line in lines))
        self.assertEqual(result["total_training_lines"], 2)
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["source_split"], "train_only")
        self.assertFalse(summary["privacy"]["raw_speaker_ids_written"])
        self.assertFalse(summary["privacy"]["speaker_hmacs_written"])
        with self.assertRaises(FileExistsError):
            build_tokenizer_text(sample, output, languages=("assamese",))

    def test_full_archive_coverage_gate_requires_all_five_versions(self):
        fake_bin = self.base / "bin-full"
        fake_bin.mkdir()
        fake_ffmpeg = fake_bin / "fake-ffmpeg"
        fake_ffmpeg.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_ffmpeg.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "missing archive versions"):
            prepare_archive_sample(
                self.source,
                self.base / "must-not-be-created",
                secret=SECRET,
                languages=["assamese"],
                speakers_per_language=2,
                clips_per_speaker=1,
                min_duration=1.0,
                max_duration=30.0,
                ffmpeg=str(fake_ffmpeg),
                require_all_archive_versions=True,
            )

    def test_sample_validator_rejects_dev_split_tampering(self):
        fake_bin = self.base / "bin-tamper"
        fake_bin.mkdir()
        fake_ffmpeg = fake_bin / "fake-ffmpeg"
        fake_ffmpeg.write_text(
            "#!/usr/bin/env python3\n"
            "import sys, wave\n"
            "args=sys.argv[1:]\n"
            "duration=float(args[args.index('-t')+1])\n"
            "out=args[-1]\n"
            "frames=int(duration*16000)\n"
            "with wave.open(out,'wb') as w:\n"
            " w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)\n"
            " seed=sum(args[args.index('-i')+1].encode()) + int(float(args[args.index('-ss')+1])*100)\n"
            " w.writeframes(bytes([seed%255,0])*frames)\n",
            encoding="utf-8",
        )
        fake_ffmpeg.chmod(0o755)
        output = self.base / "tamper-output"
        prepare_archive_sample(
            self.source, output, secret=SECRET, languages=["assamese"],
            speakers_per_language=2, clips_per_speaker=1,
            min_duration=1.0, max_duration=30.0, ffmpeg=str(fake_ffmpeg),
        )
        gold_path = output / "gold_train_assamese.jsonl"
        rows = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines()]
        rows[0]["split"] = "valid"
        gold_path.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
            encoding="utf-8",
        )
        with self.assertRaises(SampleValidationError):
            validate_sample(output, expected_languages=("assamese",))

    def test_missing_or_malformed_sidecars_fail_closed(self):
        folder = self.source / "Hindi" / "v1" / "train"
        folder.mkdir(parents=True)
        (folder / "bad.json").write_text("{not-json", encoding="utf-8")
        with self.assertRaises(ValueError):
            scan_and_select(
                self.source, language="hindi", secret=SECRET,
                speakers_per_language=2, clips_per_speaker=1,
                min_duration=1.0, max_duration=30.0,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
