from __future__ import annotations

import gzip
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from build_indicvoices_tokenizer_text import build_tokenizer_text
from prepare_indicvoices_archive_sample import prepare_archive_sample
from validate_indicvoices_training_bundle import (
    TrainingBundleError,
    validate_training_bundle,
)

SECRET = "0123456789abcdef0123456789abcdef"
LANGUAGES = ("assamese", "bengali", "hindi", "odia")
CODES = {"assamese": "as", "bengali": "bn", "hindi": "hi", "odia": "or"}
DISPLAY = {
    "assamese": "Assamese",
    "bengali": "Bengali",
    "hindi": "Hindi",
    "odia": "Odia",
}


def write_sidecar(root: Path, language: str, stem: str, speaker: str) -> None:
    folder = root / DISPLAY[language] / "v1" / "train"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.wav").write_bytes(b"synthetic source bytes")
    metadata = {
        "speaker_id": speaker,
        "scenario": "extempore",
        "task_name": "daily_life",
        "verbatim": [
            {"start": 0.25, "end": 2.25, "text": "source words", "speaker_id": 0},
            {"start": 2.5, "end": 4.5, "text": "more source words", "speaker_id": 0},
        ],
        "normalized": [
            {"text": "নমস্কার বন্ধুরা।"},
            {"text": "আজ আমরা শিখছি।"},
        ],
    }
    (folder / f"{stem}.json").write_text(
        json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
    )


def fake_ffmpeg(path: Path) -> None:
    path.write_text(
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
    path.chmod(0o755)


class FakeSentencePieceProcessor:
    def __init__(self, model_file: str):
        self.model_file = model_file

    def get_piece_size(self) -> int:
        return 1024

    def unk_id(self) -> int:
        return 0

    def piece_to_id(self, piece: str) -> int:
        return 17 if piece == '"' else 0


class BadEouSentencePieceProcessor(FakeSentencePieceProcessor):
    def piece_to_id(self, piece: str) -> int:
        return 0


class IndicVoicesTrainingBundleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.archive = self.root / "archive"
        self.archive.mkdir()
        for language in LANGUAGES:
            for index in range(2):
                write_sidecar(
                    self.archive,
                    language,
                    f"{language}-{index}",
                    f"RAW-{language}-{index}",
                )

        self.sample = self.root / "sample"
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        self.ffmpeg = bin_dir / "fake-ffmpeg"
        fake_ffmpeg(self.ffmpeg)
        prepare_archive_sample(
            self.archive,
            self.sample,
            secret=SECRET,
            languages=list(LANGUAGES),
            speakers_per_language=2,
            clips_per_speaker=1,
            min_duration=1.0,
            max_duration=30.0,
            ffmpeg=str(self.ffmpeg),
        )

        self.cuts = self.sample / "cuts"
        self.cuts.mkdir()
        self._make_cuts()
        self.tokenizer_text = self.root / "tokenizer-text"
        build_tokenizer_text(self.sample, self.tokenizer_text)
        self.tokenizers = self.root / "tokenizers"
        self._make_tokenizers()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _make_cuts(self) -> None:
        for language in LANGUAGES:
            code = CODES[language]
            input_rows = [
                json.loads(line)
                for line in (self.sample / f"train_{language}.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
                if line.strip()
            ]
            cut_path = self.cuts / f"train_{language}.jsonl.gz"
            with gzip.open(cut_path, "wt", encoding="utf-8") as stream:
                for row in input_rows:
                    cut = {
                        "id": row["id"],
                        "duration": row["duration"],
                        "supervisions": [
                            {
                                "text": row["text"],
                                "language": code,
                                "start": 0.0,
                                "duration": row["duration"],
                            }
                        ],
                    }
                    stream.write(json.dumps(cut, ensure_ascii=False) + "\n")
            mix = {str(cut_path.resolve()): 1.0}
            (self.cuts / f"mix_{language}.json").write_text(
                json.dumps(mix), encoding="utf-8"
            )

    def _make_tokenizers(self) -> None:
        for language in LANGUAGES:
            model_dir = self.tokenizers / CODES[language]
            model_dir.mkdir(parents=True, exist_ok=True)
            (model_dir / "tokenizer.model").write_bytes(
                f"synthetic-tokenizer-{language}".encode()
            )

    def validate(self, output: Path) -> dict:
        fake_spm = types.SimpleNamespace(SentencePieceProcessor=FakeSentencePieceProcessor)
        with patch.dict(sys.modules, {"sentencepiece": fake_spm}):
            return validate_training_bundle(
                sample_dir=self.sample,
                cuts_dir=self.cuts,
                tokenizer_text_dir=self.tokenizer_text,
                tokenizer_dir=self.tokenizers,
                output_manifest=output,
            )

    def test_valid_four_language_bundle_records_hashes_and_mix(self) -> None:
        output = self.root / "training-bundle.json"
        result = self.validate(output)
        self.assertEqual(result["status"], "indicvoices_training_bundle_valid")
        self.assertEqual(result["language_order"], ["as", "bn", "hi", "or"])
        self.assertEqual(result["tokenizer_models_validated"], 4)
        self.assertEqual(result["lhotse_manifests_validated"], 4)
        bundle = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(len(bundle["tokenizer"]["tokenizer_hashes_by_language_code"]), 4)
        self.assertEqual(len(bundle["lhotse"]["combined_mix_weights"]), 4)
        self.assertFalse(bundle["privacy"]["transcript_values_in_bundle_manifest"])
        self.assertFalse(bundle["privacy"]["speaker_identifiers_in_bundle_manifest"])
        self.assertFalse(bundle["training"]["real_training_started"])
        self.assertTrue((self.cuts / "mix.json").is_file())
        serialized = output.read_text(encoding="utf-8")
        self.assertNotIn("RAW-", serialized)
        self.assertNotIn("নমস্কার", serialized)

    def test_wrong_lhotse_supervision_language_fails_closed(self) -> None:
        cut_path = self.cuts / "train_hindi.jsonl.gz"
        rows = []
        with gzip.open(cut_path, "rt", encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        rows[0]["supervisions"][0]["language"] = "or"
        with gzip.open(cut_path, "wt", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        with self.assertRaisesRegex(TrainingBundleError, "language mismatch"):
            self.validate(self.root / "bad-language-bundle.json")

    def test_wrong_tokenizer_eou_symbol_fails_closed(self) -> None:
        fake_spm = types.SimpleNamespace(
            SentencePieceProcessor=BadEouSentencePieceProcessor
        )
        with patch.dict(sys.modules, {"sentencepiece": fake_spm}):
            with self.assertRaisesRegex(TrainingBundleError, "EOU quote"):
                validate_training_bundle(
                    sample_dir=self.sample,
                    cuts_dir=self.cuts,
                    tokenizer_text_dir=self.tokenizer_text,
                    tokenizer_dir=self.tokenizers,
                    output_manifest=self.root / "bad-eou-bundle.json",
                )

    def test_combined_mix_with_extra_path_fails_closed(self) -> None:
        self._make_cuts()
        wrong = json.loads((self.cuts / "mix_hindi.json").read_text(encoding="utf-8"))
        wrong["/tmp/unrelated-cuts.jsonl.gz"] = 1.0
        (self.cuts / "mix_hindi.json").write_text(json.dumps(wrong), encoding="utf-8")
        with self.assertRaisesRegex(TrainingBundleError, "wrong cut manifest"):
            self.validate(self.root / "bad-mix-bundle.json")


if __name__ == "__main__":
    unittest.main(verbosity=2)
