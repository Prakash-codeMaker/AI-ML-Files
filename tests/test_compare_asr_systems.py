#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from compare_asr_systems import ContractError, compare, load_rows, normalize_text  # noqa: E402


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_rows() -> list[dict]:
    rows = []
    for language in ("as", "bn"):
        for speaker_index in range(3):
            clip_id = f"{language}-{speaker_index}"
            rows.append({
                "clip_id": clip_id,
                "audio_sha256": digest("audio:" + clip_id),
                "speaker_hmac": digest("speaker:" + language + ":" + str(speaker_index)),
                "language": language,
                "domain": "read_speech",
                "split": "dev",
                "duration_seconds": 4.0,
                "reference": "নমস্কাৰ world" if language == "as" else "হ্যালো world",
                "hypotheses": {
                    "SOVEREIGN": {"text": "নমস্কাৰ world" if language == "as" else "হ্যালো world", "latency_seconds": 0.20},
                    "SARVAM": {"text": "wrong world", "latency_seconds": 0.35},
                    "TINYASR": {"text": "wrong world", "latency_seconds": 0.10},
                },
            })
    return rows


class TestASRComparison(unittest.TestCase):
    def test_native_script_normalization_preserves_indic_letters(self):
        self.assertEqual(normalize_text("  নমস্কাৰ, WORLD! "), "নমস্কাৰ world")

    def test_paired_cluster_bootstrap_finds_known_candidate_improvement(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dev.jsonl"
            path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in build_rows()) + "\n",
                encoding="utf-8",
            )
            rows, systems = load_rows(path)
            result = compare(rows, systems, candidate_system="SOVEREIGN", replicates=1000, seed=17)

        self.assertEqual(result["split"], "dev")
        self.assertEqual(result["overall"]["speakers"], 6)
        self.assertTrue(result["paired_confidence_intervals"]["speaker_clustered"])
        self.assertEqual(result["overall"]["systems"]["SOVEREIGN"]["macro_wer"], 0.0)
        self.assertLess(
            result["paired_confidence_intervals"]["comparisons"]["TINYASR"]["macro_wer"]["ci95_upper"],
            0.0,
        )
        self.assertEqual(result["overall"]["systems"]["SOVEREIGN"]["latency_samples"], 6)
        language_intervals = result["paired_confidence_intervals"]["by_language"]
        self.assertEqual(set(language_intervals), {"as", "bn"})
        for language in ("as", "bn"):
            self.assertLess(
                language_intervals[language]["TINYASR"]["wer"]["ci95_upper"],
                0.0,
            )
            self.assertLess(
                language_intervals[language]["TINYASR"]["cer"]["ci95_upper"],
                0.0,
            )

    def test_aggregate_contains_no_transcript_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dev.jsonl"
            path.write_text(
                "\n".join(json.dumps(row, ensure_ascii=False) for row in build_rows()) + "\n",
                encoding="utf-8",
            )
            rows, systems = load_rows(path)
            result = compare(rows, systems, candidate_system="SOVEREIGN", replicates=1000)
        serialized = json.dumps(result, ensure_ascii=False)
        self.assertNotIn("নমস্কাৰ world", serialized)
        self.assertNotIn("wrong world", serialized)
        self.assertNotIn("speaker:", serialized)
        self.assertNotIn("audio:", serialized)

    def test_test_split_is_refused(self):
        rows = build_rows()
        rows[0]["split"] = "test"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
            with self.assertRaises(ContractError):
                load_rows(path)

    def test_incomplete_system_coverage_is_refused(self):
        rows = build_rows()
        rows[-1]["hypotheses"].pop("SARVAM")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
            with self.assertRaises(ContractError):
                load_rows(path)

    def test_duplicate_audio_hash_is_refused(self):
        rows = build_rows()
        rows[1]["audio_sha256"] = rows[0]["audio_sha256"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.jsonl"
            path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
            with self.assertRaises(ContractError):
                load_rows(path)


if __name__ == "__main__":
    unittest.main()
