from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from evidence_first_router import load_rows
from speaker_safe_selective_escalation import build_policy, evaluate_policy

from generate_evidence_hypotheses import (
    GenerationError,
    generate_hypotheses,
    load_source_manifest,
)


class FakeModel:
    def __init__(self, name, language=None):
        self.name = name
        self.language = language


class FakeEngine:
    PRAVEGA_REV = "a" * 40
    INDICCONFORMER_REV = "b" * 40
    SRAVAANI_REV = "c" * 40
    SRAVAANI_LANGUAGES = {"bengali", "hindi"}

    def __init__(self):
        self.indic_loads = []
        self.pravega_loads = []
        self.sravaani_loads = []
        self.read_calls = []
        self.transcribed_segments = []
        self.duration = 1.0

    def read_audio(self, path):
        self.read_calls.append(path)
        return list(range(16000)), self.duration, {
            "duration_seconds": self.duration,
            "sample_rate_hz": 16000,
        }

    def load_indicconformer_int8(self, decoder, threads, offline):
        self.indic_loads.append((decoder, threads, offline))
        return FakeModel(f"indicconformer_{decoder}"), "/private/model"

    def load_pravega(self, language, decoder, threads, offline):
        self.pravega_loads.append((language, decoder, threads, offline))
        return FakeModel(f"pravega_{decoder}", language), "/private/model"

    def load_sravaani(self, threads, offline):
        self.sravaani_loads.append((threads, offline))
        return FakeModel("sravaani"), "/private/model"

    def transcribe_one(self, model, route, audio, duration):
        self.transcribed_segments.append((
            route["language"], len(audio), float(duration),
            float(audio[0]), float(audio[-1]),
        ))
        return f"{model.name}:{route['language']}", 0.025, None


class EvidenceHypothesisGenerationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.audio = self.root / "audio.wav"
        self.audio.write_bytes(b"fixture-only-audio-placeholder")
        self.manifest = self.root / "source.jsonl"
        self.key = "private fixture"  # Only HMAC values are stored in these test rows.

    def tearDown(self):
        self.tmp.cleanup()

    def make_rows(self):
        rows = []
        for language in ("assamese", "bengali", "hindi", "odia"):
            for split in ("train", "dev"):
                source_audio = self.root / f"{language}-{split}.wav"
                source_audio.write_bytes(b"fixture-only-audio-placeholder")
                rows.append({
                    "clip_id": f"{language}-{split}-1",
                    "language": language,
                    "split": split,
                    "speaker_hmac": hashlib.sha256(f"{language}-{split}".encode()).hexdigest(),
                    "reference_gold": "gold reference",
                    "reference_source": "gold",
                    "audio_path": str(source_audio),
                    "duration_seconds": 1.0,
                    "domain": "conversation",
                    "snr_db": 20.0,
                })
        return rows

    def write_rows(self, rows):
        self.manifest.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def test_generates_pinned_matched_hypotheses_without_gpu_or_hosted_calls(self):
        self.write_rows(self.make_rows())
        rows = load_source_manifest(self.manifest)
        engine = FakeEngine()
        output, summary = generate_hypotheses(
            rows, engine, ["indicconformer-rnnt", "pravega-beam"], threads=2
        )

        self.assertEqual(len(output), 8)
        self.assertEqual(summary["status"], "completed")
        self.assertFalse(summary["gpu_requested"])
        self.assertEqual(summary["hosted_api_calls"], 0)
        self.assertEqual(summary["candidate_counts"]["indicconformer_rnnt"], 8)
        self.assertEqual(summary["candidate_counts"]["pravega_beam"], 8)
        self.assertEqual(engine.indic_loads, [("rnnt", 2, False)])
        self.assertEqual(len(engine.pravega_loads), 4)
        for row in output:
            self.assertEqual(len(row["hypotheses"]), 2)
            self.assertNotIn("audio_path", row)
            self.assertEqual({h["system_id"] for h in row["hypotheses"]},
                             {"indicconformer_rnnt", "pravega_beam"})
            self.assertTrue(all(h["model_revision"] in {engine.INDICCONFORMER_REV, engine.PRAVEGA_REV}
                                for h in row["hypotheses"]))
            self.assertEqual(row["duration_seconds"], 1.0)

    def test_sraavaani_support_is_language_scoped_without_fabricating_missing_outputs(self):
        self.write_rows(self.make_rows())
        rows = load_source_manifest(self.manifest)
        engine = FakeEngine()
        output, summary = generate_hypotheses(
            rows, engine,
            ["indicconformer-rnnt", "pravega-beam", "sravaani-1.5"],
            threads=1,
        )
        self.assertEqual(summary["candidate_counts"]["sravaani_15"], 4)
        self.assertEqual(len(engine.sravaani_loads), 2)
        for row in output:
            systems = {h["system_id"] for h in row["hypotheses"]}
            if row["language"] in {"bengali", "hindi"}:
                self.assertIn("sravaani_15", systems)
                self.assertEqual(len(systems), 3)
            else:
                self.assertNotIn("sravaani_15", systems)
                self.assertEqual(len(systems), 2)

    def test_segment_offsets_crop_the_shared_recording_and_reuse_decoded_audio(self):
        rows = []
        for base in self.make_rows():
            for index, start in enumerate((0.25, 0.50)):
                row = dict(base)
                row["clip_id"] = f"{base['clip_id']}-segment-{index}"
                row["audio_start_seconds"] = start
                row["audio_end_seconds"] = start + 0.25
                row["duration_seconds"] = 0.25
                rows.append(row)

        self.write_rows(rows)
        source = load_source_manifest(self.manifest)
        engine = FakeEngine()
        output, summary = generate_hypotheses(
            source, engine, ["indicconformer-rnnt", "pravega-beam"],
            threads=2, offline=True,
        )

        self.assertEqual(len(output), 16)
        self.assertEqual(summary["candidate_counts"]["indicconformer_rnnt"], 16)
        self.assertEqual(summary["candidate_counts"]["pravega_beam"], 16)
        # Eight unique recordings are decoded once per candidate, not once per segment.
        self.assertEqual(len(engine.read_calls), 16)
        self.assertEqual(len(set(engine.read_calls)), 8)
        self.assertEqual(len(engine.transcribed_segments), 32)
        for language, samples, duration, first, last in engine.transcribed_segments:
            self.assertEqual(samples, 4000)
            self.assertAlmostEqual(duration, 0.25, places=6)
            self.assertIn(first, (4000.0, 8000.0))
            self.assertEqual(last, first + 3999.0)

    def test_rejects_unpaired_or_out_of_range_segment_offsets(self):
        rows = self.make_rows()
        rows[0]["audio_start_seconds"] = 0.5
        self.write_rows(rows)
        with self.assertRaisesRegex(GenerationError, "both segment start and end"):
            load_source_manifest(self.manifest)

        rows = self.make_rows()
        rows[0]["audio_start_seconds"] = 0.5
        rows[0]["audio_end_seconds"] = 0.8
        rows[0]["duration_seconds"] = 0.5
        self.write_rows(rows)
        with self.assertRaisesRegex(GenerationError, "does not match segment offsets"):
            load_source_manifest(self.manifest)

        rows = self.make_rows()
        rows[0]["audio_start_seconds"] = 0.9
        rows[0]["audio_end_seconds"] = 1.2
        rows[0]["duration_seconds"] = 0.3
        self.write_rows(rows)
        source = load_source_manifest(self.manifest)
        with self.assertRaisesRegex(GenerationError, "offsets exceed"):
            generate_hypotheses(
                source, FakeEngine(), ["indicconformer-rnnt", "pravega-beam"]
            )

    def test_rejects_source_recording_shared_between_train_and_dev(self):
        rows = self.make_rows()
        rows[1]["audio_path"] = rows[0]["audio_path"]
        self.write_rows(rows)
        with self.assertRaisesRegex(GenerationError, "source recording leakage"):
            load_source_manifest(self.manifest)


    def test_rejects_recording_hmac_shared_between_train_and_dev(self):
        rows = self.make_rows()
        rows[1]["recording_hmac"] = rows[0]["recording_hmac"] = "d" * 64
        self.write_rows(rows)
        with self.assertRaisesRegex(GenerationError, "source recording HMAC leakage"):
            load_source_manifest(self.manifest)

    def test_rejects_malformed_recording_hmac(self):
        rows = self.make_rows()
        rows[0]["recording_hmac"] = "not-a-valid-hmac"
        self.write_rows(rows)
        with self.assertRaisesRegex(GenerationError, "recording_hmac must be a 64-character"):
            load_source_manifest(self.manifest)

    def test_rejects_test_rows_before_any_model_is_loaded(self):
        rows = self.make_rows()
        rows[0]["split"] = "test"
        self.write_rows(rows)
        with self.assertRaisesRegex(GenerationError, "TEST rows are forbidden"):
            load_source_manifest(self.manifest)

    def test_rejects_pseudo_reference_rows(self):
        rows = self.make_rows()
        rows[0]["reference_source"] = "pseudo"
        self.write_rows(rows)
        with self.assertRaisesRegex(GenerationError, "human gold"):
            load_source_manifest(self.manifest)

    def test_rejects_speaker_overlap_between_train_and_dev(self):
        rows = self.make_rows()
        rows[1]["speaker_hmac"] = rows[0]["speaker_hmac"]
        self.write_rows(rows)
        with self.assertRaisesRegex(GenerationError, "speaker leakage"):
            load_source_manifest(self.manifest)

    def test_rejects_missing_audio_path(self):
        rows = self.make_rows()
        rows[0]["audio_path"] = str(self.root / "missing.wav")
        self.write_rows(rows)
        with self.assertRaises(FileNotFoundError):
            load_source_manifest(self.manifest)

    def test_rejects_audio_duration_mismatch(self):
        self.write_rows(self.make_rows())
        rows = load_source_manifest(self.manifest)
        engine = FakeEngine()
        engine.duration = 10.0
        with self.assertRaisesRegex(GenerationError, "duration mismatch"):
            generate_hypotheses(rows, engine, ["indicconformer-rnnt", "pravega-beam"])

    def test_rejects_unknown_candidate(self):
        self.write_rows(self.make_rows())
        rows = load_source_manifest(self.manifest)
        with self.assertRaisesRegex(GenerationError, "unknown candidate"):
            generate_hypotheses(rows, FakeEngine(), ["unknown"])

    def test_requires_two_genuine_candidates_per_clip(self):
        self.write_rows(self.make_rows())
        rows = load_source_manifest(self.manifest)
        with self.assertRaisesRegex(GenerationError, "fewer than two supported candidates"):
            generate_hypotheses(rows, FakeEngine(), ["sravaani-1.5", "pravega-beam"])

    def test_generated_hypotheses_flow_into_speaker_safe_policy_end_to_end(self):
        source_rows = []
        for language in ("assamese", "bengali", "hindi", "odia"):
            for split, speaker_count in (("train", 4), ("dev", 2)):
                source_audio = self.root / f"{language}-{split}.wav"
                source_audio.write_bytes(b"fixture-only-audio-placeholder")
                for speaker_index in range(speaker_count):
                    source_rows.append({
                        "clip_id": f"{language}-{split}-{speaker_index}",
                        "language": language,
                        "split": split,
                        "speaker_hmac": hashlib.sha256(
                            f"{language}-{split}-{speaker_index}".encode()
                        ).hexdigest(),
                        "reference_gold": f"indicconformer_rnnt:{language}",
                        "reference_source": "gold",
                        "audio_path": str(source_audio),
                        "duration_seconds": 1.0,
                        "domain": "conversation",
                        "snr_db": 20.0,
                    })

        self.write_rows(source_rows)
        validated_source = load_source_manifest(self.manifest)
        generated, generation_summary = generate_hypotheses(
            validated_source,
            FakeEngine(),
            ["indicconformer-rnnt", "pravega-beam"],
            threads=2,
            offline=True,
        )

        hypotheses_path = self.root / "matched_hypotheses.jsonl"
        with hypotheses_path.open("w", encoding="utf-8") as handle:
            for row in generated:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        # This is the exact JSONL shape written by the real generator. Verify
        # the shared evidence manifest loader accepts it before training.
        matched_rows = load_rows(hypotheses_path)
        self.assertEqual(generation_summary["clips"], 24)
        self.assertEqual(generation_summary["candidate_counts"]["indicconformer_rnnt"], 24)
        self.assertEqual(generation_summary["candidate_counts"]["pravega_beam"], 24)
        self.assertEqual(len(matched_rows), 24)

        primary = {language: "indicconformer_rnnt" for language in
                   ("assamese", "bengali", "hindi", "odia")}
        specialist = {language: "pravega_beam" for language in
                      ("assamese", "bengali", "hindi", "odia")}
        policy = build_policy(matched_rows, primary, specialist, folds=4, seed=19)
        report = evaluate_policy(matched_rows, policy, bootstrap_reps=200, seed=19)

        self.assertEqual(policy["training_split"], "human_gold_train_only")
        self.assertEqual(report["scope"],
                         "speaker-disjoint DEV; policy and threshold learned from human-gold TRAIN only")
        self.assertEqual(report["dev_clips"], 8)
        self.assertFalse(report["privacy"]["private_content_exported"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
