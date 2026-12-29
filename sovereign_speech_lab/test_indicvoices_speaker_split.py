import hashlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from indicvoices_speaker_split import (
    prepare_rows, stable_partition, stable_speaker_key
)

SECRET = b"unit-test-only-hmac-secret-never-for-real-data"
LICENSE = "CC-BY-4.0"
LICENSE_SOURCE = "operator-reviewed source metadata fixture"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def row(source_row_id, source_split, language, speaker, reference=None,
        license_value=LICENSE, license_source=LICENSE_SOURCE):
    return {
        "source_row_id": source_row_id,
        "source_split": source_split,
        "language": language,
        "speaker_id": speaker,
        "audio_sha256": digest("audio:" + source_row_id),
        "text": reference or f"transcript {source_row_id}",
        "license": license_value,
        "license_source": license_source,
    }


def build_fixture():
    rows = []
    rows.append(row("train-overlap", "train", "assamese", "speaker-overlap"))
    rows.append(row("valid-overlap", "valid", "assamese", "speaker-overlap"))
    for language in ("assamese", "bengali"):
        for i in range(80):
            rows.append(row(f"train-{language}-{i}", "train", language,
                            f"train-{language}-{i}"))
        for i in range(80):
            rows.append(row(f"valid-{language}-{i}", "valid", language,
                            f"valid-{language}-{i}"))
    return rows


def run(rows, seed=19, test_fraction=0.5, speaker_scope="global",
        license_attested=True, secret=SECRET):
    return prepare_rows(
        rows,
        dataset_id="ai4bharat/IndicVoices",
        dataset_revision="a" * 40,
        seed=seed,
        test_fraction=test_fraction,
        speaker_scope=speaker_scope,
        reference_field="text",
        license_attested=license_attested,
        min_speakers_per_language=1,
        speaker_hmac_key=secret,
    )


class IndicVoicesSpeakerSplitTests(unittest.TestCase):
    def test_train_valid_overlap_is_removed_from_evaluation(self):
        output, report = run(build_fixture())
        expected = stable_speaker_key(
            "ai4bharat/IndicVoices", "assamese", "speaker-overlap",
            "global", SECRET
        )
        self.assertEqual(report["train_valid_overlap_speaker_count"], 1)
        self.assertEqual(report["excluded_valid_rows_due_to_train_speaker_overlap"], 1)
        self.assertNotIn(
            expected,
            {r["speaker_key_hmac_sha256"] for r in output["dev"] + output["test"]},
        )

    def test_speaker_ids_never_cross_output_splits(self):
        output, report = run(build_fixture())
        sets = {
            split: {r["speaker_key_hmac_sha256"] for r in rows}
            for split, rows in output.items()
        }
        self.assertFalse(sets["train"] & sets["dev"])
        self.assertFalse(sets["train"] & sets["test"])
        self.assertFalse(sets["dev"] & sets["test"])
        self.assertEqual(report["speaker_intersections"]["train_dev"], 0)

    def test_all_clips_from_same_speaker_stay_together(self):
        rows = build_fixture()
        rows.append(row("extra-valid-clip", "valid", "assamese",
                        "valid-assamese-3"))
        first, _ = run(rows, seed=29)
        second, _ = run(rows, seed=29)
        extra = next(r for split in ("dev", "test") for r in first[split]
                     if r["source_row_key_hmac_sha256"] ==
                     __import__("indicvoices_speaker_split").hmac_key(
                         SECRET, "source-row", "extra-valid-clip"))
        key = extra["speaker_key_hmac_sha256"]
        same_speaker_rows = [
            r for split in ("dev", "test") for r in first[split]
            if r["speaker_key_hmac_sha256"] == key
        ]
        self.assertTrue(all(r["split"] == extra["split"] for r in same_speaker_rows))
        self.assertEqual(
            [(x["record_id"], x["split"]) for split in ("dev", "test")
             for x in first[split]],
            [(x["record_id"], x["split"]) for split in ("dev", "test")
             for x in second[split]],
        )

    def test_partition_respects_test_fraction_and_seed(self):
        key = digest("speaker-1")
        assignment_a = stable_partition("dataset", key, 7, 0.75)
        assignment_b = stable_partition("dataset", key, 7, 0.75)
        self.assertEqual(assignment_a, assignment_b)
        self.assertIn(assignment_a, {"dev", "test"})

    def test_raw_speaker_and_source_ids_are_not_written(self):
        output, _ = run(build_fixture())
        for rows in output.values():
            for record in rows:
                self.assertNotIn("speaker_id", record)
                self.assertNotIn("source_row_id", record)
                self.assertEqual(len(record["speaker_key_hmac_sha256"]), 64)
                self.assertEqual(len(record["source_row_key_hmac_sha256"]), 64)

    def test_row_level_license_provenance_is_preserved(self):
        rows = build_fixture()
        rows[-1]["license"] = "different-reviewed-license"
        rows[-1]["license_source"] = "specific release metadata"
        output, report = run(rows)
        last = next(r for split in output.values() for r in split
                    if r["license"] == "different-reviewed-license")
        self.assertEqual(last["license_source"], "specific release metadata")
        self.assertIn("different-reviewed-license", report["licenses_in_export"])

    def test_missing_operator_license_attestation_blocks(self):
        with self.assertRaisesRegex(ValueError, "reviewed"):
            run(build_fixture(), license_attested=False)

    def test_missing_row_level_license_blocks(self):
        rows = build_fixture()
        del rows[0]["license_source"]
        with self.assertRaisesRegex(ValueError, "license_source"):
            run(rows)

    def test_short_hmac_key_blocks(self):
        with self.assertRaisesRegex(ValueError, "32 bytes"):
            run(build_fixture(), secret=b"too-short")

    def test_duplicate_audio_hash_blocks_split(self):
        rows = build_fixture()
        duplicate = dict(rows[-1])
        duplicate["source_row_id"] = "duplicate-id-with-same-audio"
        rows.append(duplicate)
        with self.assertRaisesRegex(ValueError, "duplicate audio content"):
            run(rows)

    def test_unknown_source_split_is_rejected(self):
        rows = build_fixture()
        rows[0]["source_split"] = "test"
        with self.assertRaisesRegex(ValueError, "unsupported source_split"):
            run(rows)

    def test_missing_speaker_identity_is_rejected(self):
        rows = build_fixture()
        rows[0]["speaker_id"] = ""
        with self.assertRaisesRegex(ValueError, "speaker_id"):
            run(rows)


if __name__ == "__main__":
    unittest.main()
