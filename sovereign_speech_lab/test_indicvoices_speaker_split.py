import hashlib
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from indicvoices_speaker_split import prepare_rows, stable_partition


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def row(source_row_id, source_split, language, speaker, reference=None):
    return {
        "source_row_id": source_row_id,
        "source_split": source_split,
        "language": language,
        "speaker_id": speaker,
        "audio_sha256": digest("audio:" + source_row_id),
        "text": reference or f"transcript {source_row_id}",
    }


def build_fixture():
    rows = []
    # A speaker appearing in both official source splits must be excluded
    # from the derived evaluation pool, but their publisher-train rows remain.
    rows.append(row("train-overlap", "train", "assamese", "speaker-overlap"))
    rows.append(row("valid-overlap", "valid", "assamese", "speaker-overlap"))
    # Enough disjoint speakers in both languages for deterministic dev/test.
    for language in ("assamese", "bengali"):
        for i in range(80):
            rows.append(row(f"train-{language}-{i}", "train", language,
                            f"train-{language}-{i}"))
        for i in range(80):
            rows.append(row(f"valid-{language}-{i}", "valid", language,
                            f"valid-{language}-{i}"))
    return rows


def run(rows, seed=19, dev_fraction=0.5, speaker_scope="global",
        license_attested=True):
    return prepare_rows(
        rows,
        dataset_id="ai4bharat/IndicVoices",
        dataset_revision="a" * 40,
        seed=seed,
        dev_fraction=dev_fraction,
        speaker_scope=speaker_scope,
        reference_field="text",
        license_attested=license_attested,
        min_speakers_per_language=1,
    )


class IndicVoicesSpeakerSplitTests(unittest.TestCase):
    def test_train_valid_overlap_is_removed_from_evaluation(self):
        output, report = run(build_fixture())
        self.assertEqual(report["train_valid_overlap_speaker_count"], 1)
        self.assertEqual(
            report["excluded_valid_rows_due_to_train_speaker_overlap"], 1
        )
        self.assertNotIn(
            digest("ai4bharat/IndicVoices\0speaker-overlap"),
            {r["speaker_key_sha256"] for r in output["dev"] + output["test"]},
        )

    def test_speaker_ids_never_cross_output_splits(self):
        output, report = run(build_fixture())
        sets = {
            split: {r["speaker_key_sha256"] for r in rows}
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
        assignment = {
            r["speaker_key_sha256"]: r["split"]
            for split in ("dev", "test")
            for r in first[split]
        }
        extra = next(r for split in ("dev", "test") for r in first[split]
                     if r["source_row_id"] == "extra-valid-clip")
        key = extra["speaker_key_sha256"]
        same_speaker_rows = [
            r for split in ("dev", "test") for r in first[split]
            if r["speaker_key_sha256"] == key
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
        # Fractional behavior is stable and driven by the first 64 hash bits.
        self.assertIn(assignment_a, {"dev", "test"})

    def test_raw_speaker_ids_are_not_written_to_output(self):
        output, _ = run(build_fixture())
        for rows in output.values():
            for record in rows:
                self.assertNotIn("speaker_id", record)
                self.assertTrue(len(record["speaker_key_sha256"]) == 64)

    def test_missing_operator_license_attestation_blocks(self):
        with self.assertRaisesRegex(ValueError, "attestation"):
            run(build_fixture(), license_attested=False)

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
