import csv
import tempfile
import unittest
from pathlib import Path

from prepare_common_voice28 import opaque_speaker_hmac, prepare, _speaker_split


class CommonVoice28PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "clips").mkdir()
        self.key = b"unit-test-speaker-hmac-key-32-bytes!"
        self.speakers = [f"opaque-client-{i:02d}" for i in range(12)]
        self.hmacs = {x: opaque_speaker_hmac(x, self.key) for x in self.speakers}
        self.publisher_dev_speakers = {self.hmacs[x] for x in self.speakers[6:]}\n        self.additional_dev_speakers = _speaker_split({self.hmacs[x] for x in self.speakers[:6]}, 25.0, 29)\n        self.dev_speakers = self.publisher_dev_speakers | self.additional_dev_speakers\n        self.train_speaker = next(x for x in self.speakers[:6] if self.hmacs[x] not in self.dev_speakers)\n        self.dev_speaker = self.speakers[6]

    def tearDown(self):
        self.tmp.cleanup()

    def write_tsv(self, name, rows):
        path = self.root / name
        fieldnames = ["client_id", "path", "sentence", "up_votes", "down_votes"]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        return path

    def make_clip(self, name, audio_bytes):
        path = self.root / "clips" / name
        path.write_bytes(audio_bytes)
        return name

    def good_row(self, client_id, name, sentence):
        return {"client_id": client_id, "path": self.make_clip(name, name.encode("utf-8")),
                "sentence": sentence, "up_votes": "2", "down_votes": "0"}

    def write_sources(self):
        labelled = [self.good_row(x, f"label-{i}.mp3", f"validated transcript {i}")
                    for i, x in enumerate(self.speakers)]
        # Deliberately spread labelled contributors across both publisher files.
        self.write_tsv("train.tsv", labelled[:6])
        self.write_tsv("dev.tsv", labelled[6:])
        self.write_tsv("other.tsv", [
            {"client_id": self.train_speaker, "path": self.make_clip("unlabelled.mp3", b"unlabelled audio"),
             "sentence": "THIS UNVERIFIED SENTENCE MUST NEVER BE USED", "up_votes": "0", "down_votes": "0"},
            {"client_id": self.dev_speaker, "path": self.make_clip("heldout-other.mp3", b"dev speaker unlabeled"),
             "sentence": "DO NOT USE", "up_votes": "0", "down_votes": "0"},
        ])
        # A sentinel test file proves the preparation path does not require it.
        (self.root / "test.tsv").write_text("not a TSV and must not be read", encoding="utf-8")

    def run_prepare(self):
        self.write_sources()
        return prepare(self.root, "Tamil", "ta", "cv28-tamil-test", "cv-corpus-28.0-2026-12-04",
                       "https://example.invalid/common-voice", self.key, dev_percent=25.0, seed=29)

    def test_builds_speaker_disjoint_labelled_dev_and_unlabelled_train(self):
        manifest, stats = self.run_prepare()
        train = [x for x in manifest if x["split"] == "train"]
        dev = [x for x in manifest if x["split"] == "dev"]
        self.assertTrue(train and dev)
        self.assertTrue(all("transcript" in x for x in dev))
        self.assertTrue(any("transcript" in x for x in train))
        pseudo_rows = [x for x in train if "transcript" not in x]
        self.assertEqual(len(pseudo_rows), 1)
        self.assertEqual(stats["other_sentence_text_used"], False)
        self.assertEqual(stats["test_tsv_opened"], False)
        self.assertEqual(stats["raw_client_ids_exported"], False)
        self.assertEqual(stats["train_dev_speaker_overlap"], 0)
        self.assertNotIn("THIS UNVERIFIED SENTENCE MUST NEVER BE USED", str(manifest))
        self.assertNotIn("opaque-client", str(manifest))
        self.assertEqual(pseudo_rows[0]["source_bucket"], "other_unlabelled")

    def test_uses_hmac_not_raw_client_id(self):
        manifest, _ = self.run_prepare()
        for row in manifest:
            self.assertEqual(len(row["speaker_hmac"]), 64)
            self.assertNotIn("client_id", row)
            self.assertNotIn("opaque-client", str(row))

    def test_rejects_path_traversal(self):
        self.write_sources()
        # Change a labelled path to an escaping path. The file must fail closed.
        rows = [\n            {"client_id": self.speakers[0], "path": "../../escape.mp3",\n             "sentence": "text", "up_votes": "2", "down_votes": "0"},\n            self.good_row(self.speakers[1], "additional-train.mp3", "another transcript"),\n        ]\n        self.write_tsv("train.tsv", rows)
        with self.assertRaisesRegex(ValueError, "Unsafe Common Voice audio path|escapes corpus root"):
            prepare(self.root, "Tamil", "ta", "cv28-tamil-test", "cv-corpus-28.0-2026-12-04",
                    "https://example.invalid/common-voice", self.key, dev_percent=25.0, seed=29)

    def test_rejects_missing_unlabelled_pool(self):
        self.write_sources()
        self.write_tsv("other.tsv", [])
        with self.assertRaisesRegex(ValueError, "No unlabeled TRAIN clips"):
            prepare(self.root, "Tamil", "ta", "cv28-tamil-test", "cv-corpus-28.0-2026-12-04",
                    "https://example.invalid/common-voice", self.key, dev_percent=25.0, seed=29)


if __name__ == "__main__":
    unittest.main(verbosity=2)
