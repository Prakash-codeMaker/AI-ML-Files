from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPT_DIR))
from split_bhojpuri_by_speaker import assign_speakers


def rows_for_speakers(count: int = 30) -> list[dict]:
    rows = []
    for i in range(count):
        speaker = f"speaker-{i:03d}"
        group_size = 1 + (i % 4)
        for j in range(group_size):
            rows.append({
                "id": f"{speaker}-clip-{j}",
                "audio_filepath": f"audio/{speaker}-{j}.wav",
                "text": f"भोजपुरी वाक्य {i} {j}",
                "lang": "bho",
                "speaker_id": speaker,
                "duration": 2.5,
            })
    return rows


class SpeakerSplitTests(unittest.TestCase):
    def test_split_is_speaker_disjoint_and_preserves_all_rows(self) -> None:
        rows = rows_for_speakers()
        buckets, assignment = assign_speakers(
            rows, {"train": 0.8, "dev": 0.1, "test": 0.1}, seed=20270102
        )
        sets = {
            name: {row["speaker_id"] for row in bucket}
            for name, bucket in buckets.items()
        }
        self.assertGreaterEqual(len(sets["train"]), 1)
        self.assertGreaterEqual(len(sets["dev"]), 1)
        self.assertGreaterEqual(len(sets["test"]), 1)
        self.assertFalse(sets["train"] & sets["dev"])
        self.assertFalse(sets["train"] & sets["test"])
        self.assertFalse(sets["dev"] & sets["test"])
        self.assertEqual(sum(len(x) for x in buckets.values()), len(rows))
        self.assertEqual(len(assignment), 30)

    def test_split_is_deterministic(self) -> None:
        rows = rows_for_speakers()
        ratios = {"train": 0.8, "dev": 0.1, "test": 0.1}
        first, first_assign = assign_speakers(rows, ratios, seed=99)
        second, second_assign = assign_speakers(list(reversed(rows)), ratios, seed=99)
        self.assertEqual(first_assign, second_assign)
        for split in ("train", "dev", "test"):
            self.assertEqual(
                [r["id"] for r in first[split]],
                [r["id"] for r in second[split]],
            )

    def test_missing_speaker_is_rejected(self) -> None:
        rows = rows_for_speakers()
        rows[0]["speaker_id"] = ""
        with self.assertRaisesRegex(ValueError, "no speaker_id"):
            assign_speakers(rows, {"train": 0.8, "dev": 0.1, "test": 0.1}, seed=7)


if __name__ == "__main__":
    unittest.main()
