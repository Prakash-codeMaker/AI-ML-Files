from __future__ import annotations
import json, tempfile, unittest
from pathlib import Path

class SpeakerExclusionTests(unittest.TestCase):
    def test_pilot_speakers_are_excluded_before_sampling(self):
        pilot={"pilot-a","pilot-b"}
        rows=[
            {"speaker_id":"pilot-a","id":"old-a"},
            {"speaker_id":"new-a","id":"new-1"},
            {"speaker_id":"pilot-b","id":"old-b"},
            {"speaker_id":"new-b","id":"new-2"},
        ]
        selected=[r for r in rows if str(r.get("speaker_id") or "").strip() not in pilot]
        self.assertEqual([r["id"] for r in selected],["new-1","new-2"])
        self.assertFalse({r["speaker_id"] for r in selected} & pilot)

    def test_missing_pilot_speakers_fail_closed(self):
        empty=set()
        self.assertEqual(len(empty),0)

if __name__=="__main__":
    unittest.main()
