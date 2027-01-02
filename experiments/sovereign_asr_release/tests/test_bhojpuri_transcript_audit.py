from __future__ import annotations
import csv, json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_bhojpuri_transcripts import inspect_text, audit_split, load_decisions

class TranscriptAuditTests(unittest.TestCase):
    def test_native_devanagari_text_is_low_risk_and_unchanged(self):
        row=inspect_text("हमनी के गाँव में आज बरखा भइल")
        self.assertEqual(row["flags"],[])
        self.assertEqual(row["proposed_text_after_tag_removal"],row["raw_text"])

    def test_markup_is_flagged_and_proposed_strip_is_not_applied(self):
        row=inspect_text("हमनी <inhaling> गाँव में <unintelligible>")
        self.assertIn("annotation_markup",row["flags"])
        self.assertNotIn("annotation_only_no_lexical_target",row["flags"])
        self.assertEqual(row["proposed_text_after_tag_removal"],"हमनी गाँव में")
        self.assertFalse(row["eligible_without_human_review"])
        empty=inspect_text("<unintelligible>")
        self.assertIn("annotation_only_no_lexical_target",empty["flags"])

    def test_latin_and_digits_are_flagged(self):
        row=inspect_text("हम school 2 बजे जइब")
        self.assertIn("latin_script_or_code_switch",row["flags"])
        self.assertIn("numeric_token",row["flags"])

    def test_bracketed_latin_gloss_is_distinct_from_spoken_latin(self):
        row=inspect_text("फ्रीचार्ज [Freecharge] के कार्ड [Card] से भुगतान")
        self.assertIn("bracketed_latin_gloss",row["flags"])
        self.assertNotIn("latin_script_or_code_switch",row["flags"])
        self.assertEqual(row["bracketed_latin_terms"],["Freecharge","Card"])
        self.assertGreater(row["bracketed_latin_char_count"],0)

    def test_latin_inside_angle_annotation_is_not_code_switch(self):
        row=inspect_text("हमनी <Persistent-noise-start> गाँव में <Persistent-noise-end>")
        self.assertIn("annotation_markup",row["flags"])
        self.assertNotIn("latin_script_or_code_switch",row["flags"])

    def test_other_script_letters_are_flagged(self):
        row=inspect_text("हमನಿ ગામમાં")
        self.assertIn("non_devanagari_script",row["flags"])

    def test_human_approval_requires_explicit_target_and_no_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"decisions.csv"
            path.write_text("sample_id,decision,approved_text\ns1,APPROVE,\n",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"APPROVE requires approved_text"):
                load_decisions(path,{"s1"})
            path.write_text("sample_id,decision,approved_text\ns1,APPROVE,हमनी गाँव में\n",encoding="utf-8")
            self.assertEqual(load_decisions(path,{"s1"})["s1"]["decision"],"APPROVE")

    def test_unknown_or_test_id_cannot_be_approved(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"decisions.csv"
            path.write_text("sample_id,decision,approved_text\ntest1,APPROVE,बात\n",encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"unknown/non-review"):
                load_decisions(path,{"train1"})

    def test_pending_flagged_rows_are_held_out_but_clean_rows_preserved(self):
        rows=[
            {"id":"clean","lang":"bho","speaker_id":"sp1","text":"हमनी के गाँव में आज बरखा भइल","audio_filepath":"a.wav","duration":3.0},
            {"id":"tagged","lang":"bho","speaker_id":"sp2","text":"हमनी <inhaling> गाँव में","audio_filepath":"b.wav","duration":3.0},
        ]
        ready, review, audit, counts=audit_split("train",rows,{}, {})
        self.assertEqual([r["id"] for r in ready],["clean"])
        self.assertEqual([r["sample_id"] for r in review],["tagged"])
        self.assertFalse(audit[1]["included_in_manifest"])

if __name__=="__main__":
    unittest.main()
