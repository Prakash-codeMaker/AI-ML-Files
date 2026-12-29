import unittest
from export_teacher_reliability import build_reliability


class ReliabilityExportTests(unittest.TestCase):
    def setUp(self):
        self.manifest=[]
        self.predictions=[]
        for i in range(20):
            digest=f"{i+1:064x}"
            self.manifest.append({"audio_sha256":digest,"language":"Hindi","split":"dev",
                "speaker_hmac":f"{i+100:064x}","dataset_id":"demo/corpus",
                "dataset_revision":"abcdef123456","transcript":"namaste duniya"})
            for model,hypothesis in (("teacher-a","namaste duniya"),("teacher-b","namaste duniya" if i%2 else "namaste")):
                self.predictions.append({"audio_sha256":digest,"language":"Hindi","model":model,
                    "hypothesis":hypothesis,"split":"dev"})
        self.manifest += [
            {"audio_sha256":"f"*64,"language":"Hindi","split":"train","speaker_hmac":"e"*64,
             "dataset_id":"demo/corpus","dataset_revision":"abcdef123456"},
            {"audio_sha256":"e"*64,"language":"Hindi","split":"test","speaker_hmac":"d"*64,
             "dataset_id":"demo/corpus","dataset_revision":"abcdef123456"},
        ]

    def test_builds_revision_pinned_speaker_disjoint_calibration(self):
        result=build_reliability(self.manifest,self.predictions,min_dev_clips=20)
        self.assertTrue(result["speaker_disjoint"])
        self.assertFalse(result["test_accessed"])
        self.assertEqual(result["dataset_revision"],"abcdef123456")
        self.assertEqual(result["by_language"]["Hindi"]["teacher-a"]["n_speakers"],20)
        self.assertLess(result["by_language"]["Hindi"]["teacher-a"]["wer"],
                        result["by_language"]["Hindi"]["teacher-b"]["wer"])

    def test_rejects_test_predictions(self):
        bad=self.predictions+[{"audio_sha256":"e"*64,"language":"Hindi","model":"teacher-a",
                               "hypothesis":"namaste duniya","split":"test"}]
        with self.assertRaisesRegex(ValueError,"TEST"):
            build_reliability(self.manifest,bad,min_dev_clips=20)

    def test_rejects_speaker_overlap_between_partitions(self):
        manifest=[dict(x) for x in self.manifest]
        manifest[-2]["speaker_hmac"]=manifest[0]["speaker_hmac"]
        with self.assertRaisesRegex(ValueError,"speaker overlap"):
            build_reliability(manifest,self.predictions,min_dev_clips=20)


if __name__=="__main__": unittest.main(verbosity=2)
