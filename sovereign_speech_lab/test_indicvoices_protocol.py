import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sovereign_speech_lab"))
from indicvoices_speaker_split import prepare_rows, write_outputs
from audit_indicvoices_splits import audit_split_dir
from validate_prism_dama_matrix import validate_matrix

SECRET = b"protocol-test-only-secret-do-not-use-on-real-data"


def sha(value):
    import hashlib
    return hashlib.sha256(value.encode()).hexdigest()


def source_row(record, split, language, speaker):
    return {
        "source_row_id": record,
        "source_split": split,
        "language": language,
        "speaker_id": speaker,
        "audio_sha256": sha("audio/" + record),
        "text": "verified transcript " + record,
        "license": "CC-BY-4.0",
        "license_source": "synthetic reviewed fixture",
    }


class AuditTests(unittest.TestCase):
    def test_written_manifests_pass_independent_audit(self):
        rows = []
        for language in ("assamese", "bengali"):
            for i in range(50):
                rows.append(source_row(f"tr-{language}-{i}", "train", language,
                                       f"train-{language}-{i}"))
            for i in range(50):
                rows.append(source_row(f"va-{language}-{i}", "valid", language,
                                       f"valid-{language}-{i}"))
        output, _ = prepare_rows(
            rows, dataset_id="ai4bharat/IndicVoices",
            dataset_revision="a" * 40, seed=23, test_fraction=.5,
            speaker_scope="global", reference_field="text",
            license_attested=True, min_speakers_per_language=1,
            speaker_hmac_key=SECRET)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            write_outputs(output, {}, directory)
            report = audit_split_dir(directory)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["speaker_intersections"]["train_dev"]["speakers"], 0)

    def test_independent_audit_catches_speaker_leakage(self):
        common = sha("same speaker key")
        rows = {
            "train": [{
                "record_id":sha("record1"),"source_row_key_hmac_sha256":sha("row1"),
                "language":"hi","speaker_key_hmac_sha256":common,
                "audio_sha256":sha("a"),"split":"train","source_split":"train",
                "license":"CC-BY-4.0","license_source":"test source",
                "license_attestation":"operator_confirmed_access_terms_and_intended_use",
            }],
            "dev": [{
                "record_id":sha("record2"),"source_row_key_hmac_sha256":sha("row2"),
                "language":"hi","speaker_key_hmac_sha256":common,
                "audio_sha256":sha("b"),"split":"dev","source_split":"valid",
                "license":"CC-BY-4.0","license_source":"test source",
                "license_attestation":"operator_confirmed_access_terms_and_intended_use",
            }],
            "test": [{
                "record_id":sha("record3"),"source_row_key_hmac_sha256":sha("row3"),
                "language":"hi","speaker_key_hmac_sha256":sha("speaker2"),
                "audio_sha256":sha("c"),"split":"test","source_split":"valid",
                "license":"CC-BY-4.0","license_source":"test source",
                "license_attestation":"operator_confirmed_access_terms_and_intended_use",
            }],
        }
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for split, items in rows.items():
                (directory / f"{split}.jsonl").write_text(
                    "".join(json.dumps(x) + "\n" for x in items), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "speaker leakage"):
                audit_split_dir(directory)


class MatrixTests(unittest.TestCase):
    def test_protocol_is_structurally_valid_but_not_execution_ready(self):
        config = json.loads(
            (ROOT / "experiments" / "indicvoices_prism_dama_matrix.json").read_text(
                encoding="utf-8"))
        report = validate_matrix(config)
        self.assertEqual(report["protocol_validation"], "PASS")
        self.assertFalse(report["execution_ready"])
        self.assertTrue(any("PRISM" in x for x in report["blockers"]))
        self.assertTrue(any("DAMA" in x for x in report["blockers"]))

    def test_sumra_control_is_separate_from_original_prism(self):
        config = json.loads(
            (ROOT / "experiments" / "indicvoices_prism_dama_matrix.json").read_text(
                encoding="utf-8"))
        arms = {arm["id"]: arm for arm in config["arms"]}
        self.assertIn("sumra_paper_method", arms)
        self.assertIn("prism_original", arms)
        self.assertNotEqual(
            arms["sumra_paper_method"]["method"],
            arms["prism_original"]["method"],
        )
        report = validate_matrix(config)
        self.assertEqual(report["protocol_validation"], "PASS")
        self.assertFalse(report["execution_ready"])
        self.assertTrue(any("SumRA" in x for x in report["blockers"]))
        self.assertTrue(any("PRISM" in x for x in report["blockers"]))

    def test_duplicate_seed_fails_protocol_validation(self):
        config = json.loads(
            (ROOT / "experiments" / "indicvoices_prism_dama_matrix.json").read_text(
                encoding="utf-8"))
        config["common_training_contract"]["seeds"] = [1, 1, 2]
        report = validate_matrix(config)
        self.assertEqual(report["protocol_validation"], "FAIL")


if __name__ == "__main__":
    unittest.main()
