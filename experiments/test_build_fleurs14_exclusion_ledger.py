import hashlib
import io
import json
import unittest
from collections import defaultdict

import numpy as np
import soundfile as sf

from build_fleurs14_exclusion_ledger import (
    normalize_language,
    hashes_from_undecoded_audio,
    parse_validation_jsonl,
    parse_publisher_test_json,
    valid_sha256,
    validate_required_exposure_languages,
)


class Fleurs14ExclusionLedgerTests(unittest.TestCase):
    def test_language_normalization_handles_model_and_config_codes(self):
        for source, expected in (
            ("Assamese", "as"), ("as_in", "as"), ("Bengali", "bn"),
            ("bn_in", "bn"), ("Odia", "or"), ("or_in", "or"),
            ("Gujarati", "gu"), ("ur_pk", "ur"),
        ):
            with self.subTest(source=source):
                self.assertEqual(normalize_language(source), expected)

    def test_unknown_language_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported FLEURS"):
            normalize_language("English")

    def test_legacy_hash_helper_returns_source_and_waveform_hashes(self):
        buffer = io.BytesIO()
        waveform = np.asarray([0.0, 0.25, -0.25, 0.5], dtype=np.float32)
        sf.write(buffer, waveform, 16000, format="WAV", subtype="FLOAT")
        raw = buffer.getvalue()
        hashes = hashes_from_undecoded_audio({"bytes": raw}, allow_resample=False)
        self.assertIn(valid_sha256(__import__("hashlib").sha256(raw).hexdigest()), hashes)
        self.assertEqual(len(hashes), 2)

    def test_waveform_hash_fallback_for_missing_relative_path(self):
        waveform = np.asarray([0.0, 0.25, -0.25, 0.5], dtype=np.float32)
        expected = hashlib.sha256(
            np.ascontiguousarray(waveform.reshape(-1), dtype=np.float32).tobytes()
        ).hexdigest()
        hashes = hashes_from_undecoded_audio(
            {
                "path": "relative-archive-audio.wav",
                "array": waveform,
                "sampling_rate": 16000,
            },
            allow_resample=False,
        )
        self.assertEqual(hashes, {expected})

    def test_missing_path_without_bytes_or_array_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, "no readable source bytes/path or decoded array"):
            hashes_from_undecoded_audio(
                {"path": "relative-archive-audio.wav"},
                allow_resample=False,
            )

    def test_hash_format_is_strict(self):
        digest = "a" * 64
        self.assertEqual(valid_sha256(digest), digest)
        with self.assertRaises(ValueError):
            valid_sha256("not-a-hash")

    def test_exposure_ledger_requires_hashes_for_all_historically_benchmarked_languages(self):
        validation = {"as": {"a" * 64}, "bn": {"b" * 64}, "hi": {"c" * 64}, "or": {"d" * 64}}
        publisher_test = {"as": {"e" * 64}, "bn": {"f" * 64}, "hi": {"1" * 64}, "or": {"2" * 64}}
        validate_required_exposure_languages(validation, publisher_test)

        with self.assertRaisesRegex(RuntimeError, "validation missing=\\['or'\\]"):
            validate_required_exposure_languages(
                {"as": {"a" * 64}, "bn": {"b" * 64}, "hi": {"c" * 64}, "or": set()},
                publisher_test,
            )
        with self.assertRaisesRegex(RuntimeError, "publisher-test missing=\\['hi'\\]"):
            validate_required_exposure_languages(
                validation,
                {"as": {"e" * 64}, "bn": {"f" * 64}, "hi": set(), "or": {"2" * 64}},
            )

    def test_validation_jsonl_extracts_hashes_only_and_deduplicates(self):
        rows = [
            {"language": "Assamese", "audio_sha256": "a" * 64, "hypothesis": "secret text"},
            {"code": "as", "audio_sha256": "a" * 64},
            {"code": "bn", "audio_sha256": "b" * 64},
        ]
        payload = ("\n".join(json.dumps(row) for row in rows) + "\n").encode()
        target = defaultdict(set)
        count = parse_validation_jsonl(payload, target)
        self.assertEqual(count, 3)
        self.assertEqual(target["as"], {"a" * 64})
        self.assertEqual(target["bn"], {"b" * 64})
        self.assertNotIn("secret text", json.dumps({k: sorted(v) for k, v in target.items()}))

    def test_publisher_test_json_extracts_source_hashes_by_config(self):
        document = {
            "results": [
                {"language_config": "as_in", "source_audio_sha256": "c" * 64, "reference": "private"},
                {"language_config": "bn_in", "source_audio_sha256": "d" * 64},
            ]
        }
        target = defaultdict(set)
        count = parse_publisher_test_json(json.dumps(document).encode(), target)
        self.assertEqual(count, 2)
        self.assertEqual(target["as"], {"c" * 64})
        self.assertEqual(target["bn"], {"d" * 64})


if __name__ == "__main__":
    unittest.main()
