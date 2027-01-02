import unittest
import numpy as np

from odia_ctc import extract_features, _ctc_greedy


class OdiaFeatureTests(unittest.TestCase):
    def test_feature_shape_and_finiteness(self):
        audio = np.zeros(16000, dtype=np.float32)
        features = extract_features(audio)
        self.assertEqual(features.shape[0], 80)
        self.assertTrue(np.isfinite(features).all())

    def test_ctc_collapse_and_word_boundary(self):
        vocabulary = ["କ", "▁ଓ", "ଡ଼ିଆ"]
        decoded = _ctc_greedy([0, 0, 3, 1, 1, 2, 3], vocabulary)
        self.assertEqual(decoded, "କ ଓଡ଼ିଆ")


if __name__ == "__main__":
    unittest.main()
