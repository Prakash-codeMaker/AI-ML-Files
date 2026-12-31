import unittest

import numpy as np

import run_northeastbench_assamese as bench


class NortheastBenchAssameseTests(unittest.TestCase):
    def test_dataset_revision_and_target_split_are_pinned(self):
        self.assertEqual(len(bench.DATASET_REVISION), 40)
        self.assertEqual(bench.DATASET_CONFIG, "Assamese")
        self.assertEqual(bench.DATASET_SPLIT, "test")
        self.assertEqual(bench.DATASET_LICENSE, "CC-BY-4.0")

    def test_reference_normalization_removes_markers_and_punctuation(self):
        value = "  HELLO, <noise> World! {correction} [aside] "
        self.assertEqual(bench.normalize_reference_text(value), "hello world")

    def test_audio_array_resamples_and_downmixes(self):
        # 44.1 kHz, two channels, channels-last.
        samples = np.zeros((44100, 2), dtype=np.float32)
        array, sr = bench._audio_array({
            "array": samples,
            "sampling_rate": 44100,
        })
        self.assertEqual(sr, 16000)
        self.assertEqual(array.ndim, 1)
        self.assertEqual(len(array), 16000)

    def test_audio_array_decodes_encoded_wav_bytes_without_torchcodec(self):
        import io
        import soundfile as sf

        wav = io.BytesIO()
        sf.write(wav, np.zeros(16000, dtype=np.float32), 16000, format="WAV")
        array, sr = bench._audio_array({
            "bytes": wav.getvalue(),
            "path": None,
            "sampling_rate": 16000,
        })
        self.assertEqual(sr, 16000)
        self.assertEqual(array.ndim, 1)
        self.assertEqual(len(array), 16000)

    def test_aggregate_metrics_are_micro_weighted(self):
        rows = [
            {"wer_errors": 2, "wer_units": 10, "cer_errors": 5, "cer_units": 30,
             "latency_seconds": 0.2, "rtf": 0.1},
            {"wer_errors": 3, "wer_units": 20, "cer_errors": 7, "cer_units": 70,
             "latency_seconds": 0.4, "rtf": 0.2},
        ]
        got = bench.aggregate(rows)
        self.assertEqual(got["utterances"], 2)
        self.assertAlmostEqual(got["WER"], 5 / 30)
        self.assertAlmostEqual(got["CER"], 12 / 100)
        self.assertAlmostEqual(got["mean_latency_seconds"], 0.3)
        self.assertAlmostEqual(got["mean_RTF"], 0.15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
