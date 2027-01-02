import csv
import hashlib
import importlib.util
import tempfile
import unittest
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

evaluator = load_script("sra_vaani_15_fleurs_eval", "sra_vaani_15_fleurs_eval.py")
comparator = load_script("compare_sra_vaani_fleurs_200", "compare_sra_vaani_fleurs_200.py")


class SraVaaniFleursTests(unittest.TestCase):
    def _wav(self, path, marker):
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(int(marker).to_bytes(2, "little", signed=True) * 160)

    def test_validates_exact_four_language_manifest_and_audio_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for lang in ("as", "bn", "gu", "hi"):
                (root / "audio" / lang).mkdir(parents=True)
                for i in range(50):
                    sid = f"fleurs-{lang}-test-{1661+i:04d}"
                    rel = Path("audio") / lang / f"{sid}.wav"
                    wav = root / rel
                    self._wav(wav, i + (ord(lang[0]) % 30) + 1)
                    rows.append({
                        "sample_id": sid, "language": lang, "split": "test",
                        "speaker_id": "unknown", "reference": "test phrase",
                        "audio_path": rel.as_posix(),
                        "audio_sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
                        "source": "google/fleurs",
                        "dataset_version": evaluator.__dict__.get("DATASET_REVISION", "revision"),
                        "license": "CC-BY-4.0"
                    })
            manifest = root / "manifest.csv"
            with manifest.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            validated, seconds = evaluator.read_manifest(manifest, root)
            self.assertEqual(len(validated), 200)
            self.assertGreater(seconds, 0)
            self.assertEqual({r["language"] for r in validated}, {"as", "bn", "gu", "hi"})

    def test_rejects_audio_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "audio" / "as").mkdir(parents=True)
            rows = []
            for lang in ("as", "bn", "gu", "hi"):
                (root / "audio" / lang).mkdir(parents=True, exist_ok=True)
                for i in range(50):
                    sid=f"fleurs-{lang}-test-{i:04d}"
                    rel=Path("audio")/lang/f"{sid}.wav"
                    wav=root/rel
                    self._wav(wav, i+1)
                    digest=hashlib.sha256(wav.read_bytes()).hexdigest()
                    if lang=="as" and i==0: digest="0"*64
                    rows.append({"sample_id":sid,"language":lang,"split":"test","speaker_id":"unknown",
                                 "reference":"test phrase","audio_path":rel.as_posix(),"audio_sha256":digest,
                                 "source":"google/fleurs","dataset_version":"revision","license":"CC-BY-4.0"})
            manifest=root/"manifest.csv"
            with manifest.open("w",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
            with self.assertRaisesRegex(ValueError,"Audio hash mismatch"):
                evaluator.read_manifest(manifest,root)

    def test_paired_bootstrap_reports_negative_delta_when_candidate_better(self):
        rows=[]
        for lang in ("as","bn","gu","hi"):
            for _ in range(4):
                rows.append({
                    "language":lang,
                    "base":{"scorable":True,"reference_words":4,"word_edits":2,"wer":0.5,
                            "reference_graphemes":8,"char_edits":2,"cer":0.25},
                    "candidate":{"scorable":True,"reference_words":4,"word_edits":0,"wer":0.0,
                                 "reference_graphemes":8,"char_edits":0,"cer":0.0}
                })
        result=comparator.bootstrap_delta(rows,"base","candidate",resamples=1000,seed=9)
        self.assertLess(result["language_macro_wer"][1],0)
        self.assertLess(result["language_macro_cer"][1],0)


if __name__ == "__main__":
    unittest.main()
