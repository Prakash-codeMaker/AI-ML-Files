import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_sra_only_cascade import pair,select,paired_bootstrap,fit_oof

def record(model,h,lang="Hindi",speaker="s1",we=2,ce=3):
    return {"model":model,"audio_sha256":h*64,"language":lang,"speaker_id":speaker,
        "reference":"ref","reference_words":10,"reference_chars":20,
        "word_edits":we,"char_edits":ce,"duration":2.0,"latency_seconds":0.5}

class PairTests(unittest.TestCase):
    def test_exact_audio_pairing(self):
        rows=[record("SraVaani-1.5-INT8-sherpa-onnx","a"),
              record("Pravega-v1-beam-LM-full-context","a",we=1)]
        self.assertEqual(len(pair(rows)),1)
    def test_duplicate_and_reference_mismatch_rejected(self):
        a=record("SraVaani-1.5-INT8-sherpa-onnx","a")
        b=record("Pravega-v1-beam-LM-full-context","a")
        with self.assertRaises(ValueError): pair([a,a,b])
        b["reference"]="different"
        with self.assertRaises(ValueError): pair([a,b])
    def test_extra_fallback_languages_are_excluded_before_pairing(self):
        s=record("SraVaani-1.5-INT8-sherpa-onnx","a",lang="Hindi")
        p=record("Pravega-v1-beam-LM-full-context","a",lang="Hindi")
        extra=record("Pravega-v1-beam-LM-full-context","b",lang="Assamese")
        self.assertEqual(len(pair([s,p,extra])),1)

class CascadeTests(unittest.TestCase):
    def test_threshold_selects_fallback_only_above_threshold(self):
        pairs=[{"audio_sha256":"a"*64,"sra":record("sra","a"),"fallback":record("p","a",we=1)},
               {"audio_sha256":"b"*64,"sra":record("sra","b"),"fallback":record("p","b",we=1)}]
        chosen=select(pairs,[.2,.8],.5)
        self.assertFalse(chosen[0]["used_fallback"])
        self.assertTrue(chosen[1]["used_fallback"])
    def test_paired_delta_zero_when_cascade_equals_fallback(self):
        pairs=[{"audio_sha256":"a"*64,"sra":record("sra","a",we=4,ce=7),
                "fallback":record("p","a",we=1,ce=2)}]
        chosen=select(pairs,[.9],.5)
        result=paired_bootstrap(chosen,"fallback",30,9)
        self.assertEqual(result["point"]["micro_WER_pp"],0.0)
        self.assertEqual(result["point"]["micro_CER_pp"],0.0)

class OOFTests(unittest.TestCase):
    @unittest.skipUnless(__import__("importlib").util.find_spec("sklearn"),"requires scikit-learn")
    def test_speaker_grouped_folds_do_not_split_a_speaker(self):
        pairs=[]; index=0
        for lang in ("Hindi","Bengali","Tamil","Marathi"):
            for sp in range(12):
                target=sp%2
                for _ in range(2):
                    h=f"{index:064x}"
                    s=record("SraVaani-1.5-INT8-sherpa-onnx",h[0],lang,f"{lang}-{sp}",4,8)
                    p=record("Pravega-v1-beam-LM-full-context",h[0],lang,f"{lang}-{sp}",
                        1 if target else 6,2 if target else 12)
                    s["audio_sha256"]=h; p["audio_sha256"]=h
                    s.update({"confidence_token_count":20,"confidence_mean_logprob":-2.5+target,
                        "confidence_p10_logprob":-4+target,"confidence_std_logprob":.5,
                        "confidence_fraction_probability_below_0_2":.5-target*.4,
                        "audio_rms_db":-18,"audio_peak_db":-2,"audio_clipping_fraction":0,
                        "audio_near_silence_fraction":.01,"audio_active_frame_fraction":.7})
                    pairs.append({"audio_sha256":h,"sra":s,"fallback":p}); index+=1
        probabilities,meta=fit_oof(pairs,"WER",19)
        self.assertTrue(meta["speaker_grouped"])
        self.assertEqual(len(probabilities),len(pairs))
        seen={}
        for item,fold in zip(pairs,meta["fold_ids"]):
            speaker=item["sra"]["speaker_id"]
            if speaker in seen: self.assertEqual(seen[speaker],fold)
            else: seen[speaker]=fold
        self.assertTrue(all(0<=x<=1 for x in probabilities))

if __name__=="__main__": unittest.main()
