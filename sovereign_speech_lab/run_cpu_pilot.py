#!/usr/bin/env python3
"""Matched real-speech CPU pilot: FLEURS validation, Pravega v1 and SraVaani INT8."""
from __future__ import annotations
import argparse, csv, hashlib, io, json, os, random, re, statistics, sys, time, unicodedata
from pathlib import Path
from typing import Any
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset
from huggingface_hub import snapshot_download
import torch

FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
PRAVEGA = "dheeyantra/pravega-streaming-asr-v1"
PRAVEGA_REV = "5c3ef886ca037b9b5d0df62348796ce2dcdca69c"
SRAVAANI = "blackorbs/sravaani-1.5-sherpa-onnx"
SRAVAANI_REV = "be1c9942037af4589e4355af90bb525ac609e483"
LANGS = {
    "Assamese": ("as_in","as"), "Bengali": ("bn_in","bn"),
    "Gujarati": ("gu_in","gu"), "Hindi": ("hi_in","hi"),
    "Kannada": ("kn_in","kn"), "Malayalam": ("ml_in","ml"),
    "Marathi": ("mr_in","mr"), "Odia": ("or_in","or"),
    "Punjabi": ("pa_in","pa"), "Tamil": ("ta_in","ta"),
    "Telugu": ("te_in","te"), "Urdu": ("ur_pk","ur"),
}
SRAVAANI_LANGS = {"Bengali","Hindi","Kannada","Malayalam","Marathi","Punjabi","Tamil","Telugu"}
ROOT = Path(__file__).resolve().parents[1]
CACHE, OUT = ROOT / ".model-cache", ROOT / "reports"
EXPECTED = {
 "encoder.int8.onnx":"84ab83dda5fc5ac999635ce9655df38df524b65bd30e594de03e34123943ff6f",
 "decoder.int8.onnx":"bef88379ff35cc7c886a71c412b10fe8308e86602711cf6c24381b6727015e3e",
 "joiner.int8.onnx":"9ca7d313aff1c9e6c35b441ee71e0ecd9d8ca5b204c7dc5f25cb959de111c63f",
 "tokens.txt":"c7ec5663275afc974ef21cc412c46e6210befdb42b2a5b54df9fd895451be1a6",
}

def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def norm(s: str) -> str:
    s=unicodedata.normalize("NFC",str(s or "")).casefold()
    s="".join(" " if unicodedata.category(c).startswith("P") else c for c in s)
    return re.sub(r"\s+"," ",s).strip()

def distance(a,b):
    if len(a)<len(b): a,b=b,a
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1): cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return prev[-1]

def error_counts(ref,hyp):
    r,h=norm(ref),norm(hyp)
    try:
        import regex
        rc,hc=regex.findall(r"\X",r),regex.findall(r"\X",h)
    except Exception: rc,hc=list(r),list(h)
    rw,hw=r.split(),h.split()
    return {"word_edits":distance(rw,hw),"reference_words":len(rw),
            "char_edits":distance(rc,hc),"reference_chars":len(rc)}

def load_fleurs(n):
    rows=[]
    for name,(config,code) in LANGS.items():
        print(f"[data] loading {name}/{config} validation",flush=True)
        ds=load_dataset("google/fleurs",name=config,split="validation",revision=FLEURS_REV,streaming=True)
        try:
            ds=ds.cast_column("audio",Audio(sampling_rate=16000,decode=False))
        except Exception: pass
        count=0
        for idx,row in enumerate(ds):
            a=row["audio"]
            if not isinstance(a,dict):
                raise RuntimeError(f"Unexpected audio payload for {name} row {idx}: {type(a)}")
            if a.get("array") is not None:
                audio=np.asarray(a["array"],dtype=np.float32)
                sr=int(a.get("sampling_rate",16000))
            elif a.get("bytes") is not None:
                audio,sr=sf.read(io.BytesIO(a["bytes"]),dtype="float32",always_2d=False)
            elif a.get("path"):
                audio,sr=sf.read(a["path"],dtype="float32",always_2d=False)
            else:
                raise RuntimeError(f"Audio bytes/path missing for {name} row {idx}: keys={list(a)}")
            if audio.ndim==2: audio=audio.mean(axis=1)
            if sr!=16000: raise RuntimeError(f"Expected 16kHz, got {sr} for {name}")
            ref=row.get("transcription") or row.get("raw_transcription") or ""
            if not ref: continue
            audio=np.ascontiguousarray(audio.reshape(-1),dtype=np.float32)
            rows.append({"language":name,"code":code,"config":config,"sample_id":str(row.get("id",idx)),
                         "audio_sha256":hashlib.sha256(audio.tobytes()).hexdigest(),
                         "audio":audio,"reference":str(ref),"duration":len(audio)/16000})
            count+=1
            if count>=n: break
        if count<n: raise RuntimeError(f"Only {count}/{n} clips loaded for {name}")
        print(f"[data] {name}: {count} clips",flush=True)
    return rows

def load_pravega():
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS","4")))
    d=Path(snapshot_download(repo_id=PRAVEGA,revision=PRAVEGA_REV,local_dir=str(CACHE/"pravega"),
        allow_patterns=["config.json","model.safetensors","bpe.model","tokens.txt","pravega_asr/**"]))
    sys.path.insert(0,str(d))
    from pravega_asr import Recognizer
    t=time.perf_counter(); model=Recognizer(str(d),device="cpu",decoding="greedy")
    return model,time.perf_counter()-t,sha(d/"model.safetensors")

def load_sravaani():
    import sherpa_onnx
    d=Path(snapshot_download(repo_id=SRAVAANI,revision=SRAVAANI_REV,local_dir=str(CACHE/"sravaani"),
        allow_patterns=list(EXPECTED)))
    for name,digest in EXPECTED.items():
        actual=sha(d/name)
        if actual!=digest: raise RuntimeError(f"SHA-256 mismatch for {name}: {actual}")
    t=time.perf_counter()
    model=sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(d/"encoder.int8.onnx"),decoder=str(d/"decoder.int8.onnx"),
        joiner=str(d/"joiner.int8.onnx"),tokens=str(d/"tokens.txt"),
        num_threads=int(os.getenv("OMP_NUM_THREADS","4")),sample_rate=16000,
        feature_dim=128,decoding_method="greedy_search",provider="cpu",model_type="nemo_transducer")
    return model,time.perf_counter()-t

def run_pravega(model,rows):
    out=[]
    for i,r in enumerate(rows,1):
        t=time.perf_counter()
        hyp=model.transcribe(r["audio"],r["code"],mode="full",decoding="greedy")
        elapsed=time.perf_counter()-t
        out.append({k:v for k,v in r.items() if k!="audio"}|{"model":"Pravega-v1-greedy-full-context",
          "hypothesis":str(hyp),"latency_seconds":elapsed,"rtf":elapsed/max(r["duration"],1e-9)}|error_counts(r["reference"],str(hyp)))
        if i%12==0 or i==len(rows): print(f"[Pravega] {i}/{len(rows)}",flush=True)
    return out

def run_sravaani(model,rows):
    out=[]; subset=[r for r in rows if r["language"] in SRAVAANI_LANGS]
    for i,r in enumerate(subset,1):
        t=time.perf_counter(); stream=model.create_stream()
        stream.accept_waveform(16000,r["audio"]); model.decode_stream(stream)
        hyp=stream.result.text; elapsed=time.perf_counter()-t
        out.append({k:v for k,v in r.items() if k!="audio"}|{"model":"SraVaani-1.5-INT8-sherpa-onnx",
          "hypothesis":str(hyp),"latency_seconds":elapsed,"rtf":elapsed/max(r["duration"],1e-9)}|error_counts(r["reference"],str(hyp)))
        if i%12==0 or i==len(subset): print(f"[SraVaani INT8] {i}/{len(subset)}",flush=True)
    return out

def summarize(rows):
    by={}
    for lang in sorted({r["language"] for r in rows}):
        g=[r for r in rows if r["language"]==lang]
        w=sum(x["reference_words"] for x in g); c=sum(x["reference_chars"] for x in g)
        by[lang]={"n":len(g),"WER":100*sum(x["word_edits"] for x in g)/max(1,w),
          "CER":100*sum(x["char_edits"] for x in g)/max(1,c),
          "median_latency_seconds":statistics.median(x["latency_seconds"] for x in g),
          "median_RTF":statistics.median(x["rtf"] for x in g)}
    w=sum(r["reference_words"] for r in rows); c=sum(r["reference_chars"] for r in rows)
    return {"clips":len(rows),"micro_WER":100*sum(r["word_edits"] for r in rows)/max(w,1),
      "micro_CER":100*sum(r["char_edits"] for r in rows)/max(c,1),
      "macro_WER":statistics.mean(v["WER"] for v in by.values()),
      "macro_CER":statistics.mean(v["CER"] for v in by.values()),"by_language":by}

def main():
    p=argparse.ArgumentParser(); p.add_argument("--samples-per-language",type=int,default=3); p.add_argument("--seed",type=int,default=20261228)
    args=p.parse_args()
    if not 1<=args.samples_per_language<=30: raise SystemExit("samples-per-language must be 1..30")
    random.seed(args.seed); np.random.seed(args.seed); OUT.mkdir(parents=True,exist_ok=True); CACHE.mkdir(parents=True,exist_ok=True)
    rows=load_fleurs(args.samples_per_language)
    print(f"[model] loading Pravega ({PRAVEGA}@{PRAVEGA_REV})",flush=True)
    pravega,pravega_load,pravega_hash=load_pravega()
    pred_p=run_pravega(pravega,rows); del pravega
    print(f"[model] Pravega loaded in {pravega_load:.1f}s; weights SHA256={pravega_hash}",flush=True)
    print(f"[model] loading SraVaani INT8 ({SRAVAANI}@{SRAVAANI_REV})",flush=True)
    sravaani,sravaani_load=load_sravaani()
    pred_s=run_sravaani(sravaani,rows); del sravaani
    allpred=pred_p+pred_s
    with (OUT/"predictions.jsonl").open("w",encoding="utf-8") as f:
        for r in allpred: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    metrics={"status":"completed","dataset":"google/fleurs","dataset_revision":FLEURS_REV,"split":"validation only",
      "test_split_accessed":False,"samples_per_language":args.samples_per_language,"languages":list(LANGS),
      "pravega":{"repo":PRAVEGA,"revision":PRAVEGA_REV,"license":"CC-BY-4.0","load_seconds":pravega_load,"weights_sha256":pravega_hash},
      "sravaani_int8":{"repo":SRAVAANI,"revision":SRAVAANI_REV,"license":"MIT (publisher-declared third-party conversion)",
        "supported_languages":sorted(SRAVAANI_LANGS),"load_seconds":sravaani_load,"asset_sha256":EXPECTED},
      "metrics":{"Pravega":summarize(pred_p),"SraVaani_INT8":summarize(pred_s)},
      "notes":["Small validation pilot; not a final leaderboard or superiority claim.",
       "Confidence intervals are not computed in this first smoke run; FLEURS rows do not provide speaker IDs.",
       "Pravega is language-conditioned; SraVaani performs automatic language recognition.",
       "Only the validation split was read. Keep FLEURS test sealed until the protocol is frozen.",
       "WER/CER use Unicode NFC, case-folding and punctuation removal; CER uses grapheme clusters where regex is available."]}
    (OUT/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    with (OUT/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["model","language","clips","WER_percent","CER_percent","median_latency_seconds","median_RTF"])
        for model,report in metrics["metrics"].items():
            for lang,v in report["by_language"].items(): w.writerow([model,lang,v["n"],v["WER"],v["CER"],v["median_latency_seconds"],v["median_RTF"]])
    lines=["# SOVEREIGN real-speech CPU pilot","","Real speech: Google FLEURS validation (CC-BY-4.0). Test split accessed: **No**.","",
      "| Model | Clips | Macro WER | Macro CER | Micro WER | Micro CER |","|---|---:|---:|---:|---:|---:|"]
    for model,report in metrics["metrics"].items():
        lines.append(f"| {model} | {report['clips']} | {report['macro_WER']:.2f}% | {report['macro_CER']:.2f}% | {report['micro_WER']:.2f}% | {report['micro_CER']:.2f}% |")
    lines += ["","Small validation smoke run; no superiority claim. See metrics.csv and metrics.json for per-language values.",""]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"[done] generated {len(pred_p)} Pravega and {len(pred_s)} SraVaani predictions",flush=True)
if __name__=="__main__": main()
