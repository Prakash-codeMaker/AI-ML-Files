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

def _ci95(values):
    q=np.percentile(np.asarray(values,dtype=np.float64),[2.5,97.5])
    return [float(q[0]),float(q[1])]

def _group_arrays(rows):
    return {
      "we":np.asarray([r["word_edits"] for r in rows],dtype=np.float64),
      "rw":np.asarray([r["reference_words"] for r in rows],dtype=np.float64),
      "ce":np.asarray([r["char_edits"] for r in rows],dtype=np.float64),
      "rc":np.asarray([r["reference_chars"] for r in rows],dtype=np.float64),
    }

def _bootstrap_group(rows,seed,n_boot=2000):
    a=_group_arrays(rows); n=len(rows); rng=np.random.default_rng(seed)
    wer=np.empty(n_boot); cer=np.empty(n_boot)
    for b in range(n_boot):
        ix=rng.integers(0,n,size=n)
        wer[b]=100*a["we"][ix].sum()/max(a["rw"][ix].sum(),1)
        cer[b]=100*a["ce"][ix].sum()/max(a["rc"][ix].sum(),1)
    return {"WER":_ci95(wer),"CER":_ci95(cer)}

def _bootstrap_stratified(rows,seed,n_boot=2000):
    groups={lang:_group_arrays([r for r in rows if r["language"]==lang])
            for lang in sorted({r["language"] for r in rows})}
    rng=np.random.default_rng(seed)
    vals={k:np.empty(n_boot) for k in
          ("micro_WER","micro_CER","macro_WER","macro_CER")}
    for b in range(n_boot):
        sum_we=sum_rw=sum_ce=sum_rc=0.0
        lang_wer=[]; lang_cer=[]
        for a in groups.values():
            n=len(a["we"]); ix=rng.integers(0,n,size=n)
            we=float(a["we"][ix].sum()); rw=float(a["rw"][ix].sum())
            ce=float(a["ce"][ix].sum()); rc=float(a["rc"][ix].sum())
            sum_we+=we; sum_rw+=rw; sum_ce+=ce; sum_rc+=rc
            lang_wer.append(100*we/max(rw,1)); lang_cer.append(100*ce/max(rc,1))
        vals["micro_WER"][b]=100*sum_we/max(sum_rw,1)
        vals["micro_CER"][b]=100*sum_ce/max(sum_rc,1)
        vals["macro_WER"][b]=statistics.mean(lang_wer)
        vals["macro_CER"][b]=statistics.mean(lang_cer)
    return {k:_ci95(v) for k,v in vals.items()}

def paired_model_delta(pravega_rows,sravaani_rows,seed=20261228,n_boot=5000):
    pmap={(r["language"],r["sample_id"]):r for r in pravega_rows}
    smap={(r["language"],r["sample_id"]):r for r in sravaani_rows}
    keys=sorted(set(pmap)&set(smap))
    if not keys: raise RuntimeError("No matched clips for paired model comparison")
    pairs=[]
    for key in keys:
        p,s=pmap[key],smap[key]
        if p["audio_sha256"]!=s["audio_sha256"] or p["reference"]!=s["reference"]:
            raise RuntimeError(f"Audio/reference mismatch for paired clip {key}")
        pairs.append((p,s))
    languages=sorted({p["language"] for p,s in pairs})
    grouped={}
    for lang in languages:
        g=[(p,s) for p,s in pairs if p["language"]==lang]
        grouped[lang]={
          "p_we":np.asarray([p["word_edits"] for p,s in g],dtype=np.float64),
          "s_we":np.asarray([s["word_edits"] for p,s in g],dtype=np.float64),
          "rw":np.asarray([p["reference_words"] for p,s in g],dtype=np.float64),
          "p_ce":np.asarray([p["char_edits"] for p,s in g],dtype=np.float64),
          "s_ce":np.asarray([s["char_edits"] for p,s in g],dtype=np.float64),
          "rc":np.asarray([p["reference_chars"] for p,s in g],dtype=np.float64),
        }
    def point_delta():
        sum_pwe=sum_swe=sum_rw=sum_pce=sum_sce=sum_rc=0.0
        macro_w=[]; macro_c=[]
        for a in grouped.values():
            pwe=a["p_we"].sum(); swe=a["s_we"].sum(); rw=a["rw"].sum()
            pce=a["p_ce"].sum(); sce=a["s_ce"].sum(); rc=a["rc"].sum()
            sum_pwe+=pwe; sum_swe+=swe; sum_rw+=rw
            sum_pce+=pce; sum_sce+=sce; sum_rc+=rc
            macro_w.append(100*(swe-pwe)/max(rw,1))
            macro_c.append(100*(sce-pce)/max(rc,1))
        return {
          "micro_WER_pp":100*(sum_swe-sum_pwe)/max(sum_rw,1),
          "micro_CER_pp":100*(sum_sce-sum_pce)/max(sum_rc,1),
          "macro_WER_pp":statistics.mean(macro_w),
          "macro_CER_pp":statistics.mean(macro_c),
        }
    point=point_delta()
    rng=np.random.default_rng(seed)
    draws={k:np.empty(n_boot) for k in point}
    for b in range(n_boot):
        sum_pwe=sum_swe=sum_rw=sum_pce=sum_sce=sum_rc=0.0
        macro_w=[]; macro_c=[]
        for a in grouped.values():
            n=len(a["rw"]); ix=rng.integers(0,n,size=n)
            pwe=float(a["p_we"][ix].sum()); swe=float(a["s_we"][ix].sum())
            rw=float(a["rw"][ix].sum()); pce=float(a["p_ce"][ix].sum())
            sce=float(a["s_ce"][ix].sum()); rc=float(a["rc"][ix].sum())
            sum_pwe+=pwe; sum_swe+=swe; sum_rw+=rw
            sum_pce+=pce; sum_sce+=sce; sum_rc+=rc
            macro_w.append(100*(swe-pwe)/max(rw,1))
            macro_c.append(100*(sce-pce)/max(rc,1))
        draws["micro_WER_pp"][b]=100*(sum_swe-sum_pwe)/max(sum_rw,1)
        draws["micro_CER_pp"][b]=100*(sum_sce-sum_pce)/max(sum_rc,1)
        draws["macro_WER_pp"][b]=statistics.mean(macro_w)
        draws["macro_CER_pp"][b]=statistics.mean(macro_c)
    intervals={k:_ci95(v) for k,v in draws.items()}
    return {
      "clips":len(pairs),"languages":languages,
      "delta_definition":"SraVaani INT8 minus Pravega; negative favours SraVaani",
      "point_estimate":point,
      "bootstrap_95_ci":intervals,
      "bootstrap_method":"5,000 paired clip-bootstrap replicates, stratified within language; not speaker-bootstrap",
      "ci_excludes_zero":{k:bool(v[0]>0 or v[1]<0) for k,v in intervals.items()}
    }

def summarize(rows,seed=20261228):
    by={}
    for i,lang in enumerate(sorted({r["language"] for r in rows})):
        g=[r for r in rows if r["language"]==lang]
        w=sum(x["reference_words"] for x in g); c=sum(x["reference_chars"] for x in g)
        point={"n":len(g),"WER":100*sum(x["word_edits"] for x in g)/max(1,w),
          "CER":100*sum(x["char_edits"] for x in g)/max(1,c),
          "median_latency_seconds":statistics.median(x["latency_seconds"] for x in g),
          "median_RTF":statistics.median(x["rtf"] for x in g)}
        point["bootstrap_95_ci"]=_bootstrap_group(g,seed+1009*i)
        by[lang]=point
    w=sum(r["reference_words"] for r in rows); c=sum(r["reference_chars"] for r in rows)
    return {"clips":len(rows),"micro_WER":100*sum(r["word_edits"] for r in rows)/max(w,1),
      "micro_CER":100*sum(r["char_edits"] for r in rows)/max(c,1),
      "macro_WER":statistics.mean(v["WER"] for v in by.values()),
      "macro_CER":statistics.mean(v["CER"] for v in by.values()),
      "median_latency_seconds":statistics.median(r["latency_seconds"] for r in rows),
      "median_RTF":statistics.median(r["rtf"] for r in rows),
      "bootstrap_95_ci_stratified_by_language":_bootstrap_stratified(rows,seed+50000),
      "by_language":by}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--samples-per-language",type=int,default=30)
    p.add_argument("--seed",type=int,default=20261228)
    args=p.parse_args()
    if not 1<=args.samples_per_language<=30:
        raise SystemExit("samples-per-language must be 1..30")
    random.seed(args.seed); np.random.seed(args.seed)
    OUT.mkdir(parents=True,exist_ok=True); CACHE.mkdir(parents=True,exist_ok=True)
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
    matched_langs=sorted(SRAVAANI_LANGS)
    pred_p_matched=[r for r in pred_p if r["language"] in SRAVAANI_LANGS]
    summary_all=summarize(pred_p,seed=args.seed)
    summary_p_matched=summarize(pred_p_matched,seed=args.seed+11)
    summary_s_matched=summarize(pred_s,seed=args.seed+23)
    paired=paired_model_delta(pred_p_matched,pred_s,seed=args.seed+37)
    metrics={
      "status":"completed","dataset":"google/fleurs","dataset_revision":FLEURS_REV,
      "split":"validation only","test_split_accessed":False,
      "samples_per_language":args.samples_per_language,"languages":list(LANGS),
      "pravega":{"repo":PRAVEGA,"revision":PRAVEGA_REV,"license":"CC-BY-4.0",
        "decoding":"greedy full-context CPU","load_seconds":pravega_load,
        "weights_sha256":pravega_hash,"clips":len(pred_p)},
      "sravaani_int8":{"repo":SRAVAANI,"revision":SRAVAANI_REV,
        "license":"MIT (publisher-declared third-party conversion)",
        "supported_languages":sorted(SRAVAANI_LANGS),"decoding":"greedy CPU",
        "load_seconds":sravaani_load,"asset_sha256":EXPECTED,"clips":len(pred_s)},
      "metrics":{
        "Pravega_all_12_languages":summary_all,
        "matched_8_language_comparison":{
          "languages":matched_langs,
          "Pravega":summary_p_matched,
          "SraVaani_INT8":summary_s_matched,
          "paired_delta_SraVaani_minus_Pravega":paired
        }
      },
      "notes":[
        "Development validation run; not a final leaderboard or superiority claim.",
        "Confidence intervals are clip-bootstrap intervals, stratified within language; FLEURS rows do not provide speaker IDs.",
        "The paired comparison uses exactly the same audio hashes and references on the eight languages supported by both models.",
        "Pravega is language-conditioned; SraVaani performs automatic language recognition.",
        "Only the validation split was read. FLEURS test remains sealed.",
        "WER/CER use Unicode NFC, case-folding and punctuation removal; CER uses grapheme clusters where regex is available."
      ]
    }
    (OUT/"metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    with (OUT/"metrics.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["model","language","clips","WER_percent","WER_CI95_low","WER_CI95_high",
                    "CER_percent","CER_CI95_low","CER_CI95_high","median_latency_seconds","median_RTF"])
        tables=[
          ("Pravega_all_12_languages",summary_all),
          ("Pravega_matched_8_languages",summary_p_matched),
          ("SraVaani_INT8_matched_8_languages",summary_s_matched)
        ]
        for model,report in tables:
            for lang,v in report["by_language"].items():
                w.writerow([model,lang,v["n"],v["WER"],*v["bootstrap_95_ci"]["WER"],
                            v["CER"],*v["bootstrap_95_ci"]["CER"],
                            v["median_latency_seconds"],v["median_RTF"]])
    lines=[
      "# SOVEREIGN real-speech CPU benchmark",
      "",
      f"Dataset: Google FLEURS validation, pinned revision {FLEURS_REV}. Test split accessed: **No**.",
      f"Sample size: {args.samples_per_language} clips per language.",
      "",
      "## Pravega on all 12 languages",
      "",
      "| Model | Clips | Macro WER | Macro CER | Micro WER | Micro CER |",
      "|---|---:|---:|---:|---:|---:|",
      f"| Pravega | {summary_all['clips']} | {summary_all['macro_WER']:.2f}% | {summary_all['macro_CER']:.2f}% | {summary_all['micro_WER']:.2f}% | {summary_all['micro_CER']:.2f}% |",
      "",
      "## Matched comparison on the eight shared languages",
      "",
      "| Model | Clips | Macro WER | Macro CER | Micro WER | Micro CER | Median latency | Median RTF |",
      "|---|---:|---:|---:|---:|---:|---:|---:|",
      f"| Pravega | {summary_p_matched['clips']} | {summary_p_matched['macro_WER']:.2f}% | {summary_p_matched['macro_CER']:.2f}% | {summary_p_matched['micro_WER']:.2f}% | {summary_p_matched['micro_CER']:.2f}% | {summary_p_matched['median_latency_seconds']:.3f}s | {summary_p_matched['median_RTF']:.4f} |",
      f"| SraVaani INT8 | {summary_s_matched['clips']} | {summary_s_matched['macro_WER']:.2f}% | {summary_s_matched['macro_CER']:.2f}% | {summary_s_matched['micro_WER']:.2f}% | {summary_s_matched['micro_CER']:.2f}% | {summary_s_matched['median_latency_seconds']:.3f}s | {summary_s_matched['median_RTF']:.4f} |",
      "",
      "## Paired clip-bootstrap deltas",
      "",
      "Delta is SraVaani minus Pravega; negative favours SraVaani. Intervals resample clips within each language, not speakers.",
      "",
      "| Metric | Delta (percentage points) | 95% CI |",
      "|---|---:|---:|",
    ]
    delta=paired["point_estimate"]; ci=paired["bootstrap_95_ci"]
    for key,label in [("micro_WER_pp","Micro WER"),("macro_WER_pp","Macro WER"),("micro_CER_pp","Micro CER"),("macro_CER_pp","Macro CER")]:
        lines.append(f"| {label} | {delta[key]:.2f} | [{ci[key][0]:.2f}, {ci[key][1]:.2f}] |")
    lines += [
      "",
      "## Per-language scores",
      "",
      "| Language | Pravega WER | SraVaani WER | Pravega CER | SraVaani CER |",
      "|---|---:|---:|---:|---:|",
    ]
    for lang in matched_langs:
        p=summary_p_matched["by_language"][lang]; s=summary_s_matched["by_language"][lang]
        lines.append(f"| {lang} | {p['WER']:.2f}% | {s['WER']:.2f}% | {p['CER']:.2f}% | {s['CER']:.2f}% |")
    lines += [
      "",
      "This remains a validation-set development benchmark, not a final leaderboard or a claim of superiority over Sarvam or Gemini.",
      "The two model systems differ in language-conditioning behavior and declared language coverage. FLEURS test remains sealed.",
      "See metrics.json, metrics.csv, and predictions.jsonl for full per-clip provenance and outputs.",
      ""
    ]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"[done] generated {len(pred_p)} Pravega and {len(pred_s)} SraVaani predictions",flush=True)

if __name__=="__main__": main()
