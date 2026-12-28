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

def waveform_quality_features(audio):
    """Lightweight waveform diagnostics; deliberately not presented as SNR."""
    x=np.asarray(audio,dtype=np.float32).reshape(-1)
    if x.size==0:
        return {"audio_peak_db":None,"audio_rms_db":None,
                "audio_clipping_fraction":None,"audio_near_silence_fraction":None,
                "audio_active_frame_fraction":None,"audio_frame_rms_p10_db":None,
                "audio_frame_rms_p90_db":None}
    ax=np.abs(x)
    peak=float(ax.max()); rms=float(np.sqrt(np.mean(x*x)))
    frame_len,hop=400,160
    frame_rms=[]
    for start in range(0,len(x),hop):
        frame=x[start:start+frame_len]
        if frame.size: frame_rms.append(float(np.sqrt(np.mean(frame*frame))))
        if start+frame_len>=len(x): break
    fr=np.asarray(frame_rms,dtype=np.float64)
    p10=float(np.percentile(fr,10)); p90=float(np.percentile(fr,90))
    threshold=max(1e-4,p90*(10.0**(-35.0/20.0)))
    to_db=lambda v: float(20.0*np.log10(max(float(v),1e-8)))
    return {"audio_peak_db":to_db(peak),"audio_rms_db":to_db(rms),
      "audio_clipping_fraction":float(np.mean(ax>=0.999)),
      "audio_near_silence_fraction":float(np.mean(ax<1e-4)),
      "audio_active_frame_fraction":float(np.mean(fr>=threshold)),
      "audio_frame_rms_p10_db":to_db(p10),"audio_frame_rms_p90_db":to_db(p90)}

def token_confidence_features(log_probs):
    """Summarize Sherpa-ONNX per-emitted-token log probabilities."""
    try:
        lp=np.asarray(list(log_probs),dtype=np.float64)
        lp=lp[np.isfinite(lp)]
    except Exception:
        lp=np.asarray([],dtype=np.float64)
    if lp.size==0:
        return {"confidence_token_count":0,"confidence_mean_logprob":None,
          "confidence_median_logprob":None,"confidence_p10_logprob":None,
          "confidence_std_logprob":None,"confidence_mean_probability":None,
          "confidence_p10_probability":None,
          "confidence_fraction_probability_below_0_2":None}
    probs=np.exp(np.clip(lp,-50.0,0.0))
    return {"confidence_token_count":int(lp.size),
      "confidence_mean_logprob":float(np.mean(lp)),
      "confidence_median_logprob":float(np.median(lp)),
      "confidence_p10_logprob":float(np.percentile(lp,10)),
      "confidence_std_logprob":float(np.std(lp)),
      "confidence_mean_probability":float(np.mean(probs)),
      "confidence_p10_probability":float(np.percentile(probs,10)),
      "confidence_fraction_probability_below_0_2":float(np.mean(probs<0.2))}

def load_fleurs(n,seed=20261228):
    rows=[]
    population={}
    for name,(config,code) in LANGS.items():
        print(f"[data] loading {name}/{config} validation",flush=True)
        ds=load_dataset("google/fleurs",name=config,split="validation",revision=FLEURS_REV,streaming=True)
        try:
            ds=ds.cast_column("audio",Audio(sampling_rate=16000,decode=False))
        except Exception: pass
        seed_material=int(hashlib.sha256(config.encode("utf-8")).hexdigest()[:8],16)
        rng=random.Random(int(seed)+seed_material)
        reservoir=[]; eligible=0
        for idx,row in enumerate(ds):
            ref=row.get("transcription") or row.get("raw_transcription") or ""
            if not ref: continue
            candidate={
              "row_index":idx,"audio_payload":row.get("audio"),
              "reference":str(ref),"source_sample_id":str(row.get("id",idx)),
              "speaker_id":None if row.get("speaker_id") is None else str(row.get("speaker_id")),
              "gender":row.get("gender")
            }
            if len(reservoir)<n:
                reservoir.append(candidate)
            else:
                j=rng.randrange(eligible+1)
                if j<n: reservoir[j]=candidate
            eligible+=1
        if eligible<n: raise RuntimeError(f"Only {eligible}/{n} eligible clips loaded for {name}")
        population[name]=eligible
        print(f"[data] {name}: sampled {n} of {eligible} eligible validation clips by seeded reservoir sampling",flush=True)
        for item in sorted(reservoir,key=lambda x:x["row_index"]):
            a=item["audio_payload"]
            if not isinstance(a,dict):
                raise RuntimeError(f"Unexpected audio payload for {name} row {item['row_index']}: {type(a)}")
            if a.get("array") is not None:
                audio=np.asarray(a["array"],dtype=np.float32)
                sr=int(a.get("sampling_rate",16000))
            elif a.get("bytes") is not None:
                audio,sr=sf.read(io.BytesIO(a["bytes"]),dtype="float32",always_2d=False)
            elif a.get("path"):
                audio,sr=sf.read(a["path"],dtype="float32",always_2d=False)
            else:
                raise RuntimeError(f"Audio bytes/path missing for {name} row {item['row_index']}: keys={list(a)}")
            if audio.ndim==2: audio=audio.mean(axis=1)
            if sr!=16000: raise RuntimeError(f"Expected 16kHz, got {sr} for {name}")
            audio=np.ascontiguousarray(audio.reshape(-1),dtype=np.float32)
            rows.append({"language":name,"code":code,"config":config,
                         "sample_id":f"{config}:{item['row_index']}","source_sample_id":item["source_sample_id"],
                         "dataset_row_index":item["row_index"],"speaker_id":item["speaker_id"],
                         "gender":item["gender"],"sampling_population":eligible,
                         "audio_sha256":hashlib.sha256(audio.tobytes()).hexdigest(),
                         "audio":audio,"reference":item["reference"],"duration":len(audio)/16000})
    return rows

def load_pravega():
    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS","4")))
    lm_patterns=["lm/weights.json"]+[f"lm/{code}.*" for _,code in LANGS.values()]
    patterns=["config.json","model.safetensors","bpe.model","tokens.txt","pravega_asr/**"]+lm_patterns
    d=Path(snapshot_download(repo_id=PRAVEGA,revision=PRAVEGA_REV,local_dir=str(CACHE/"pravega"),
        allow_patterns=patterns))
    lm_hashes={}
    for _,code in LANGS.values():
        for filename in (f"{code}.npz",f"{code}.lodr.npz"):
            path=d/"lm"/filename
            if not path.is_file():
                raise RuntimeError(f"Missing pinned Pravega beam-LM asset: {path}")
            lm_hashes[f"lm/{filename}"]=sha(path)
    weights_path=d/"lm"/"weights.json"
    if not weights_path.is_file(): raise RuntimeError("Missing Pravega beam-LM fusion weights")
    lm_hashes["lm/weights.json"]=sha(weights_path)
    sys.path.insert(0,str(d))
    from pravega_asr import Recognizer
    t=time.perf_counter(); model=Recognizer(str(d),device="cpu",decoding="beam")
    return model,time.perf_counter()-t,sha(d/"model.safetensors"),lm_hashes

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

def run_pravega(model,rows,decoding="beam"):
    out=[]
    for i,r in enumerate(rows,1):
        t=time.perf_counter()
        hyp=model.transcribe(r["audio"],r["code"],mode="full",decoding=decoding)
        elapsed=time.perf_counter()-t
        out.append({k:v for k,v in r.items() if k!="audio"}|{"model":f"Pravega-v1-{decoding}-full-context",
          "hypothesis":str(hyp),"latency_seconds":elapsed,"rtf":elapsed/max(r["duration"],1e-9)}|
          waveform_quality_features(r["audio"])|error_counts(r["reference"],str(hyp)))
        if i%12==0 or i==len(rows): print(f"[Pravega {decoding}] {i}/{len(rows)}",flush=True)
    return out

def run_sravaani(model,rows):
    out=[]; subset=[r for r in rows if r["language"] in SRAVAANI_LANGS]
    for i,r in enumerate(subset,1):
        t=time.perf_counter(); stream=model.create_stream()
        stream.accept_waveform(16000,r["audio"]); model.decode_stream(stream)
        result=stream.result
        hyp=result.text; elapsed=time.perf_counter()-t
        confidence=token_confidence_features(getattr(result,"ys_log_probs",[]))
        out.append({k:v for k,v in r.items() if k!="audio"}|{"model":"SraVaani-1.5-INT8-sherpa-onnx",
          "hypothesis":str(hyp),"latency_seconds":elapsed,"rtf":elapsed/max(r["duration"],1e-9)}|
          waveform_quality_features(r["audio"])|confidence|error_counts(r["reference"],str(hyp)))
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

def _bootstrap_indices(rows,rng):
    """Resample speakers as clusters when speaker IDs are present; else clips."""
    speaker_ids=[r.get("speaker_id") for r in rows]
    if rows and all(v is not None for v in speaker_ids):
        groups={}
        for i,speaker in enumerate(speaker_ids):
            groups.setdefault(str(speaker),[]).append(i)
        if len(groups)>1:
            keys=list(groups)
            draws=rng.integers(0,len(keys),size=len(keys))
            return np.asarray([i for draw in draws for i in groups[keys[int(draw)]]],dtype=np.int64)
    return rng.integers(0,len(rows),size=len(rows))

def _bootstrap_group(rows,seed,n_boot=2000):
    a=_group_arrays(rows); n=len(rows); rng=np.random.default_rng(seed)
    wer=np.empty(n_boot); cer=np.empty(n_boot)
    for b in range(n_boot):
        ix=_bootstrap_indices(rows,rng)
        wer[b]=100*a["we"][ix].sum()/max(a["rw"][ix].sum(),1)
        cer[b]=100*a["ce"][ix].sum()/max(a["rc"][ix].sum(),1)
    return {"WER":_ci95(wer),"CER":_ci95(cer)}

def _bootstrap_stratified(rows,seed,n_boot=2000):
    lang_rows={lang:[r for r in rows if r["language"]==lang]
               for lang in sorted({r["language"] for r in rows})}
    groups={lang:_group_arrays(g) for lang,g in lang_rows.items()}
    rng=np.random.default_rng(seed)
    vals={k:np.empty(n_boot) for k in
          ("micro_WER","micro_CER","macro_WER","macro_CER")}
    for b in range(n_boot):
        sum_we=sum_rw=sum_ce=sum_rc=0.0
        lang_wer=[]; lang_cer=[]
        for lang,a in groups.items():
            ix=_bootstrap_indices(lang_rows[lang],rng)
            we=float(a["we"][ix].sum()); rw=float(a["rw"][ix].sum())
            ce=float(a["ce"][ix].sum()); rc=float(a["rc"][ix].sum())
            sum_we+=we; sum_rw+=rw; sum_ce+=ce; sum_rc+=rc
            lang_wer.append(100*we/max(rw,1)); lang_cer.append(100*ce/max(rc,1))
        vals["micro_WER"][b]=100*sum_we/max(sum_rw,1)
        vals["micro_CER"][b]=100*sum_ce/max(sum_rc,1)
        vals["macro_WER"][b]=statistics.mean(lang_wer)
        vals["macro_CER"][b]=statistics.mean(lang_cer)
    return {k:_ci95(v) for k,v in vals.items()}

def paired_model_delta(pravega_rows,sravaani_rows,seed=20261228,n_boot=5000,model_a="Pravega",model_b="SraVaani"):
    pmap={r["audio_sha256"]:r for r in pravega_rows}
    smap={r["audio_sha256"]:r for r in sravaani_rows}
    if len(pmap)!=len(pravega_rows) or len(smap)!=len(sravaani_rows):
        raise RuntimeError("Duplicate waveform SHA-256 found in one model's paired rows")
    if set(pmap)!=set(smap):
        raise RuntimeError(f"Paired audio hash sets differ: Pravega-only={len(set(pmap)-set(smap))}, SraVaani-only={len(set(smap)-set(pmap))}")
    keys=sorted(pmap)
    if not keys: raise RuntimeError("No matched clips for paired model comparison")
    pairs=[]
    for key in keys:
        p,s=pmap[key],smap[key]
        if p["language"]!=s["language"] or p["reference"]!=s["reference"]:
            raise RuntimeError(f"Language/reference mismatch for paired audio hash {key}")
        pairs.append((p,s))
    languages=sorted({p["language"] for p,s in pairs})
    grouped={}
    for lang in languages:
        g=[(p,s) for p,s in pairs if p["language"]==lang]
        grouped[lang]={
          "pairs":g,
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
            ix=_bootstrap_indices([p for p,s in a["pairs"]],rng)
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
      "delta_definition":f"{model_b} minus {model_a}; negative favours {model_b}",
      "point_estimate":point,
      "bootstrap_95_ci":intervals,
      "bootstrap_method":"5,000 paired bootstrap replicates, stratified within language; speaker-cluster resampling where speaker IDs are present, otherwise clip resampling",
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
      "bootstrap_unit":"speaker clusters where IDs are present; clips otherwise",
      "by_language":by}


def _rankdata_average(values):
    x=np.asarray(values,dtype=np.float64)
    order=np.argsort(x,kind="mergesort"); ranks=np.empty(len(x),dtype=np.float64); i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]: j+=1
        ranks[order[i:j]]=(i+j-1)/2.0+1.0; i=j
    return ranks

def confidence_quality_summary(rows):
    usable=[r for r in rows if r.get("confidence_mean_logprob") is not None]
    if not usable: return {"status":"unavailable","clips_with_token_scores":0}
    conf=np.asarray([r["confidence_mean_logprob"] for r in usable],dtype=np.float64)
    wer=np.asarray([r["word_edits"]/max(1,r["reference_words"]) for r in usable],dtype=np.float64)
    cer=np.asarray([r["char_edits"]/max(1,r["reference_chars"]) for r in usable],dtype=np.float64)
    rc=np.corrcoef(_rankdata_average(conf),_rankdata_average(wer))[0,1] if len(usable)>2 else float("nan")
    cc=np.corrcoef(_rankdata_average(conf),_rankdata_average(cer))[0,1] if len(usable)>2 else float("nan")
    order=np.argsort(conf); bins=[]
    for i,ix in enumerate(np.array_split(order,4),1):
        if len(ix)==0: continue
        g=[usable[int(j)] for j in ix]
        rw=sum(r["reference_words"] for r in g); rcnt=sum(r["reference_chars"] for r in g)
        bins.append({"confidence_quartile_low_to_high":i,"clips":len(g),
          "micro_WER":100*sum(r["word_edits"] for r in g)/max(1,rw),
          "micro_CER":100*sum(r["char_edits"] for r in g)/max(1,rcnt),
          "mean_log_probability":float(np.mean(conf[ix]))})
    return {"status":"complete","clips_with_token_scores":len(usable),
      "spearman_mean_logprob_vs_clip_WER":float(rc),
      "spearman_mean_logprob_vs_clip_CER":float(cc),
      "quartiles_low_to_high":bins,
      "caution":"Within-SraVaani diagnostic only; scores are not cross-model calibrated and correlation is not a routing result."}

def confidence_aware_router_oof(pravega_rows,sravaani_rows,seed=20261228,objective="WER"):
    """Five-fold out-of-fold selector; references are labels only, never features."""
    objective=objective.upper()
    if objective not in {"WER","CER"}:
        raise ValueError("objective must be WER or CER")
    error_key="word_edits" if objective=="WER" else "char_edits"
    reference_key="reference_words" if objective=="WER" else "reference_chars"
    try:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except Exception as e:
        return {"status":"skipped","reason":f"scikit-learn unavailable: {e}"},[]
    pmap={r["audio_sha256"]:r for r in pravega_rows}
    smap={r["audio_sha256"]:r for r in sravaani_rows}
    if len(pmap)!=len(pravega_rows) or len(smap)!=len(sravaani_rows) or set(pmap)!=set(smap):
        return {"status":"skipped","reason":"paired audio hashes are not one-to-one"},[]
    keys=sorted(pmap); pairs=[(pmap[k],smap[k]) for k in keys]
    scored=sum((s.get("confidence_token_count") or 0)>0 for p,s in pairs)
    if scored < max(10,int(0.8*len(pairs))):
        return {"status":"skipped","reason":f"token-level confidence present on only {scored}/{len(pairs)} clips; refusing to call an audio/disagreement-only model a confidence router"},[]
    languages=sorted({p["language"] for p,s in pairs})
    feature_names=["confidence_mean_logprob","confidence_p10_logprob",
      "confidence_std_logprob","confidence_fraction_probability_below_0_2",
      "confidence_tokens_per_second","hypothesis_disagreement_rate",
      "hypothesis_word_count_ratio","log_duration_seconds","audio_rms_db",
      "audio_peak_db","audio_clipping_fraction","audio_near_silence_fraction",
      "audio_active_frame_fraction"]+[f"language_{l}" for l in languages]
    X=[]; y=[]; strata=[]
    for p,s in pairs:
        sw=norm(s["hypothesis"]).split(); pw=norm(p["hypothesis"]).split()
        disagreement=distance(sw,pw)/max(1,len(sw),len(pw))
        ratio=min(len(sw),len(pw))/max(1,max(len(sw),len(pw)))
        duration=max(float(p["duration"]),1e-6)
        vals=[s.get("confidence_mean_logprob"),s.get("confidence_p10_logprob"),
          s.get("confidence_std_logprob"),s.get("confidence_fraction_probability_below_0_2"),
          (s.get("confidence_token_count") or 0)/duration,disagreement,ratio,
          float(np.log(duration)),s.get("audio_rms_db"),s.get("audio_peak_db"),
          s.get("audio_clipping_fraction"),s.get("audio_near_silence_fraction"),
          s.get("audio_active_frame_fraction")]
        X.append([np.nan if v is None else float(v) for v in vals]+
                 [1.0 if p["language"]==l else 0.0 for l in languages])
        target=1 if s[error_key]<p[error_key] else 0
        y.append(target); strata.append(f"{p['language']}:{target}")
    X=np.asarray(X,dtype=np.float64); y=np.asarray(y,dtype=np.int64)
    has_speaker_ids=all(p.get("speaker_id") is not None for p,s in pairs)
    if has_speaker_ids:
        speaker_groups=[str(p["speaker_id"]) for p,s in pairs]
        groups_per_stratum={}
        for st,group in zip(strata,speaker_groups):
            groups_per_stratum.setdefault(st,set()).add(group)
        n_splits=min(5,min(len(v) for v in groups_per_stratum.values())) if groups_per_stratum else 0
        if n_splits<2:
            return {"status":"skipped","reason":"too few distinct speakers in one or more language/outcome strata for speaker-grouped folds"},[]
        splitter=StratifiedGroupKFold(n_splits=n_splits,shuffle=True,random_state=seed)
        split_iter=splitter.split(X,strata,groups=speaker_groups)
        split_method=f"{n_splits}-fold stratified group CV with speakers held out between folds"
    else:
        counts={k:strata.count(k) for k in set(strata)}
        n_splits=min(5,min(counts.values())) if counts else 0
        if n_splits<2: return {"status":"skipped","reason":"insufficient examples in language/outcome strata"},[]
        splitter=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=seed)
        split_iter=splitter.split(X,strata)
        split_method=f"{n_splits}-fold stratified clip-level CV; speaker IDs unavailable in sampled rows"
    splits=list(split_iter)
    if any(len(np.unique(y[train_ix]))<2 for train_ix,test_ix in splits):
        return {"status":"skipped","reason":"a cross-validation training fold does not contain both model-winner classes"},[]
    oof_prob=np.full(len(pairs),np.nan); oof_global=np.full(len(pairs),-1,dtype=np.int64)
    oof_lang=np.full(len(pairs),-1,dtype=np.int64); fold_ids=np.full(len(pairs),-1,dtype=np.int64)
    coefficients=[]
    for fold,(train_ix,test_ix) in enumerate(splits,1):
        model=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),
          LogisticRegression(C=0.25,max_iter=2000,class_weight="balanced",random_state=seed))
        model.fit(X[train_ix],y[train_ix]); oof_prob[test_ix]=model.predict_proba(X[test_ix])[:,1]
        fold_ids[test_ix]=fold; coefficients.append(model.named_steps["logisticregression"].coef_[0])
        train_pairs=[pairs[int(i)] for i in train_ix]
        pw=sum(a[error_key] for a,b in train_pairs); sw=sum(b[error_key] for a,b in train_pairs)
        rw=sum(a[reference_key] for a,b in train_pairs)
        global_choice=1 if sw/max(1,rw)<pw/max(1,rw) else 0
        oof_global[test_ix]=global_choice
        per_lang={}
        for lang in languages:
            g=[(a,b) for a,b in train_pairs if a["language"]==lang]
            p_err=sum(a[error_key] for a,b in g)/max(1,sum(a[reference_key] for a,b in g))
            s_err=sum(b[error_key] for a,b in g)/max(1,sum(a[reference_key] for a,b in g))
            per_lang[lang]=1 if s_err<p_err else 0
        for i in test_ix: oof_lang[i]=per_lang[pairs[int(i)][0]["language"]]
    choices={"always_Pravega":np.zeros(len(pairs),dtype=np.int64),
      "always_SraVaani":np.ones(len(pairs),dtype=np.int64),
      "best_global_single_model_from_training_fold":oof_global,
      "best_per_language_single_model_from_training_fold":oof_lang,
      "confidence_aware_logistic_router":(oof_prob>=0.5).astype(np.int64),
      "oracle_best_of_two_not_deployable":y.copy()}
    results={}
    for name,flags in choices.items():
        selected=[pairs[i][1] if int(flags[i])==1 else pairs[i][0] for i in range(len(pairs))]
        rw=sum(a["reference_words"] for a,b in pairs); rc=sum(a["reference_chars"] for a,b in pairs)
        results[name]={"clips":len(selected),
          "micro_WER":100*sum(r["word_edits"] for r in selected)/max(1,rw),
          "micro_CER":100*sum(r["char_edits"] for r in selected)/max(1,rc),
          "selected_SraVaani_fraction":float(np.mean(flags))}
    non_ties=np.asarray([a[error_key]!=b[error_key] for a,b in pairs],dtype=bool)
    truth=np.asarray([b[error_key]<a[error_key] for a,b in pairs],dtype=bool)
    pred=choices["confidence_aware_logistic_router"].astype(bool)
    accuracy=float(np.mean(pred[non_ties]==truth[non_ties])) if non_ties.any() else None
    avg_coef=np.mean(np.asarray(coefficients),axis=0); order=np.argsort(np.abs(avg_coef))[::-1][:10]
    result={"status":"complete","objective":objective,"clips":len(pairs),"languages":languages,
      "method":split_method+f"; strata combine language and which recognizer had fewer {objective} errors",
      "target":f"1 when SraVaani has fewer {objective} errors on the clip; ties assigned to Pravega",
      "features":"SraVaani token log-probability summaries, transcript disagreement, output length ratio, duration, waveform descriptors, and language indicators; no reference-derived feature",
      "router_threshold":0.5,"out_of_fold_non_tie_selection_accuracy":accuracy,
      "strategies":results,
      "top_mean_absolute_standardized_coefficients":[{"feature":feature_names[int(i)],"mean_coefficient":float(avg_coef[i])} for i in order],
      "speaker_grouped":has_speaker_ids,
      "caution":"Exploratory cross-validation on FLEURS validation only. Small sample and no independent test confirmation; do not claim transfer to spontaneous speech. Oracle is not deployable."}
    oof=[]
    for i,(p,s) in enumerate(pairs):
        oof.append({"objective":objective,"language":p["language"],"sample_id":p["sample_id"],"audio_sha256":p["audio_sha256"],
          "fold":int(fold_ids[i]),"speaker_id":p.get("speaker_id"),
          "sra_confidence_mean_logprob":s.get("confidence_mean_logprob"),
          "router_probability_SraVaani_better":float(oof_prob[i]),
          "router_selected":"SraVaani" if pred[i] else "Pravega",
          "Pravega_objective_errors":p[error_key],"SraVaani_objective_errors":s[error_key]})
    return result,oof

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--samples-per-language",type=int,default=30)
    p.add_argument("--seed",type=int,default=20261228)
    args=p.parse_args()
    if not 1<=args.samples_per_language<=30:
        raise SystemExit("samples-per-language must be 1..30")
    random.seed(args.seed); np.random.seed(args.seed)
    OUT.mkdir(parents=True,exist_ok=True); CACHE.mkdir(parents=True,exist_ok=True)
    rows=load_fleurs(args.samples_per_language,args.seed)
    print(f"[model] loading Pravega ({PRAVEGA}@{PRAVEGA_REV})",flush=True)
    pravega,pravega_load,pravega_hash,pravega_lm_hashes=load_pravega()
    pred_p_greedy=run_pravega(pravega,rows,decoding="greedy")
    pred_p_beam=run_pravega(pravega,rows,decoding="beam")
    del pravega
    print(f"[model] Pravega greedy and beam+LM evaluated; weights SHA256={pravega_hash}",flush=True)
    print(f"[model] Verified {len(pravega_lm_hashes)} pinned beam-LM asset hashes",flush=True)
    print(f"[model] loading SraVaani INT8 ({SRAVAANI}@{SRAVAANI_REV})",flush=True)
    sravaani,sravaani_load=load_sravaani()
    pred_s=run_sravaani(sravaani,rows); del sravaani
    allpred=pred_p_greedy+pred_p_beam+pred_s
    with (OUT/"predictions.jsonl").open("w",encoding="utf-8") as f:
        for r in allpred: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    matched_langs=sorted(SRAVAANI_LANGS)
    pred_p_greedy_matched=[r for r in pred_p_greedy if r["language"] in SRAVAANI_LANGS]
    pred_p_beam_matched=[r for r in pred_p_beam if r["language"] in SRAVAANI_LANGS]
    summary_greedy_all=summarize(pred_p_greedy,seed=args.seed)
    summary_beam_all=summarize(pred_p_beam,seed=args.seed+5)
    summary_greedy_matched=summarize(pred_p_greedy_matched,seed=args.seed+11)
    summary_beam_matched=summarize(pred_p_beam_matched,seed=args.seed+17)
    summary_s_matched=summarize(pred_s,seed=args.seed+23)
    paired_greedy_s=paired_model_delta(pred_p_greedy_matched,pred_s,seed=args.seed+31,model_a="Pravega greedy",model_b="SraVaani INT8")
    paired_beam_s=paired_model_delta(pred_p_beam_matched,pred_s,seed=args.seed+37,model_a="Pravega beam+LM",model_b="SraVaani INT8")
    paired_greedy_beam=paired_model_delta(pred_p_greedy_matched,pred_p_beam_matched,seed=args.seed+43,model_a="Pravega greedy",model_b="Pravega beam+LM")
    confidence_diagnostics=confidence_quality_summary(pred_s)
    router_wer_result,router_wer_oof=confidence_aware_router_oof(pred_p_beam_matched,pred_s,seed=args.seed+53,objective="WER")
    router_cer_result,router_cer_oof=confidence_aware_router_oof(pred_p_beam_matched,pred_s,seed=args.seed+53,objective="CER")
    with (OUT/"router_oof_predictions_wer.jsonl").open("w",encoding="utf-8") as f:
        for row in router_wer_oof: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    with (OUT/"router_oof_predictions_cer.jsonl").open("w",encoding="utf-8") as f:
        for row in router_cer_oof: f.write(json.dumps(row,ensure_ascii=False)+"\n")
    metrics={
      "status":"completed","dataset":"google/fleurs","dataset_revision":FLEURS_REV,
      "split":"validation only","test_split_accessed":False,
      "samples_per_language":args.samples_per_language,"seed":args.seed,"languages":list(LANGS),
      "sampling":{"method":"seeded uniform reservoir sample over the entire validation split per language",
        "eligible_validation_rows_by_language":{lang:next(r["sampling_population"] for r in rows if r["language"]==lang) for lang in LANGS},
        "sampled_rows_with_speaker_id":sum(r.get("speaker_id") is not None for r in rows),
        "unique_speaker_ids_by_language":{lang:len({r["speaker_id"] for r in rows if r["language"]==lang and r.get("speaker_id") is not None}) for lang in LANGS}},
      "pravega":{"repo":PRAVEGA,"revision":PRAVEGA_REV,"license":"CC-BY-4.0",
        "decodings":["greedy full-context CPU","4-hypothesis beam search + per-language 5-gram LM + LODR, full-context CPU"],
        "load_seconds":pravega_load,"weights_sha256":pravega_hash,
        "beam_lm_asset_sha256":pravega_lm_hashes,"clips_per_decoding":len(pred_p_greedy)},
      "sravaani_int8":{"repo":SRAVAANI,"revision":SRAVAANI_REV,
        "license":"MIT (publisher-declared third-party conversion)",
        "supported_languages":sorted(SRAVAANI_LANGS),"decoding":"greedy CPU",
        "load_seconds":sravaani_load,"asset_sha256":EXPECTED,"clips":len(pred_s)},
      "metrics":{
        "Pravega_greedy_all_12_languages":summary_greedy_all,
        "Pravega_beam_LM_all_12_languages":summary_beam_all,
        "matched_8_language_comparison":{
          "languages":matched_langs,
          "Pravega_greedy":summary_greedy_matched,
          "Pravega_beam_LM":summary_beam_matched,
          "SraVaani_INT8":summary_s_matched,
          "paired_SraVaani_minus_Pravega_greedy":paired_greedy_s,
          "paired_SraVaani_minus_Pravega_beam_LM":paired_beam_s,
          "paired_Pravega_beam_LM_minus_greedy":paired_greedy_beam
        },
        "SraVaani_confidence_diagnostics":confidence_diagnostics,
        "confidence_aware_router_WER_out_of_fold":router_wer_result,
        "confidence_aware_router_CER_out_of_fold":router_cer_result
      },
      "notes":[
        "Development validation run; not a final leaderboard or superiority claim.",
        "Bootstrap intervals resample speaker clusters where the pinned dataset yields speaker IDs, otherwise clips; resampling is stratified within language.",
        "The sample is selected by seeded uniform reservoir sampling over each entire validation split, not by taking the first rows.",
        "All paired comparisons use exact shared-language recordings matched one-to-one by unique audio SHA-256 and identical references.",
        "Source dataset row IDs can be non-unique; source IDs are retained separately and sample IDs are made unique by config and row index.",
        "Speaker IDs and gender metadata are retained when exposed by the pinned FLEURS revision.",
        "SraVaani ys_log_probs are model-internal emitted-token log probabilities, not cross-model-calibrated confidence scores.",
        "The confidence-aware router is evaluated out-of-fold on validation only, with Pravega beam+LM as the competing baseline; it is exploratory and does not replace a sealed test evaluation.",
        "Pravega's model card states that its beam-LM fusion weights were tuned on validation; validation scores here are development evidence and must not be presented as an independent final estimate.",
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
          ("Pravega_greedy_all_12_languages",summary_greedy_all),
          ("Pravega_beam_LM_all_12_languages",summary_beam_all),
          ("Pravega_greedy_matched_8_languages",summary_greedy_matched),
          ("Pravega_beam_LM_matched_8_languages",summary_beam_matched),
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
      "## Pravega beam + language model on all 12 languages",
      "",
      "| Model | Clips | Macro WER | Macro CER | Micro WER | Micro CER |",
      "|---|---:|---:|---:|---:|---:|",
      f"| Pravega greedy | {summary_greedy_all['clips']} | {summary_greedy_all['macro_WER']:.2f}% | {summary_greedy_all['macro_CER']:.2f}% | {summary_greedy_all['micro_WER']:.2f}% | {summary_greedy_all['micro_CER']:.2f}% |",
      f"| Pravega beam+LM | {summary_beam_all['clips']} | {summary_beam_all['macro_WER']:.2f}% | {summary_beam_all['macro_CER']:.2f}% | {summary_beam_all['micro_WER']:.2f}% | {summary_beam_all['micro_CER']:.2f}% |",
      "",
      "## Matched comparison on the eight shared languages",
      "",
      "| Model | Clips | Macro WER | Macro CER | Micro WER | Micro CER | Median latency | Median RTF |",
      "|---|---:|---:|---:|---:|---:|---:|---:|",
      f"| Pravega greedy | {summary_greedy_matched['clips']} | {summary_greedy_matched['macro_WER']:.2f}% | {summary_greedy_matched['macro_CER']:.2f}% | {summary_greedy_matched['micro_WER']:.2f}% | {summary_greedy_matched['micro_CER']:.2f}% | {summary_greedy_matched['median_latency_seconds']:.3f}s | {summary_greedy_matched['median_RTF']:.4f} |",
      f"| Pravega beam+LM | {summary_beam_matched['clips']} | {summary_beam_matched['macro_WER']:.2f}% | {summary_beam_matched['macro_CER']:.2f}% | {summary_beam_matched['micro_WER']:.2f}% | {summary_beam_matched['micro_CER']:.2f}% | {summary_beam_matched['median_latency_seconds']:.3f}s | {summary_beam_matched['median_RTF']:.4f} |",
      f"| SraVaani INT8 | {summary_s_matched['clips']} | {summary_s_matched['macro_WER']:.2f}% | {summary_s_matched['macro_CER']:.2f}% | {summary_s_matched['micro_WER']:.2f}% | {summary_s_matched['micro_CER']:.2f}% | {summary_s_matched['median_latency_seconds']:.3f}s | {summary_s_matched['median_RTF']:.4f} |",
      "",
      "## Paired speaker-cluster bootstrap deltas (clip bootstrap fallback where speaker IDs are absent)",
      "",
      "Each comparison reports model B minus model A; negative favours model B. Intervals resample speaker clusters within language where speaker IDs are available, otherwise individual clips.",
      "",
      "| Metric | Delta (percentage points) | 95% CI |",
      "|---|---:|---:|",
    ]
    for title,comparison in [("SraVaani minus Pravega beam+LM",paired_beam_s),
                              ("Pravega beam+LM minus greedy",paired_greedy_beam)]:
        lines += ["",f"### {title}",""]
        delta= comparison["point_estimate"]; ci=comparison["bootstrap_95_ci"]
        lines += ["| Metric | Delta (percentage points) | 95% CI |","|---|---:|---:|"]
        for key,label in [("micro_WER_pp","Micro WER"),("macro_WER_pp","Macro WER"),("micro_CER_pp","Micro CER"),("macro_CER_pp","Macro CER")]:
            lines.append(f"| {label} | {delta[key]:.2f} | [{ci[key][0]:.2f}, {ci[key][1]:.2f}] |")
    lines += [
      "",
      "## Per-language scores",
      "",
      "| Language | Pravega greedy WER | Pravega beam+LM WER | SraVaani WER | Pravega beam+LM CER | Pravega greedy CER | SraVaani CER |",
      "|---|---:|---:|---:|---:|",
    ]
    for lang in matched_langs:
        p=summary_beam_matched["by_language"][lang]; g=summary_greedy_matched["by_language"][lang]; s=summary_s_matched["by_language"][lang]
        lines.append(f"| {lang} | {g['WER']:.2f}% | {p['WER']:.2f}% | {s['WER']:.2f}% | {p['CER']:.2f}% | {g['CER']:.2f}% | {s['CER']:.2f}% |")
    lines += ["","## SraVaani confidence diagnostics",""]
    lines.append(f"Token scores available on {confidence_diagnostics.get('clips_with_token_scores',0)} clips.")
    if confidence_diagnostics.get("status")=="complete":
        lines.append(f"Spearman correlation of mean token log-probability with clip WER: {confidence_diagnostics['spearman_mean_logprob_vs_clip_WER']:.3f} (diagnostic only).")
        lines += ["","| Confidence quartile (low to high) | Clips | WER | CER |","|---|---:|---:|---:|"]
        for q in confidence_diagnostics["quartiles_low_to_high"]:
            lines.append(f"| Q{q['confidence_quartile_low_to_high']} | {q['clips']} | {q['micro_WER']:.2f}% | {q['micro_CER']:.2f}% |")
    lines += ["","## Confidence-aware routing — objective-specific out-of-fold results",""]
    for title,router_result in [("WER-optimized",router_wer_result),("CER-optimized",router_cer_result)]:
        lines += ["",f"### {title}",""]
        if router_result.get("status")=="complete":
            lines += ["| Strategy | Micro WER | Micro CER |","|---|---:|---:|"]
            for name,result in router_result["strategies"].items():
                lines.append(f"| {name} | {result['micro_WER']:.2f}% | {result['micro_CER']:.2f}% |")
            lines.append("")
            lines.append(f"Non-tie selection accuracy for {router_result['objective']}: {router_result['out_of_fold_non_tie_selection_accuracy']:.3f}.")
            lines.append(f"Split method: {router_result['method']}.")
            lines.append(router_result["caution"])
        else:
            lines.append(f"Router skipped: {router_result.get('reason','no usable confidence features')}.")
    lines += [
      "",
      "This remains a validation-set development benchmark, not a final leaderboard or a claim of superiority over Sarvam or Gemini.",
      "Pravega's beam-LM weights were tuned on validation, so those results are development-only. FLEURS test remains sealed for a future frozen final evaluation.",
      "The two model systems differ in language-conditioning behavior and declared language coverage.",
      "See metrics.json, metrics.csv, predictions.jsonl, router_oof_predictions_wer.jsonl, and router_oof_predictions_cer.jsonl for full per-clip provenance and outputs.",
      ""
    ]
    (OUT/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print(f"[done] generated {len(pred_p_greedy)} Pravega greedy, {len(pred_p_beam)} Pravega beam+LM, and {len(pred_s)} SraVaani predictions",flush=True)

if __name__=="__main__": main()
