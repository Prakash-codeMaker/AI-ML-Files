#!/usr/bin/env python3
"""SraVaani-first confidence-only fallback analysis for paired DEV predictions."""
import argparse, json, math, random, statistics
from collections import defaultdict
from pathlib import Path

SRA = "SraVaani-1.5-INT8-sherpa-onnx"
FALLBACK = "Pravega-v1-beam-LM-full-context"
FEATURES = ("confidence_mean_logprob","confidence_p10_logprob","confidence_std_logprob",
 "confidence_fraction_probability_below_0_2","audio_rms_db","audio_peak_db",
 "audio_clipping_fraction","audio_near_silence_fraction","audio_active_frame_fraction")

def read_jsonl(path):
    out=[]
    with Path(path).open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if line.strip():
                try: out.append(json.loads(line))
                except Exception as e: raise ValueError(f"{path}:{n}: {e}") from e
    return out

def pair(rows, fallback_model=FALLBACK):
    maps={SRA:{},fallback_model:{}}
    for r in rows:
        if r.get("model") not in maps: continue
        h=r.get("audio_sha256")
        if not isinstance(h,str) or len(h)!=64: raise ValueError("Every prediction needs a 64-char audio_sha256")
        if h in maps[r["model"]]: raise ValueError(f"Duplicate audio hash: {h}")
        maps[r["model"]][h]=r
    s,p_all=maps[SRA],maps[fallback_model]
    if not s or not p_all: raise ValueError("Need predictions for both SraVaani and Pravega")
    # Pravega covers 12 languages, while this SraVaani INT8 conversion
    # declares only eight. Restrict the fallback set to SraVaani's supported
    # languages, then require exact one-to-one waveform matching in that domain.
    sra_languages={r.get("language") for r in s.values()}
    p={h:r for h,r in p_all.items() if r.get("language") in sra_languages}
    if set(s)!=set(p):
        raise ValueError(f"Shared-language outputs must pair exactly by waveform SHA-256: SraVaani-only={len(set(s)-set(p))}, fallback-only={len(set(p)-set(s))}")
    out=[]
    for h in sorted(s):
        a,b=s[h],p[h]
        for k in ("language","reference","reference_words","reference_chars"):
            if a.get(k)!=b.get(k): raise ValueError(f"Pair mismatch for {k} on {h}")
        for r in (a,b):
            for k in ("word_edits","char_edits","reference_words","reference_chars"):
                if not isinstance(r.get(k),(int,float)) or r[k]<0: raise ValueError(f"Missing/invalid {k} on {h}")
        if float(a.get("duration") or 0)<=0 or float(b.get("duration") or 0)<=0: raise ValueError("Invalid duration")
        out.append({"audio_sha256":h,"sra":a,"fallback":b})
    return out

def features(s,langs):
    dur=max(float(s.get("duration") or 0),1e-6)
    vals=[float(s[k]) if s.get(k) is not None else float("nan") for k in FEATURES]
    vals += [float(s.get("confidence_token_count") or 0)/dur, math.log(dur)]
    vals += [float(s["language"]==x) for x in langs]
    return vals

def ece(probs,labels,bins=10):
    total=len(probs); error=0.0
    for b in range(bins):
        lo,hi=b/bins,(b+1)/bins
        g=[(p,y) for p,y in zip(probs,labels) if lo<=p<hi or (b==bins-1 and p==1)]
        if g: error += len(g)/total*abs(sum(p for p,_ in g)/len(g)-sum(y for _,y in g)/len(g))
    return error

def fit_oof(pairs,objective,seed=20261229):
    import numpy as np
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold,StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    key="word_edits" if objective=="WER" else "char_edits"
    langs=sorted({x["sra"]["language"] for x in pairs})
    X=[]; y=[]; strata=[]
    for x in pairs:
        a,b=x["sra"],x["fallback"]; target=int(b[key]<a[key])
        y.append(target); strata.append(f"{a['language']}:{target}"); X.append(features(a,langs))
    if sum((x["sra"].get("confidence_token_count") or 0)>0 for x in pairs)<max(10,int(.8*len(pairs))):
        raise ValueError("Insufficient SraVaani token-confidence coverage")
    X=np.asarray(X,dtype=float); y=np.asarray(y,dtype=int)
    grouped=all(x["sra"].get("speaker_id") is not None for x in pairs)
    if grouped:
        groups=[str(x["sra"]["speaker_id"]) for x in pairs]; sg=defaultdict(set)
        for st,g in zip(strata,groups): sg[st].add(g)
        n=min(5,min((len(v) for v in sg.values()),default=0))
        if n<2: raise ValueError("Too few speakers per language/outcome class")
        splits=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(X,strata,groups))
        method=f"{n}-fold stratified speaker-group CV"
    else:
        c={v:strata.count(v) for v in set(strata)}; n=min(5,min(c.values(),default=0))
        if n<2: raise ValueError("Too few clips per language/outcome class")
        splits=list(StratifiedKFold(n_splits=n,shuffle=True,random_state=seed).split(X,strata))
        method=f"{n}-fold stratified clip CV (no speaker IDs)"
    pred=np.full(len(pairs),np.nan); fold=np.full(len(pairs),-1)
    for f,(tr,te) in enumerate(splits,1):
        if len(np.unique(y[tr]))<2: raise ValueError("A training fold has one class")
        model=make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),
            LogisticRegression(C=.25,max_iter=2000,class_weight="balanced",random_state=seed))
        model.fit(X[tr],y[tr]); pred[te]=model.predict_proba(X[te])[:,1]; fold[te]=f
    if not np.isfinite(pred).all(): raise RuntimeError("OOF predictions incomplete")
    pred=pred.tolist(); labels=y.tolist()
    return pred,{"folds":method,"speaker_grouped":grouped,"fold_ids":fold.tolist(),
        "brier":sum((a-b)**2 for a,b in zip(pred,labels))/len(labels),"ece_10_bins":ece(pred,labels),
        "features":list(FEATURES)+["confidence_tokens_per_second","log_duration_seconds"]+["language_"+x for x in langs],
        "target":"1 when Pravega has fewer objective-specific reference edits"}

def select(pairs,probs,threshold):
    return [{**x,"used_fallback":q>=threshold,"chosen":x["fallback"] if q>=threshold else x["sra"]}
        for x,q in zip(pairs,probs)]

def metric(items):
    groups=defaultdict(lambda:[0,0,0,0])
    for x in items:
        r=x["chosen"]; a=groups[r["language"]]
        a[0]+=r["word_edits"]; a[1]+=r["reference_words"]; a[2]+=r["char_edits"]; a[3]+=r["reference_chars"]
    return {"clips":len(items),"micro_WER":100*sum(v[0] for v in groups.values())/max(1,sum(v[1] for v in groups.values())),
        "micro_CER":100*sum(v[2] for v in groups.values())/max(1,sum(v[3] for v in groups.values())),
        "macro_WER":statistics.mean(100*v[0]/max(1,v[1]) for v in groups.values()),
        "macro_CER":statistics.mean(100*v[2]/max(1,v[3]) for v in groups.values())}

def paired_bootstrap(items,baseline,n=1000,seed=20261229):
    rng=random.Random(seed); grouped=defaultdict(lambda:defaultdict(list))
    speaker=all(x["sra"].get("speaker_id") is not None for x in items)
    for i,x in enumerate(items):
        group=str(x["sra"]["speaker_id"]) if speaker else x["audio_sha256"]
        grouped[x["sra"]["language"]][group].append(i)
    def score(indices):
        we=ce=rw=rc=0
        for i in indices:
            x=items[i]; a=x["chosen"]; b=x[baseline]
            we+=a["word_edits"]-b["word_edits"]; ce+=a["char_edits"]-b["char_edits"]
            rw+=x["sra"]["reference_words"]; rc+=x["sra"]["reference_chars"]
        return (100*we/max(1,rw),100*ce/max(1,rc))
    point=score(list(range(len(items)))); draws=[]
    for _ in range(n):
        idx=[]
        for lang in sorted(grouped):
            units=list(grouped[lang].values())
            for _ in units: idx.extend(rng.choice(units))
        draws.append(score(idx))
    pct=lambda xs,q: sorted(xs)[min(len(xs)-1,max(0,round((len(xs)-1)*q)))] if xs else None
    return {"delta_definition":"cascade minus baseline; negative favours cascade",
        "point":{"micro_WER_pp":point[0],"micro_CER_pp":point[1]},
        "ci95":{"micro_WER_pp":[pct([x[0] for x in draws],.025),pct([x[0] for x in draws],.975)],
                "micro_CER_pp":[pct([x[1] for x in draws],.025),pct([x[1] for x in draws],.975)]},
        "replicates":n,"method":"paired speaker-cluster bootstrap within language" if speaker else "paired clip bootstrap within language"}

def evaluate(pairs,probs,obj,thresholds,nboot,seed):
    out=[]
    for i,t in enumerate(thresholds):
        chosen=select(pairs,probs,t); latency=[]
        for x in chosen:
            latency.append(float(x["sra"]["latency_seconds"])+(float(x["fallback"]["latency_seconds"]) if x["used_fallback"] else 0))
        out.append({"threshold":t,"fallback_rate":sum(x["used_fallback"] for x in chosen)/len(chosen),
            "metrics":metric(chosen),"mean_sequential_latency_seconds":statistics.mean(latency),
            "paired_vs_always_SraVaani":paired_bootstrap(chosen,"sra",nboot,seed+i),
            "paired_vs_always_Pravega":paired_bootstrap(chosen,"fallback",nboot,seed+1000+i)})
    return {"objective":obj,"threshold_sweep":out}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions",required=True); ap.add_argument("--fallback-model",default=FALLBACK)
    ap.add_argument("--out",default="reports/sra_only_cascade.json")
    ap.add_argument("--thresholds",nargs="+",type=float,default=[.25,.35,.45,.55,.65,.75,.85])
    ap.add_argument("--bootstrap",type=int,default=1000); ap.add_argument("--seed",type=int,default=20261229)
    a=ap.parse_args()
    if not 0<=a.bootstrap<=20000 or any(not 0<=x<=1 for x in a.thresholds): raise SystemExit("Invalid bootstrap or threshold")
    pairs=pair(read_jsonl(a.predictions),a.fallback_model); report={"status":"completed","clips":len(pairs),"baselines":{},"objectives":{},
        "feature_policy":"SraVaani confidence/audio/duration/language only; no Pravega transcript/confidence/disagreement feature.",
        "cautions":["OOF threshold sweeps are DEV descriptions, not unbiased final estimates; lock thresholds on DEV and confirm once on untouched TEST.",
        "FLEURS is read speech; no spontaneous/noisy/code-switch guarantee follows.","Latency excludes model load and peak RAM. WER and CER are separate objectives."]}
    for name,key in (("always_SraVaani","sra"),("always_Pravega","fallback")):
        items=[{**x,"chosen":x[key]} for x in pairs]
        report["baselines"][name]=metric(items)
    for i,obj in enumerate(("WER","CER")):
        probs,meta=fit_oof(pairs,obj,a.seed+i)
        report["objectives"][obj]={"oof_model":meta,"evaluation":evaluate(pairs,probs,obj,sorted(set(a.thresholds)),a.bootstrap,a.seed+100+i)}
    output=Path(a.out); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    md=output.with_suffix(".md"); lines=["# SOVEREIGN selective cascade",f"Matched clips: {len(pairs)}","","| baseline | WER | CER |","|---|---:|---:|"]
    for k,v in report["baselines"].items(): lines.append(f"| {k} | {v['micro_WER']:.2f}% | {v['micro_CER']:.2f}% |")
    for obj,section in report["objectives"].items():
        lines += ["",f"## {obj}","", "| threshold | fallback | WER | CER | latency | delta WER vs Sra | delta WER vs Pravega |","|---:|---:|---:|---:|---:|---:|---:|"]
        for r in section["evaluation"]["threshold_sweep"]:
            lines.append(f"| {r['threshold']:.2f} | {r['fallback_rate']:.1%} | {r['metrics']['micro_WER']:.2f}% | {r['metrics']['micro_CER']:.2f}% | {r['mean_sequential_latency_seconds']:.3f}s | {r['paired_vs_always_SraVaani']['point']['micro_WER_pp']:+.2f} pp | {r['paired_vs_always_Pravega']['point']['micro_WER_pp']:+.2f} pp |")
    lines += ["","## Guardrails"]+[f"- {x}" for x in report["cautions"]]
    md.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps({"status":"completed","clips":len(pairs),"output":str(output)},indent=2))
if __name__=="__main__": main()
