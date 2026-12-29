#!/usr/bin/env python3
"""Cross-fitted teacher-complementarity analysis for SOVEREIGN prediction JSONL."""
from __future__ import annotations
import argparse, json, random, re, statistics, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
try:
    import regex
except ImportError:
    regex = None

def norm(s):
    s = unicodedata.normalize("NFC", str(s or "")).casefold()
    s = "".join(" " if unicodedata.category(c).startswith("P") else c for c in s)
    return re.sub(r"\s+", " ", s).strip()

def graphemes(s):
    s = norm(s)
    if regex:
        return regex.findall(r"\X", s)
    out = []
    for c in s:
        if out and unicodedata.combining(c): out[-1] += c
        else: out.append(c)
    return out

def edit(a, b):
    if len(a) < len(b): a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (x != y)))
        prev = cur
    return prev[-1]

def score(ref, hyp):
    r, h = norm(ref), norm(hyp)
    rw, hw, rc, hc = r.split(), h.split(), graphemes(r), graphemes(h)
    return {"we": edit(rw, hw), "rw": len(rw), "ce": edit(rc, hc), "rc": len(rc)}

def align(a, b):
    n, m = len(a), len(b)
    d = [[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1): d[i][0] = i
    for j in range(m+1): d[0][j] = j
    for i in range(1,n+1):
        for j in range(1,m+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(a[i-1] != b[j-1]))
    i,j=n,m; out=[]
    while i or j:
        if i and j and d[i][j] == d[i-1][j-1] + (a[i-1] != b[j-1]):
            out.append((a[i-1],b[j-1])); i-=1; j-=1
        elif i and d[i][j] == d[i-1][j]+1:
            out.append((a[i-1],None)); i-=1
        else:
            out.append((None,b[j-1])); j-=1
    return list(reversed(out))

def progressive(seqs):
    if not seqs: return []
    cols = [[t] for t in seqs[0]]
    nrows = 1
    for seq in seqs[1:]:
        base = [Counter(t for t in c if t is not None).most_common(1)[0][0] for c in cols]
        pairs = align(base, seq); merged=[]; i=j=0
        for old,new in pairs:
            if old is None:
                merged.append([None]*nrows+[new]); j+=1
            else:
                merged.append(list(cols[i])+[new]); i+=1
                if new is not None: j+=1
        if i != len(cols) or j != len(seq): raise RuntimeError("alignment did not consume all tokens")
        cols, nrows = merged, nrows+1
    return cols

def rover(hyps, models, weights, unit):
    seqs = [(norm(h).split() if unit=="word" else graphemes(h)) for h in hyps]
    cols = progressive(seqs); out=[]; order={m:i for i,m in enumerate(models)}
    for col in cols:
        votes=defaultdict(float); priority={}
        gap=sum(weights[models[i]] for i,t in enumerate(col) if t is None)
        for i,t in enumerate(col):
            if t is not None:
                m=models[i]; votes[t]+=weights[m]
                priority[t]=max(priority.get(t,(-1,-999)),(weights[m],-order[m]))
        if votes:
            token=max(votes,key=lambda t:(votes[t],priority[t]))
            if votes[token] >= gap: out.append(token)
    return " ".join(out) if unit=="word" else "".join(out)

def load(path):
    groups={}
    with Path(path).open(encoding="utf-8") as f:
        for n,line in enumerate(f,1):
            if not line.strip(): continue
            x=json.loads(line)
            for k in ("language","audio_sha256","reference","model","hypothesis"):
                if k not in x: raise ValueError(f"line {n}: missing {k}")
            key=(x["language"],x["audio_sha256"])
            g=groups.setdefault(key,{"language":x["language"],"audio_sha256":x["audio_sha256"],
                                     "reference":x["reference"],"predictions":{}})
            if norm(g["reference"]) != norm(x["reference"]): raise ValueError(f"reference mismatch: {key}")
            if x["model"] in g["predictions"]: raise ValueError(f"duplicate prediction: {key}/{x['model']}")
            g["predictions"][x["model"]]=x
    if not groups or any(len(g["predictions"])<2 for g in groups.values()):
        raise ValueError("every matched clip must contain at least two model predictions")
    return sorted(groups.values(),key=lambda x:(x["language"],x["audio_sha256"]))

def summarize(rows, model):
    xs=[r for r in rows if model in r["predictions"]]
    ss=[score(r["reference"],r["predictions"][model]["hypothesis"]) for r in xs]
    return {"clips":len(xs),"micro_WER_percent":100*sum(s["we"] for s in ss)/max(1,sum(s["rw"] for s in ss)),
            "micro_CER_percent":100*sum(s["ce"] for s in ss)/max(1,sum(s["rc"] for s in ss)),
            "median_inference_seconds":statistics.median([float(r["predictions"][model].get("latency_seconds",0)) for r in xs]),
            "languages":sorted({r["language"] for r in xs})}

def pairwise(rows,a,b):
    xs=[r for r in rows if a in r["predictions"] and b in r["predictions"]]
    c=Counter(); aw=bw=at=ac=bc=ct=agree=0
    for r in xs:
        ha,hb=r["predictions"][a]["hypothesis"],r["predictions"][b]["hypothesis"]
        agree += norm(ha)==norm(hb)
        sa,sb=score(r["reference"],ha),score(r["reference"],hb)
        c["both_correct" if sa["we"]==sb["we"]==0 else "only_a_correct" if sa["we"]==0 else "only_b_correct" if sb["we"]==0 else "both_have_errors"] += 1
        if sa["we"]<sb["we"]: aw+=1
        elif sb["we"]<sa["we"]: bw+=1
        else: at+=1
        if sa["ce"]<sb["ce"]: ac+=1
        elif sb["ce"]<sa["ce"]: bc+=1
        else: ct+=1
    return {"matched_clips":len(xs),"agreement_percent":100*agree/max(1,len(xs)),"exact_word_correctness":dict(c),
            "wer_wins":{a:aw,b:bw,"ties":at},"cer_wins":{a:ac,b:bc,"ties":ct}}

def bootstrap(rows, prefix, seed, n=2000):
    rng=random.Random(seed); langs=defaultdict(list)
    for r in rows: langs[r["language"]].append(r)
    wd=[]; cd=[]
    for _ in range(n):
        sample=[xs[rng.randrange(len(xs))] for xs in langs.values() for _ in range(len(xs))]
        rw=sum(x["rw"] for x in sample); rc=sum(x["rc"] for x in sample)
        wd.append(100*(sum(x[prefix+"_we"] for x in sample)-sum(x[prefix+"_bwe"] for x in sample))/max(1,rw))
        cd.append(100*(sum(x[prefix+"_ce"] for x in sample)-sum(x[prefix+"_bce"] for x in sample))/max(1,rc))
    wd.sort(); cd.sort()
    return {"WER_fusion_minus_baseline_pp":[wd[int(.025*n)],wd[min(n-1,int(.975*n))]],
            "CER_fusion_minus_baseline_pp":[cd[int(.025*n)],cd[min(n-1,int(.975*n))]]}

def crossfit(rows, folds, seed):
    bylang=defaultdict(list)
    for r in rows: bylang[r["language"]].append(r)
    oof=[]; details=[]
    for lang,items in sorted(bylang.items()):
        models=sorted({m for r in items for m in r["predictions"]})
        if len(items)<2*folds: raise ValueError(f"not enough {lang} clips for {folds}-fold CV")
        order=list(range(len(items))); random.Random(seed+sum(map(ord,lang))).shuffle(order)
        fid={idx:i%folds for i,idx in enumerate(order)}
        for fold in range(folds):
            train=[r for i,r in enumerate(items) if fid[i]!=fold]
            test=[r for i,r in enumerate(items) if fid[i]==fold]
            wr={}; cr={}
            for m in models:
                z=[score(r["reference"],r["predictions"][m]["hypothesis"]) for r in train]
                wr[m]=sum(x["we"] for x in z)/max(1,sum(x["rw"] for x in z))
                cr[m]=sum(x["ce"] for x in z)/max(1,sum(x["rc"] for x in z))
            ww={m:1/(.05+wr[m]) for m in models}; cw={m:1/(.05+cr[m]) for m in models}
            wb=min(models,key=lambda m:wr[m]); cb=min(models,key=lambda m:cr[m])
            wo=sorted(models,key=lambda m:(wr[m],m)); co=sorted(models,key=lambda m:(cr[m],m))
            details.append({"language":lang,"fold":fold,"train_clips":len(train),"test_clips":len(test),
                            "wer_train_rates":wr,"cer_train_rates":cr,"wer_baseline":wb,"cer_baseline":cb})
            for r in test:
                wh=rover([r["predictions"][m]["hypothesis"] for m in wo],wo,ww,"word")
                ch=rover([r["predictions"][m]["hypothesis"] for m in co],co,cw,"grapheme")
                sw,sc=score(r["reference"],wh),score(r["reference"],ch)
                bw,bc=score(r["reference"],r["predictions"][wb]["hypothesis"]),score(r["reference"],r["predictions"][cb]["hypothesis"])
                oof.append({"language":lang,"audio_sha256":r["audio_sha256"],"reference":r["reference"],"fold":fold,
                    "wer_hypothesis":wh,"cer_hypothesis":ch,"fusion_we":sw["we"],"fusion_ce":sw["ce"],
                    "baseline_we":bw["we"],"baseline_ce":bw["ce"],"cer_fusion_we":sc["we"],
                    "cer_fusion_ce":sc["ce"],"cer_baseline_we":bc["we"],"cer_baseline_ce":bc["ce"],
                    "rw":sw["rw"],"rc":sw["rc"],"wer_baseline_model":wb,"cer_baseline_model":cb,
                    "wer_weights":ww,"cer_weights":cw})
    def total(metric):
        return {"micro_WER_percent":100*sum(x[metric+"_we"] for x in oof)/max(1,sum(x["rw"] for x in oof)),
                "micro_CER_percent":100*sum(x[metric+"_ce"] for x in oof)/max(1,sum(x["rc"] for x in oof))}
    # Bootstrap inputs store paired fusion/baseline errors from the held-out fold.
    wrows=[{"language":x["language"],"rw":x["rw"],"rc":x["rc"],"w_we":x["fusion_we"],"w_bwe":x["baseline_we"],
            "w_ce":x["fusion_ce"],"w_bce":x["baseline_ce"]} for x in oof]
    crows=[{"language":x["language"],"rw":x["rw"],"rc":x["rc"],"c_we":x["cer_fusion_we"],"c_bwe":x["cer_baseline_we"],
            "c_ce":x["cer_fusion_ce"],"c_bce":x["cer_baseline_ce"]} for x in oof]
    total_words=sum(x["rw"] for x in oof); total_chars=sum(x["rc"] for x in oof)
    def sums(key, denom, edit_key):
        return 100*sum(x[edit_key] for x in oof)/max(1,denom)
    res={"folds":folds,"oof_clips":len(oof),
         "WER_weighted_ROVER":total("fusion"),
         "CER_weighted_ROVER":{"micro_WER_percent":100*sum(x["cer_fusion_we"] for x in oof)/max(1,total_words),
                               "micro_CER_percent":100*sum(x["cer_fusion_ce"] for x in oof)/max(1,total_chars)},
         "fold_selected_best_single_WER":{"micro_WER_percent":sums("b",total_words,"baseline_we"),
                                          "micro_CER_percent":100*sum(x["baseline_ce"] for x in oof)/max(1,total_chars)},
         "fold_selected_best_single_CER":{"micro_WER_percent":100*sum(x["cer_baseline_we"] for x in oof)/max(1,total_words),
                                          "micro_CER_percent":100*sum(x["cer_baseline_ce"] for x in oof)/max(1,total_chars)},
         "WER_ROVER_paired_CI":bootstrap(wrows,"w",seed+999),
         "CER_ROVER_paired_CI":bootstrap(crows,"c",seed+1009),
         "limitations":["FLEURS validation development evidence only.","Speaker IDs unavailable; CV/bootstrap are clip-level, not speaker-disjoint.",
                        "ROVER is text-level voting, not acoustic posterior fusion.","Freeze any policy and confirm on independent speaker-disjoint data."]}
    return res,oof,details

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--predictions",required=True); p.add_argument("--out-dir",required=True)
    p.add_argument("--folds",type=int,default=5); p.add_argument("--seed",type=int,default=20261229)
    a=p.parse_args(); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    rows=load(a.predictions); models=sorted({m for r in rows for m in r["predictions"]})
    langs=sorted({r["language"] for r in rows})
    single={m:summarize(rows,m) for m in models}
    perlang={l:{m:summarize([r for r in rows if r["language"]==l],m) for m in sorted({x for r in rows if r["language"]==l for x in r["predictions"]})} for l in langs}
    pairs={f"{x}__vs__{y}":pairwise(rows,x,y) for i,x in enumerate(models) for y in models[i+1:] if any(x in r["predictions"] and y in r["predictions"] for r in rows)}
    oracles={}; ow=oc=rw=rc=0
    for l in langs:
        subset=[r for r in rows if r["language"]==l]
        lm=sorted({m for r in subset for m in r["predictions"]})
        a1=a2=0
        for r in subset:
            ss=[score(r["reference"],r["predictions"][m]["hypothesis"]) for m in lm]
            a1+=min(x["we"] for x in ss); a2+=min(x["ce"] for x in ss)
            rw+=ss[0]["rw"]; rc+=ss[0]["rc"]
        oracles[l]={"clips":len(subset),"oracle_WER_percent":100*a1/max(1,sum(score(r["reference"],r["predictions"][lm[0]]["hypothesis"])["rw"] for r in subset)),
                    "oracle_CER_percent":100*a2/max(1,sum(score(r["reference"],r["predictions"][lm[0]]["hypothesis"])["rc"] for r in subset))}
        ow+=a1; oc+=a2
    cv,oof,details=crossfit(rows,a.folds,a.seed)
    report={"status":"completed","dataset":"google/fleurs","dataset_revision":"70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "split":"validation only","test_split_accessed":False,"prediction_records":sum(len(r["predictions"]) for r in rows),
        "matched_audio_clips":len(rows),"languages":langs,"speaker_ids_available":any(r["predictions"][m].get("speaker_id") is not None for r in rows for m in r["predictions"]),
        "individual_models":single,"per_language_individual_models":perlang,"pairwise_complementarity":pairs,
        "oracle":{"clips":len(rows),"micro_WER_percent":100*ow/max(1,rw),"micro_CER_percent":100*oc/max(1,rc),
                  "warning":"Reference-informed per-clip lower bound only; not deployable."},
        "oracle_by_language":oracles,"cross_fitted_rover":cv,
        "method":{"folds":a.folds,"seed":a.seed,"folds_stratified_within_language":True,
                  "weights":"inverse training-fold error rate with 0.05 additive stabilizer",
                  "fusion":"progressive Levenshtein alignment and weighted voting; hypotheses only at inference",
                  "tie_policy":"retain token over gap on equal vote"},
        "cautions":["FLEURS validation development evidence only.","Pinned sample contains no speaker IDs; all uncertainty is clip-level.",
                    "Oracle uses references and is not a deployable selector.","Cross-fitted fusion is exploratory; confirm frozen policies on independent speaker-disjoint evaluation."]}
    (out/"teacher_complementarity.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    with (out/"teacher_complementarity_oof_predictions.jsonl").open("w",encoding="utf-8") as f:
        for x in oof: f.write(json.dumps(x,ensure_ascii=False)+"\n")
    (out/"fold_details.json").write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"individual_models":single,"pairwise_complementarity":pairs,
        "oracle":report["oracle"],"cross_fitted_rover":cv},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
