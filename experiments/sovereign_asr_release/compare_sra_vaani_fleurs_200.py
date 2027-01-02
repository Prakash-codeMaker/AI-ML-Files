#!/usr/bin/env python3
"""Paired SraVaani 1.5 vs three existing models on identical FLEURS utterances.

FLEURS does not provide stable speaker IDs, so uncertainty is utterance-bootstrap,
stratified by language. Every model uses the same frozen 200 IDs and references.
"""
from __future__ import annotations
import argparse,csv,json,random,statistics,sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE=Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0,str(HERE))
from run_bhojpuri_open_baseline import score

BASELINES=("indicconformer","whisper-small","whisper-base")
LANGUAGES=("as","bn","gu","hi")

def read_csv(path:Path):
    with path.open("r",encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def load_preds(path:Path,model_field="model"):
    rows=read_csv(path); result=defaultdict(dict)
    for r in rows:
        sid=r.get("sample_id",""); model=r.get(model_field,"")
        if not sid or not model: raise ValueError(f"Prediction missing model/sample ID: {r}")
        if sid in result[model]: raise ValueError(f"Duplicate prediction: {model}/{sid}")
        if r.get("status","ok")!="ok": raise ValueError(f"Failed prediction: {model}/{sid}: {r.get('error','')}")
        if not r.get("hypothesis","").strip(): raise ValueError(f"Empty hypothesis: {model}/{sid}")
        result[model][sid]=r["hypothesis"]
    return result

def language_metrics(scored):
    if not scored: raise ValueError("empty language metric set")
    rw=sum(x["reference_words"] for x in scored); we=sum(x["word_edits"] for x in scored)
    rc=sum(x["reference_graphemes"] for x in scored); ce=sum(x["char_edits"] for x in scored)
    return {
        "samples":len(scored),"scorable_samples":sum(bool(x["scorable"]) for x in scored),
        "wer_micro":we/rw if rw else None,"wer_macro":statistics.mean(x["wer"] for x in scored if x["scorable"]),
        "cer_micro":ce/rc if rc else None,"cer_macro":statistics.mean(x["cer"] for x in scored if x["scorable"]),
        "reference_words":rw,"word_edits":we,"reference_graphemes":rc,"char_edits":ce
    }

def bootstrap_delta(rows,baseline_key,candidate_key,resamples=10000,seed=20270102):
    rng=random.Random(seed)
    groups={lang:[r for r in rows if r["language"]==lang] for lang in LANGUAGES}
    if any(not groups[x] for x in LANGUAGES): raise ValueError("Each language must have paired rows")
    draws={"language_macro_wer":[],"language_macro_cer":[],"pooled_micro_wer":[],"pooled_micro_cer":[]}
    for _ in range(resamples):
        sampled=[]
        for lang in LANGUAGES:
            bucket=groups[lang]
            sampled.extend(bucket[rng.randrange(len(bucket))] for _ in bucket)
        per_lang=[]
        b_rw=c_rw=b_we=c_we=b_rc=c_rc=b_ce=c_ce=0
        for lang in LANGUAGES:
            local=[r for r in sampled if r["language"]==lang]
            b=language_metrics([r[baseline_key] for r in local])
            c=language_metrics([r[candidate_key] for r in local])
            per_lang.append((c["wer_micro"]-b["wer_micro"],c["cer_micro"]-b["cer_micro"]))
            b_rw+=b["reference_words"];c_rw+=c["reference_words"]
            b_we+=b["word_edits"];c_we+=c["word_edits"]
            b_rc+=b["reference_graphemes"];c_rc+=c["reference_graphemes"]
            b_ce+=b["char_edits"];c_ce+=c["char_edits"]
        draws["language_macro_wer"].append(statistics.mean(x[0] for x in per_lang))
        draws["language_macro_cer"].append(statistics.mean(x[1] for x in per_lang))
        draws["pooled_micro_wer"].append(c_we/c_rw-b_we/b_rw)
        draws["pooled_micro_cer"].append(c_ce/c_rc-b_ce/b_rc)
    def q(vals,p):
        vals=sorted(vals); pos=(len(vals)-1)*p;lo=int(pos);hi=min(lo+1,len(vals)-1);frac=pos-lo
        return vals[lo]*(1-frac)+vals[hi]*frac
    return {k:[q(v,.025),q(v,.975)] for k,v in draws.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--baseline-predictions",type=Path,required=True)
    p.add_argument("--candidate-predictions",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--bootstrap-resamples",type=int,default=10000)
    a=p.parse_args()
    if a.bootstrap_resamples<1000: raise SystemExit("bootstrap-resamples must be >=1000")
    manifest=read_csv(a.manifest)
    if len(manifest)!=200: raise ValueError(f"Expected 200 frozen rows; got {len(manifest)}")
    if {r["language"] for r in manifest}!=set(LANGUAGES): raise ValueError("Unexpected language set")
    expected={r["sample_id"] for r in manifest}
    if len(expected)!=200 or any(r["split"]!="test" for r in manifest): raise ValueError("Manifest is not unique held-out test cohort")
    base=load_preds(a.baseline_predictions)
    cand=load_preds(a.candidate_predictions)
    rows=[]
    for model in BASELINES:
        if model not in base or set(base[model])!=expected:
            raise ValueError(f"{model} predictions do not match all frozen FLEURS IDs")
    candidate_model=next(iter(cand))
    if len(cand)!=1 or set(cand[candidate_model])!=expected:
        raise ValueError("SraVaani candidate must contain exactly one prediction per frozen FLEURS ID")
    by_id={r["sample_id"]:r for r in manifest}
    for sid in sorted(expected):
        m=by_id[sid]; row={"sample_id":sid,"language":m["language"],"reference":m["reference"]}
        for model in BASELINES:
            row[model]=score(m["reference"],base[model][sid])
        row["candidate"]=score(m["reference"],cand[candidate_model][sid])
        row["candidate_hypothesis"]=cand[candidate_model][sid]
        rows.append(row)
    summary={
        "status":"PAIRED_FLEURS_200_COMPARISON_COMPLETED",
        "candidate_model":candidate_model,
        "dataset":"google/fleurs","dataset_revision":"70bb2e84b976b7e960aa89f1c648e09c59f894dd",
        "languages":list(LANGUAGES),"cohort_samples":len(manifest),"samples":len(rows),
        "full_cohort":len(rows)==len(manifest),
        "samples_per_language":{lang:sum(r["language"]==lang for r in rows) for lang in LANGUAGES},
        "speaker_ids_available":False,"bootstrap_unit":"utterance, stratified by language",
        "scoring":"Both candidate and baselines rescored from stored predictions using run_bhojpuri_open_baseline.score; same NFC/casefold/punctuation-to-space/whitespace and grapheme rules.",
        "interpretation":"Negative candidate-minus-baseline deltas favour SraVaani. Pooled WER/CER are descriptive across different writing systems; equal-language macro and per-language scores are primary.",
        "comparisons":{}
    }
    for model in BASELINES:
        model_row={"baseline_model":model,"baseline_by_language":{},"candidate_by_language":{}}
        for lang in LANGUAGES:
            b=language_metrics([r[model] for r in rows if r["language"]==lang])
            c=language_metrics([r["candidate"] for r in rows if r["language"]==lang])
            model_row["baseline_by_language"][lang]=b
            model_row["candidate_by_language"][lang]=c
        b_macro=statistics.mean(model_row["baseline_by_language"][l]["wer_micro"] for l in LANGUAGES)
        c_macro=statistics.mean(model_row["candidate_by_language"][l]["wer_micro"] for l in LANGUAGES)
        b_cer=statistics.mean(model_row["baseline_by_language"][l]["cer_micro"] for l in LANGUAGES)
        c_cer=statistics.mean(model_row["candidate_by_language"][l]["cer_micro"] for l in LANGUAGES)
        model_row["equal_language_macro_micro_wer"]={"baseline":b_macro,"candidate":c_macro,"delta":c_macro-b_macro}
        model_row["equal_language_macro_micro_cer"]={"baseline":b_cer,"candidate":c_cer,"delta":c_cer-b_cer}
        model_row["paired_utterance_bootstrap_95_ci"]=bootstrap_delta(rows,model,"candidate",a.bootstrap_resamples)
        summary["comparisons"][model]=model_row
    out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    fields=["sample_id","language","baseline_model","baseline_hypothesis","sra_vaani_hypothesis","baseline_wer","candidate_wer","delta_wer","baseline_cer","candidate_cer","delta_cer"]
    with (out/"per_sample_comparisons.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:
            for model in BASELINES:
                b,c=r[model],r["candidate"]
                w.writerow({"sample_id":r["sample_id"],"language":r["language"],"baseline_model":model,
                    "baseline_hypothesis":base[model][r["sample_id"]],"sra_vaani_hypothesis":r["candidate_hypothesis"],
                    "baseline_wer":b["wer"],"candidate_wer":c["wer"],"delta_wer":c["wer"]-b["wer"] if b["scorable"] and c["scorable"] else "",
                    "baseline_cer":b["cer"],"candidate_cer":c["cer"],"delta_cer":c["cer"]-b["cer"] if b["scorable"] and c["scorable"] else ""})
    lines=["# SraVaani 1.5 — paired FLEURS comparison","",f"{len(rows)} identical test utterances out of {len(manifest)} frozen cohort clips; full cohort: {len(rows)==len(manifest)}.",
           "Per-language counts: "+", ".join(f"{lang}={sum(r['language']==lang for r in rows)}" for lang in LANGUAGES)+".",
           "All systems rescored with the same normalizer and WER/CER implementation.",""]
    for model,comp in summary["comparisons"].items():
        lines += [f"## Compared with {model}","", "| Language | Baseline micro-WER | SraVaani micro-WER | Delta (pp) | Baseline micro-CER | SraVaani micro-CER |", "|---|---:|---:|---:|---:|---:|"]
        for lang in LANGUAGES:
            b=comp["baseline_by_language"][lang];c=comp["candidate_by_language"][lang]
            lines.append(f"| {lang} | {b['wer_micro']:.2%} | {c['wer_micro']:.2%} | {(c['wer_micro']-b['wer_micro'])*100:+.2f} | {b['cer_micro']:.2%} | {c['cer_micro']:.2%} |")
        ci=comp["paired_utterance_bootstrap_95_ci"]
        lines += ["",f"Equal-language macro micro-WER delta: {comp['equal_language_macro_micro_wer']['delta']*100:+.2f} percentage points.",
                  f"95% utterance-bootstrap interval: [{ci['language_macro_wer'][0]*100:+.2f}, {ci['language_macro_wer'][1]*100:+.2f}] pp.",
                  "Negative deltas favour SraVaani. Confidence intervals crossing zero do not establish a reliable difference.",""]
    (out/"report.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps({"status":summary["status"],"comparisons":{k:v["equal_language_macro_micro_wer"] for k,v in summary["comparisons"].items()}},indent=2))
    return 0
if __name__=="__main__": raise SystemExit(main())
