#!/usr/bin/env python3
"""Leakage-guarded language/residual-aware TRAIN sampling for PRISM-R1.

A new candidate component, not the historical PRISM 0.2.6 sampler.
"""
from __future__ import annotations
import argparse, hashlib, json, math, re, unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any
import regex

SHA256_RE=re.compile(r"^[0-9a-f]{64}$")
SHA40_RE=re.compile(r"^[0-9a-f]{40}$")
SCHEMA_VERSION="1.1"

def normalize_text(value:str)->str:
    return " ".join(unicodedata.normalize("NFC",value).split())

def _capped_group_masses(weights:list[float],groups:list[str],cap_ratio:float)->list[float]:
    if not math.isfinite(cap_ratio) or cap_ratio<1: raise ValueError("cap_ratio must be finite and >= 1")
    total=sum(weights)
    if total<=0: raise ValueError("group weights must have positive total")
    group_indices:dict[str,list[int]]=defaultdict(list)
    for i,g in enumerate(groups): group_indices[g].append(i)
    count=len(group_indices)
    if count<=1 or cap_ratio>=count: return list(weights)
    masses={k:sum(weights[i] for i in ids) for k,ids in group_indices.items()}
    cap=cap_ratio*total/count
    fixed:dict[str,float]={}
    remaining=set(group_indices)
    while remaining:
        residual=total-sum(fixed.values())
        original=sum(masses[k] for k in remaining)
        proposed=({k:residual/len(remaining) for k in remaining} if original<=0 else
                  {k:residual*masses[k]/original for k in remaining})
        over=[k for k,v in proposed.items() if v>cap+1e-12]
        if not over:
            fixed.update(proposed); break
        for k in over: fixed[k]=cap; remaining.remove(k)
    out=[0.0]*len(weights)
    for k,ids in group_indices.items():
        old,new=masses[k],fixed[k]
        if old<=0:
            for i in ids: out[i]=new/len(ids)
        else:
            scale=new/old
            for i in ids: out[i]=weights[i]*scale
    return out

def _group_cap_diagnostic(weights:list[float],groups:list[str],cap_ratio:float)->dict[str,Any]:
    masses:dict[str,float]=defaultdict(float)
    for w,g in zip(weights,groups): masses[g]+=w
    if not masses: return {"group_count":0,"satisfied":True,"max_group_mass":0.0}
    total=sum(weights); cap=cap_ratio*total/len(masses); maximum=max(masses.values())
    return {"group_count":len(masses),"cap_ratio":cap_ratio,"cap_mass":cap,
            "max_group_mass":maximum,"max_group_to_cap_ratio":maximum/cap if cap>0 else None,
            "satisfied":maximum<=cap+1e-10}

def _apply_overlapping_caps(weights:list[float],speakers:list[str],phrases:list[str],
                            speaker_cap_ratio:float,phrase_cap_ratio:float,*,
                            max_iterations:int=500)->tuple[list[float],int,bool]:
    """Alternate two mass caps; report infeasible/unsatisfied intersections."""
    if max_iterations<1: raise ValueError("max_iterations must be >= 1")
    current=list(weights)
    for iteration in range(1,max_iterations+1):
        previous=current
        current=_capped_group_masses(current,speakers,speaker_cap_ratio)
        current=_capped_group_masses(current,phrases,phrase_cap_ratio)
        s_ok=_group_cap_diagnostic(current,speakers,speaker_cap_ratio)["satisfied"]
        p_ok=_group_cap_diagnostic(current,phrases,phrase_cap_ratio)["satisfied"]
        if s_ok and p_ok: return current,iteration,True
        if max(abs(a-b) for a,b in zip(previous,current))<=1e-13: break
    return current,iteration,False

def _read_jsonl(path:Path)->list[dict[str,Any]]:
    rows=[]
    with path.open("r",encoding="utf-8") as handle:
        for number,line in enumerate(handle,1):
            if not line.strip(): continue
            try: value=json.loads(line)
            except json.JSONDecodeError as exc: raise ValueError(f"{path}:{number}: invalid JSON: {exc}") from exc
            if not isinstance(value,dict): raise ValueError(f"{path}:{number}: expected an object")
            rows.append(value)
    return rows

def _validate_residual_profile(profile:dict[str,Any])->None:
    if profile.get("source_split")!="dev": raise ValueError("residual profile must have source_split='dev'")
    if profile.get("test_accessed") is not False: raise ValueError("residual profile must explicitly set test_accessed=false")
    if not isinstance(profile.get("by_language"),dict) or not profile["by_language"]:
        raise ValueError("residual profile is missing by_language statistics")
    if not str(profile.get("dataset_id","")).strip(): raise ValueError("residual profile must pin dataset_id")
    if not SHA40_RE.fullmatch(str(profile.get("dataset_revision",""))):
        raise ValueError("residual profile must pin an immutable dataset_revision SHA")
    if profile.get("speaker_scope") not in {"global","language"}:
        raise ValueError("residual profile must declare verified speaker_scope")
    values=profile.get("speaker_hmac_sha256_values")
    if not isinstance(values,list) or not values: raise ValueError("residual profile must include pseudonymized DEV speaker HMACs")
    if any(not isinstance(v,str) or not SHA256_RE.fullmatch(v) for v in values):
        raise ValueError("residual profile contains an invalid DEV speaker HMAC")
    if len(values)!=len(set(values)): raise ValueError("residual profile contains duplicate DEV speaker HMAC values")
    if profile.get("speaker_count")!=len(values): raise ValueError("residual profile speaker_count does not match its HMAC inventory")

def build_sampling_weights(train_rows:list[dict[str,Any]],residual_profile:dict[str,Any],*,
    residual_strength:float=2.0,max_residual_boost:float=2.0,speaker_cap_ratio:float=2.0,
    phrase_cap_ratio:float=5.0,max_cap_iterations:int=500)->dict[str,Any]:
    _validate_residual_profile(residual_profile)
    if not isinstance(max_cap_iterations,int) or max_cap_iterations<1: raise ValueError("max_cap_iterations must be a positive integer")
    if not math.isfinite(residual_strength) or residual_strength<0: raise ValueError("residual_strength must be finite and >= 0")
    if not math.isfinite(max_residual_boost) or max_residual_boost<1: raise ValueError("max_residual_boost must be finite and >= 1")
    if not train_rows: raise ValueError("TRAIN manifest is empty")
    dataset_id=str(residual_profile["dataset_id"]); revision=str(residual_profile["dataset_revision"])
    dev_speakers=set(residual_profile["speaker_hmac_sha256_values"])
    seen:set[str]=set(); train_speakers:set[str]=set(); prepared=[]
    seconds:dict[str,float]=defaultdict(float); counts:dict[str,int]=defaultdict(int)
    for i,row in enumerate(train_rows):
        if row.get("split")!="train": raise ValueError(f"row {i}: only split='train' is accepted; got {row.get('split')!r}")
        if row.get("test_accessed") is True: raise ValueError(f"row {i}: test_accessed=true is forbidden")
        rid=str(row.get("record_id","")).strip(); lang=str(row.get("language","")).strip()
        speaker=str(row.get("speaker_hmac_sha256","")).strip()
        row_dataset=str(row.get("dataset_id","")).strip()
        row_revision=str(row.get("dataset_revision","")).strip()
        row_scope=str(row.get("speaker_scope","")).strip()
        reference=row.get("reference")
        try: duration=float(row.get("duration_seconds"))
        except (TypeError,ValueError) as exc: raise ValueError(f"row {i}: duration_seconds must be numeric") from exc
        if not rid or rid in seen: raise ValueError(f"row {i}: record_id must be non-empty and unique")
        if not lang: raise ValueError(f"row {i}: language is required")
        if row_dataset!=dataset_id: raise ValueError(f"row {i}: TRAIN dataset_id does not match DEV residual profile")
        if row_revision!=revision: raise ValueError(f"row {i}: TRAIN dataset_revision does not match DEV residual profile")
        if row_scope!=residual_profile["speaker_scope"]:
            raise ValueError(f"row {i}: TRAIN speaker_scope does not match DEV residual profile")
        if not SHA256_RE.fullmatch(speaker): raise ValueError(f"row {i}: speaker_hmac_sha256 must be a lowercase SHA-256 hex digest")
        if not isinstance(reference,str) or not normalize_text(reference): raise ValueError(f"row {i}: non-empty reference is required")
        if not math.isfinite(duration) or duration<=0: raise ValueError(f"row {i}: duration_seconds must be finite and positive")
        if speaker in dev_speakers: raise ValueError(f"row {i}: speaker overlap between TRAIN and DEV is forbidden")
        seen.add(rid); train_speakers.add(speaker); seconds[lang]+=duration; counts[lang]+=1
        prepared.append({"record_id":rid,"language":lang,"speaker":speaker,
                         "reference":normalize_text(reference),"duration_seconds":duration})
    hours={k:v/3600 for k,v in seconds.items()}
    roots={k:math.sqrt(v) for k,v in hours.items()}; norm=sum(roots.values())
    language_mass={k:v/norm for k,v in roots.items()}
    residual_by_language=residual_profile["by_language"]
    raw=[]; risks=[]; cap_iterations={}
    for row in prepared:
        profile=residual_by_language.get(row["language"],{})
        residual_map=profile.get("residual_by_grapheme",{})
        clusters=regex.findall(r"\X",row["reference"])
        values=[float(residual_map.get(g,{}).get("risk",0.0)) for g in clusters]
        if any(not math.isfinite(v) or not 0<=v<=1 for v in values):
            raise ValueError(f"invalid residual risk for language {row['language']!r}")
        risk=sum(values)/len(values) if values else 0.0
        boost=min(max_residual_boost,1+residual_strength*risk)
        raw.append(language_mass[row["language"]]/counts[row["language"]]*boost); risks.append(risk)
    weights=list(raw)
    for language in sorted(language_mass):
        idx=[i for i,r in enumerate(prepared) if r["language"]==language]
        local=[weights[i] for i in idx]
        speakers=[prepared[i]["speaker"] for i in idx]
        phrases=[hashlib.sha256(prepared[i]["reference"].encode("utf-8")).hexdigest() for i in idx]
        local,iterations,_=_apply_overlapping_caps(local,speakers,phrases,speaker_cap_ratio,
            phrase_cap_ratio,max_iterations=max_cap_iterations)
        cap_iterations[language]=iterations
        total=sum(local)
        if total<=0: raise RuntimeError(f"all sampling weights vanished for {language!r}")
        local=[v*language_mass[language]/total for v in local]
        for i,v in zip(idx,local): weights[i]=v
    total=sum(weights)
    if total<=0 or not math.isfinite(total): raise RuntimeError("sampling weights are not finite and positive")
    weights=[v/total for v in weights]
    ess=1/sum(v*v for v in weights)
    speaker_diagnostics={}; phrase_diagnostics={}
    for language in sorted(language_mass):
        idx=[i for i,r in enumerate(prepared) if r["language"]==language]
        local_weights=[weights[i] for i in idx]
        speakers=[prepared[i]["speaker"] for i in idx]
        phrases=[hashlib.sha256(prepared[i]["reference"].encode("utf-8")).hexdigest() for i in idx]
        speaker_diagnostics[language]=_group_cap_diagnostic(local_weights,speakers,speaker_cap_ratio)
        phrase_diagnostics[language]=_group_cap_diagnostic(local_weights,phrases,phrase_cap_ratio)
    all_caps=all(x["satisfied"] for x in [*speaker_diagnostics.values(),*phrase_diagnostics.values()])
    lang_output={}
    for language in sorted(language_mass):
        idx=[i for i,r in enumerate(prepared) if r["language"]==language]
        mass=sum(weights[i] for i in idx)
        lang_output[language]={"train_hours":hours[language],"rows":len(idx),
            "sqrt_hour_target_mass":language_mass[language],"realized_mass_after_caps":mass,
            "effective_sample_size":mass*mass/sum(weights[i]*weights[i] for i in idx)}
    weighted=[{"record_id":r["record_id"],"language":r["language"],
               "sampling_weight":weights[i],"dev_residual_risk":risks[i]}
              for i,r in enumerate(prepared)]
    return {
        "schema_version":SCHEMA_VERSION,
        "method":"PRISM-R1 candidate: sqrt-hour language mass + DEV grapheme residual boost + speaker/phrase caps",
        "train_rows":len(prepared),"source_train_only":True,"residual_source_split":"dev",
        "dataset_id":dataset_id,"dataset_revision":revision,
        "speaker_scope":residual_profile["speaker_scope"],
        "train_speaker_count":len(train_speakers),"dev_speaker_count":len(dev_speakers),
        "train_dev_speaker_overlap":0,"test_accessed":False,
        "normalization":"Unicode NFC; whitespace collapsed; punctuation retained",
        "parameters":{"residual_strength":residual_strength,"max_residual_boost":max_residual_boost,
            "speaker_cap_ratio":speaker_cap_ratio,"phrase_cap_ratio":phrase_cap_ratio,
            "max_cap_iterations":max_cap_iterations},
        "weight_sum":sum(weights),"effective_sample_size":ess,
        "all_concentration_caps_satisfied":all_caps,"cap_iterations_by_language":cap_iterations,
        "speaker_cap_diagnostics_by_language":speaker_diagnostics,
        "phrase_cap_diagnostics_by_language":phrase_diagnostics,
        "languages":lang_output,"weights":weighted,
        "claim_boundary":"Sampling-policy proposal only; no training, quality gain or historical PRISM 0.2.6 claim.",
    }

def main()->int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest",required=True)
    parser.add_argument("--dev-residual-profile",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--residual-strength",type=float,default=2.0)
    parser.add_argument("--max-residual-boost",type=float,default=2.0)
    parser.add_argument("--speaker-cap-ratio",type=float,default=2.0)
    parser.add_argument("--phrase-cap-ratio",type=float,default=5.0)
    parser.add_argument("--max-cap-iterations",type=int,default=500)
    args=parser.parse_args()
    result=build_sampling_weights(_read_jsonl(Path(args.train_manifest)),
        json.loads(Path(args.dev_residual_profile).read_text(encoding="utf-8")),
        residual_strength=args.residual_strength,max_residual_boost=args.max_residual_boost,
        speaker_cap_ratio=args.speaker_cap_ratio,phrase_cap_ratio=args.phrase_cap_ratio,
        max_cap_iterations=args.max_cap_iterations)
    output=Path(args.output); output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"PASS","output":str(output),"train_rows":result["train_rows"],
        "weight_sum":result["weight_sum"],"effective_sample_size":result["effective_sample_size"],
        "languages":sorted(result["languages"]),"test_accessed":result["test_accessed"],
        "all_concentration_caps_satisfied":result["all_concentration_caps_satisfied"]},indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
