#!/usr/bin/env python3
"""Export per-language teacher reliability from a speaker-disjoint DEV split.

Ground-truth references are read only from canonical DEV manifest rows. TEST
predictions are rejected. Output matches distillation_data.py's calibration contract.
"""
from __future__ import annotations
import argparse, json
from collections import defaultdict
from pathlib import Path
from typing import Any

from teacher_complementarity import score


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    result=[]
    with path.open(encoding="utf-8") as f:
        for line_no,line in enumerate(f,1):
            if line.strip():
                row=json.loads(line)
                if not isinstance(row,dict): raise ValueError(f"{path}:{line_no}: expected JSON object")
                result.append(row)
    return result


def valid_hmac(value: Any) -> bool:
    s=str(value or "").lower()
    return len(s)==64 and all(c in "0123456789abcdef" for c in s)


def build_reliability(manifest_rows, prediction_rows, min_dev_clips=20):
    if min_dev_clips < 1: raise ValueError("min_dev_clips must be positive")
    speakers=defaultdict(set); manifest_by_hash={}; test_hashes=set(); dataset_ids=set(); revisions=set()
    for i,row in enumerate(manifest_rows,1):
        split=str(row.get("split") or "").lower()
        if split not in {"train","dev","test"}: raise ValueError(f"manifest row {i}: split must be train/dev/test")
        digest=str(row.get("audio_sha256") or "").lower()
        if len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest): raise ValueError(f"manifest row {i}: invalid audio SHA-256")
        if digest in manifest_by_hash: raise ValueError(f"duplicate audio hash in canonical manifest: {digest}")
        speaker=str(row.get("speaker_hmac") or "").lower()
        if not valid_hmac(speaker): raise ValueError(f"manifest row {i}: invalid speaker HMAC pseudonym")
        speakers[speaker].add(split); manifest_by_hash[digest]=row
        if split=="test": test_hashes.add(digest)
        if split=="dev":
            if not str(row.get("transcript") or "").strip(): raise ValueError(f"DEV row {i} lacks a transcript")
            dataset_ids.add(str(row.get("dataset_id") or "")); revisions.add(str(row.get("dataset_revision") or ""))
    overlap={k:v for k,v in speakers.items() if len(v)>1}
    if overlap: raise ValueError(f"speaker overlap between train/dev/test detected: {len(overlap)} HMAC IDs")
    if len(dataset_ids)!=1 or "" in dataset_ids or len(revisions)!=1 or "" in revisions:
        raise ValueError("DEV manifest must pin one non-empty dataset_id and immutable dataset_revision")
    dev={h:r for h,r in manifest_by_hash.items() if str(r.get("split")).lower()=="dev"}
    accum=defaultdict(lambda:{"word_edits":0,"reference_words":0,"char_edits":0,"reference_chars":0,"n_clips":0,"speakers":set()})
    seen=set()
    for i,pred in enumerate(prediction_rows,1):
        digest=str(pred.get("audio_sha256") or "").lower()
        if digest in test_hashes: raise ValueError(f"prediction row {i} belongs to TEST; refusing to access TEST predictions")
        if str(pred.get("split") or "dev").lower()!="dev": raise ValueError(f"prediction row {i}: only DEV predictions are accepted")
        if digest not in dev: raise ValueError(f"prediction row {i}: audio hash is not in the canonical DEV manifest")
        row=dev[digest]; language=str(pred.get("language") or "")
        if language!=str(row.get("language") or ""): raise ValueError(f"prediction row {i}: language mismatch for {digest}")
        model=str(pred.get("model") or "")
        if not model: raise ValueError(f"prediction row {i}: missing model name")
        key=(language,digest,model)
        if key in seen: raise ValueError(f"duplicate DEV prediction: {key}")
        seen.add(key)
        metrics=score(str(row["transcript"]),str(pred.get("hypothesis") or ""))
        bucket=accum[(language,model)]
        bucket["word_edits"]+=metrics.get("we",metrics.get("word_edits"))
        bucket["reference_words"]+=metrics.get("rw",metrics.get("reference_words"))
        bucket["char_edits"]+=metrics.get("ce",metrics.get("char_edits"))
        bucket["reference_chars"]+=metrics.get("rc",metrics.get("reference_chars"))
        bucket["n_clips"]+=1; bucket["speakers"].add(str(row["speaker_hmac"]))
    result={}
    for (language,model),v in accum.items():
        if v["n_clips"]<min_dev_clips: continue
        result.setdefault(language,{})[model]={
            "wer":v["word_edits"]/max(1,v["reference_words"]),
            "cer":v["char_edits"]/max(1,v["reference_chars"]),
            "n_clips":v["n_clips"],"n_speakers":len(v["speakers"])}
    if not result: raise ValueError(f"no teacher/language cell reached min_dev_clips={min_dev_clips}")
    insufficient=[language for language,models in result.items() if len(models)<2]
    if insufficient: raise ValueError(f"fewer than two calibrated teachers for language(s): {insufficient}")
    return {"split":"dev","speaker_disjoint":True,"dataset":next(iter(dataset_ids)),
            "dataset_revision":next(iter(revisions)),"test_accessed":False,
            "calibration_unit":"per-language micro WER/CER on a speaker-disjoint DEV partition",
            "by_language":result}


def main():
    p=argparse.ArgumentParser(description="Create speaker-disjoint DEV teacher reliability JSON")
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--predictions",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--min-dev-clips",type=int,default=20)
    a=p.parse_args()
    result=build_reliability(read_jsonl(a.manifest),read_jsonl(a.predictions),a.min_dev_clips)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(a.out),"languages":sorted(result["by_language"]),
        "teacher_cells":sum(len(x) for x in result["by_language"].values()),
        "test_accessed":False},ensure_ascii=False,indent=2))


if __name__=="__main__": main()
