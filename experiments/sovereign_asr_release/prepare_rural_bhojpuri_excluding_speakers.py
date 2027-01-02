#!/usr/bin/env python3
"""Create a larger Bhojpuri sample while excluding all pilot speakers."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from datasets import Audio, load_dataset
from prepare_rural_bhojpuri import DATASET_ID, DATASET_SPLIT, convert_rows

def read_jsonl(path: Path):
    rows=[]
    with path.open("r",encoding="utf-8") as handle:
        for line_no,line in enumerate(handle,1):
            if not line.strip():
                continue
            row=json.loads(line)
            if not isinstance(row,dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    return rows

def main() -> int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot-metadata",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--max-samples",type=int,default=5000)
    p.add_argument("--shuffle-buffer-size",type=int,default=20000)
    p.add_argument("--seed",type=int,default=20270103)
    args=p.parse_args()
    pilot=read_jsonl(args.pilot_metadata.resolve())
    excluded={str(r.get("speaker_id") or "").strip() for r in pilot}
    excluded.discard("")
    if not excluded:
        raise ValueError("pilot metadata has no speaker IDs; refusing non-independent sample")
    out=args.output_dir.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    dataset=load_dataset(DATASET_ID,split=DATASET_SPLIT,streaming=True)
    dataset=dataset.cast_column("audio_path",Audio(decode=False))
    dataset=dataset.filter(
        lambda row: str(row.get("speaker_id") or "").strip() not in excluded
    )
    dataset=dataset.shuffle(seed=args.seed,buffer_size=args.shuffle_buffer_size)
    inventory=convert_rows(
        dataset,out,transcript_field="text",max_samples=args.max_samples,
        shuffle_seed=args.seed
    )
    if inventory["accepted_rows"] != args.max_samples:
        raise RuntimeError(
            f"expected {args.max_samples} accepted clips after speaker exclusion; "
            f"got {inventory['accepted_rows']}"
        )
    remaining=set()
    for row in read_jsonl(out/"metadata.jsonl"):
        remaining.add(str(row["speaker_id"]))
    overlap=remaining & excluded
    if overlap:
        raise RuntimeError(f"pilot speaker leakage after export: {sorted(overlap)[:10]}")
    inventory["excluded_pilot_speakers"]=len(excluded)
    inventory["pilot_speaker_overlap"]=0
    inventory["pilot_metadata_source"]=str(args.pilot_metadata)
    inventory["independence_policy"]="exclude every speaker_id present in the previous 500-clip pilot before sampling"
    (out/"inventory.json").write_text(
        json.dumps(inventory,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"
    )
    print(json.dumps(inventory,ensure_ascii=False,indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
