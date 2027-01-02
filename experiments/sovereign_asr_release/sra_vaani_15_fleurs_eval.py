#!/usr/bin/env python3
"""Run gated SraVaani 1.5 on the frozen 200-row FLEURS four-language cohort.

CPU-only and offline with respect to audio: recordings are decoded locally and
never sent to a hosted ASR API. Model access and custom code require operator
acknowledgements before load.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,sys,time
from pathlib import Path
from typing import Any

MODEL_ID="ARTPARK-IISc/SraVaani-1.5"
MODEL_KEY="sravaani-1.5"
LANGUAGE_NAMES={"as":"assamese","bn":"bengali","gu":"gujarati","hi":"hindi"}
REQUIRED={"sample_id","language","split","speaker_id","reference","audio_path","audio_sha256","source","dataset_version","license"}
FIELDS=["model","model_revision","sample_id","language","reference_raw","hypothesis","audio_seconds","latency_seconds","status","error"]

def read_manifest(path:Path,root:Path,expected_per_language:int=50):
    with path.open("r",encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    missing=REQUIRED-set(rows[0] if rows else [])
    if missing: raise ValueError(f"Manifest missing fields: {sorted(missing)}")
    if len(rows)!=expected_per_language*len(LANGUAGE_NAMES):
        raise ValueError(f"Expected {expected_per_language*len(LANGUAGE_NAMES)} rows, got {len(rows)}")
    ids=[r["sample_id"] for r in rows]
    if len(ids)!=len(set(ids)): raise ValueError("Duplicate sample_id")
    counts={lang:sum(r["language"]==lang for r in rows) for lang in LANGUAGE_NAMES}
    if counts!={lang:expected_per_language for lang in LANGUAGE_NAMES}:
        raise ValueError(f"Language counts mismatch: {counts}")
    seconds=0.0
    for r in rows:
        if r["split"]!="test" or r["source"]!="google/fleurs" or r["license"]!="CC-BY-4.0":
            raise ValueError(f"Unexpected split/source/license for {r['sample_id']}")
        if r["language"] not in LANGUAGE_NAMES:
            raise ValueError(f"Unsupported language in frozen cohort: {r['language']}")
        wav=(root/r["audio_path"]).resolve()
        if root.resolve() not in wav.parents or not wav.is_file():
            raise ValueError(f"Missing or unsafe audio path: {wav}")
        digest=hashlib.sha256(wav.read_bytes()).hexdigest()
        if digest.lower()!=r["audio_sha256"].lower():
            raise ValueError(f"Audio hash mismatch: {r['sample_id']}")
        # FLEURS WAV containers can use PCM or IEEE-float encoding.
        # SoundFile reads both while preserving the original bytes for hash checks.
        import soundfile as sf
        audio_info=sf.info(str(wav))
        if audio_info.frames<=0 or audio_info.samplerate<=0:
            raise ValueError(f"Invalid FLEURS audio metadata: {r['sample_id']}")
        dur=float(audio_info.duration)
        r["__audio_path"]=str(wav)
        r["__duration"]=dur
        seconds+=dur
    return rows,seconds

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--max-per-language",type=int,default=50)
    p.add_argument("--model-revision",default="main")
    p.add_argument("--allow-cpu",action="store_true")
    p.add_argument("--acknowledge-gated-model-access",action="store_true")
    p.add_argument("--acknowledge-model-code",action="store_true")
    p.add_argument("--dry-run",action="store_true")
    a=p.parse_args()
    root=a.root.expanduser().resolve(); manifest=a.manifest.expanduser().resolve()
    out=a.output_dir.expanduser().resolve();out.mkdir(parents=True,exist_ok=True)
    try:
        rows,total_seconds=read_manifest(manifest,root)
        if a.max_per_language<1 or a.max_per_language>50: raise ValueError("--max-per-language must be between 1 and 50")
        rows=[r for lang in LANGUAGE_NAMES for r in [x for x in rows if x["language"]==lang][:a.max_per_language]]
        print(json.dumps({"validated_rows":len(rows),"audio_seconds":round(sum(float(r["__duration"]) for r in rows),2),
                          "language_counts":{lang:sum(r["language"]==lang for r in rows) for lang in LANGUAGE_NAMES},
                          "max_per_language":a.max_per_language,"dry_run":a.dry_run},indent=2),flush=True)
        if a.dry_run:
            print("DRY RUN ONLY: no model download/code import/inference.")
            return 0
        if not a.allow_cpu: raise RuntimeError("Pass --allow-cpu to explicitly approve CPU inference.")
        if not a.acknowledge_gated_model_access:
            raise RuntimeError(f"Accept gated access first: https://huggingface.co/{MODEL_ID}")
        if not a.acknowledge_model_code:
            raise RuntimeError("Review custom model code first, then pass --acknowledge-model-code.")
        token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
        if not token: raise RuntimeError("Set HF_TOKEN as a protected GitHub Actions secret.")
        import torch
        from huggingface_hub import HfApi
        from transformers import AutoModel
        torch.set_num_threads(max(1,int(os.environ.get("OMP_NUM_THREADS","2"))))
        info=HfApi(token=token).model_info(MODEL_ID,revision=a.model_revision)
        revision=info.sha
        model=AutoModel.from_pretrained(MODEL_ID,revision=revision,trust_remote_code=True,token=token).to("cpu").eval()
        out_cfg={"model":MODEL_ID,"revision":revision,"device":"cpu","torch_version":torch.__version__,
                 "languages":LANGUAGE_NAMES,"dataset":"google/fleurs","dataset_revision":"70bb2e84b976b7e960aa89f1c648e09c59f894dd",
                 "split":"test","rows":len(rows),"max_per_language":a.max_per_language,"audio_seconds":sum(float(r["__duration"]) for r in rows),"audio_uploaded":False,
                 "custom_code_acknowledged":True}
        (out/"decode_config.json").write_text(json.dumps(out_cfg,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        pred=out/"predictions.csv"
        done=set()
        if pred.exists():
            with pred.open("r",encoding="utf-8-sig",newline="") as f:
                done={r["sample_id"] for r in csv.DictReader(f) if r.get("status")=="ok"}
        errors=0
        for i,r in enumerate(rows,1):
            if r["sample_id"] in done: continue
            start=time.perf_counter();hyp="";status="ok";err=""
            try:
                hypotheses=model.transcribe([r["__audio_path"]],return_hypotheses=True,
                                             languages=[LANGUAGE_NAMES[r["language"]]])
                if not hypotheses: raise ValueError("Empty hypotheses")
                hyp=str(hypotheses[0].text).strip()
                if not hyp: raise ValueError("Empty transcript")
            except Exception as e:
                status="error";err=f"{type(e).__name__}: {e}";errors+=1
            latency=time.perf_counter()-start
            row={"model":MODEL_ID,"model_revision":revision,"sample_id":r["sample_id"],"language":r["language"],
                 "reference_raw":r["reference"],"hypothesis":hyp,"audio_seconds":f"{r['__duration']:.4f}",
                 "latency_seconds":f"{latency:.4f}","status":status,"error":err}
            new=not pred.exists()
            with pred.open("a",encoding="utf-8",newline="") as f:
                w=csv.DictWriter(f,fieldnames=FIELDS)
                if new:w.writeheader()
                w.writerow(row);f.flush();os.fsync(f.fileno())
            print(f"[{i}/{len(rows)}] {r['sample_id']} {status} {latency:.2f}s",flush=True)
        print(f"Completed SraVaani FLEURS run; errors={errors}; predictions={pred}")
        return 0 if errors==0 else 1
    except Exception as e:
        print(f"SRAVAANI FLEURS EVALUATION FAILED: {type(e).__name__}: {e}",file=sys.stderr)
        return 2
if __name__=="__main__":
    raise SystemExit(main())
