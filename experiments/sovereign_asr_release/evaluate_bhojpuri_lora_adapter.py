#!/usr/bin/env python3
"""Paired, post-training test evaluation for a Bhojpuri Whisper LoRA adapter.

This script is intentionally separate from finetune_bhojpuri_lora.py. It
receives the sealed test manifest only after training has completed, compares
the exact frozen base checkpoint against the adapter on identical recordings,
and computes paired whole-speaker bootstrap intervals.
"""
from __future__ import annotations
import argparse, csv, json, random, re, statistics, time, unicodedata
from pathlib import Path
from typing import Any
import numpy as np
import regex as grapheme_regex
import soundfile as sf
import torch
from huggingface_hub import HfApi, snapshot_download
from peft import PeftModel
from scipy.signal import resample_poly
from transformers import (
    WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperProcessor,
    WhisperTokenizer, WhisperTokenizerFast,
)

MODEL_ID="Aditya109/whisper-small-bhojpuri-merged"
MODEL_REVISION="d39a21ba0f590aaba280da8bf92ca84af894da80"
SEED=20270103

def read_jsonl(path:Path)->list[dict[str,Any]]:
    rows=[]
    with path.open("r",encoding="utf-8") as f:
        for line_no,line in enumerate(f,1):
            if not line.strip(): continue
            row=json.loads(line)
            if not isinstance(row,dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(row)
    return rows

def normalize(text:str)->str:
    value=unicodedata.normalize("NFC",str(text)).casefold()
    value="".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in value)
    return re.sub(r"\s+"," ",value).strip()

def edit_distance(a:list[str],b:list[str])->int:
    if len(a)<len(b): a,b=b,a
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous=current
    return previous[-1]

def score(reference:str,hypothesis:str)->dict[str,Any]:
    rw=normalize(reference).split()
    hw=normalize(hypothesis).split()
    rc=grapheme_regex.findall(r"\X",normalize(reference))
    hc=grapheme_regex.findall(r"\X",normalize(hypothesis))
    if not rw or not rc:
        return {"scorable":False,"reference_words":len(rw),"word_edits":None,"wer":None,
                "reference_graphemes":len(rc),"char_edits":None,"cer":None}
    we=edit_distance(rw,hw)
    ce=edit_distance(rc,hc)
    return {"scorable":True,"reference_words":len(rw),"word_edits":we,"wer":we/len(rw),
            "reference_graphemes":len(rc),"char_edits":ce,"cer":ce/len(rc)}

def load_processor(model_dir:Path)->WhisperProcessor:
    fast=list(model_dir.rglob("tokenizer.json"))
    if fast:
        tokenizer_dir=fast[0].parent
        tokenizer_cls=WhisperTokenizerFast
    else:
        vocabs=list(model_dir.rglob("vocab.json"))
        merges=list(model_dir.rglob("merges.txt"))
        matches=[v.parent for v in vocabs for m in merges if v.parent==m.parent]
        if not matches:
            raise RuntimeError("No tokenizer.json or paired vocab.json/merges.txt found")
        tokenizer_dir=matches[0]
        tokenizer_cls=WhisperTokenizer
    config_path=tokenizer_dir/"tokenizer_config.json"
    if config_path.is_file():
        cfg=json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(cfg.get("extra_special_tokens"),list):
            cfg.pop("extra_special_tokens")
            config_path.write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    feature=WhisperFeatureExtractor.from_pretrained(model_dir,local_files_only=True)
    tokenizer=tokenizer_cls.from_pretrained(
        tokenizer_dir,language="hi",task="transcribe",local_files_only=True
    )
    return WhisperProcessor(feature_extractor=feature,tokenizer=tokenizer)

def load_audio(path:Path)->np.ndarray:
    arr,sr=sf.read(str(path),dtype="float32",always_2d=True)
    if arr.size==0: raise ValueError(f"empty audio: {path}")
    mono=arr.mean(axis=1,dtype=np.float32)
    if sr!=16000:
        from math import gcd
        g=gcd(int(sr),16000)
        mono=resample_poly(mono,16000//g,int(sr)//g).astype(np.float32)
    if mono.size<1600: raise ValueError(f"audio shorter than 100ms: {path}")
    return mono

def decode(model,processor,rows,root:Path,label:str)->list[dict[str,Any]]:
    results=[]
    model.eval()
    started=time.perf_counter()
    for i,row in enumerate(rows,1):
        sid=str(row["id"])
        path=(root/str(row["audio_filepath"])).resolve()
        if root not in path.parents or not path.is_file():
            raise ValueError(f"missing/unsafe test audio for {sid}")
        audio=load_audio(path)
        feats=processor.feature_extractor(
            audio,sampling_rate=16000,return_tensors="pt"
        ).input_features.to("cuda")
        with torch.inference_mode():
            with torch.autocast("cuda",dtype=torch.float16,enabled=not torch.cuda.is_bf16_supported()):
                tokens=model.generate(feats,max_new_tokens=200,num_beams=1,do_sample=False)
        hyp=processor.batch_decode(tokens,skip_special_tokens=True)[0].strip()
        met=score(str(row["text"]),hyp)
        results.append({
            "sample_id":sid,"speaker_id":str(row["speaker_id"]),
            "reference_raw":str(row["text"]),"hypothesis":hyp,**met
        })
        if i%25==0 or i==len(rows):
            print(f"{label}_PROGRESS={i}/{len(rows)}",flush=True)
    print(f"{label}_WALL_SECONDS={time.perf_counter()-started:.2f}")
    return results

def aggregate(rows:list[dict[str,Any]])->dict[str,Any]:
    good=[r for r in rows if r["scorable"]]
    if not good: raise ValueError("test has no scorable references")
    rw=sum(int(r["reference_words"]) for r in good)
    we=sum(int(r["word_edits"]) for r in good)
    rc=sum(int(r["reference_graphemes"]) for r in good)
    ce=sum(int(r["char_edits"]) for r in good)
    return {
        "utterances":len(rows),"scorable_utterances":len(good),
        "unscorable_utterances":len(rows)-len(good),
        "speakers":len({r["speaker_id"] for r in rows}),
        "reference_words":rw,"word_edits":we,
        "reference_graphemes":rc,"char_edits":ce,
        "wer_micro":we/rw,"wer_macro":statistics.mean(float(r["wer"]) for r in good),
        "cer_micro":ce/rc,"cer_macro":statistics.mean(float(r["cer"]) for r in good)
    }

def paired_speaker_bootstrap(base:list[dict[str,Any]],adapted:list[dict[str,Any]],resamples=10000)->dict[str,Any]:
    base_map={r["sample_id"]:r for r in base}
    adap_map={r["sample_id"]:r for r in adapted}
    if set(base_map)!=set(adap_map): raise ValueError("base/adapter predictions do not cover identical IDs")
    groups={}
    for sid,b in base_map.items():
        a=adap_map[sid]
        if b["speaker_id"]!=a["speaker_id"] or b["reference_raw"]!=a["reference_raw"]:
            raise ValueError(f"base/adapter reference mismatch for {sid}")
        if b["scorable"] and a["scorable"]:
            groups.setdefault(b["speaker_id"],[]).append((b,a))
    speakers=sorted(groups)
    if len(speakers)<2: raise ValueError("speaker-cluster bootstrap needs at least two speakers")
    rng=random.Random(SEED)
    draws={"base_wer":[],"adapter_wer":[],"delta_adapter_minus_base":[]}
    for _ in range(resamples):
        sampled=[]
        for _ in speakers:
            sampled.extend(groups[rng.choice(speakers)])
        ref=sum(int(b["reference_words"]) for b,a in sampled)
        be=sum(int(b["word_edits"]) for b,a in sampled)
        ae=sum(int(a["word_edits"]) for b,a in sampled)
        bw=be/ref
        aw=ae/ref
        draws["base_wer"].append(bw)
        draws["adapter_wer"].append(aw)
        draws["delta_adapter_minus_base"].append(aw-bw)
    def pct(values,q):
        x=sorted(values); pos=(len(x)-1)*q
        lo=int(pos); hi=min(lo+1,len(x)-1); frac=pos-lo
        return x[lo]*(1-frac)+x[hi]*frac
    return {
        "method":"paired percentile bootstrap resampling whole speakers with replacement",
        "resamples":resamples,"seed":SEED,"confidence_level":0.95,
        "intervals":{k:[pct(v,.025),pct(v,.975)] for k,v in draws.items()}
    }

def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio-root",type=Path,required=True)
    p.add_argument("--test-manifest",type=Path,required=True)
    p.add_argument("--adapter-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--minimum-vram-gb",type=float,default=16.0)
    args=p.parse_args()
    if not torch.cuda.is_available(): raise SystemExit("CUDA_REQUIRED for post-training paired evaluation")
    props=torch.cuda.get_device_properties(0)
    vram=props.total_memory/(1024**3)
    if vram<args.minimum_vram_gb:
        raise SystemExit(f"INSUFFICIENT_GPU_VRAM: need {args.minimum_vram_gb}, found {vram:.2f}")
    root=args.audio_root.resolve()
    rows=read_jsonl(args.test_manifest.resolve())
    if not rows: raise ValueError("empty test manifest")
    if len({r["speaker_id"] for r in rows})<25: raise ValueError("test partition has too few held-out speakers")
    if any(r.get("lang")!="bho" for r in rows): raise ValueError("test manifest contains non-Bhojpuri rows")
    out=args.output_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
    revision=HfApi().model_info(MODEL_ID,revision=MODEL_REVISION).sha
    model_dir=Path(snapshot_download(repo_id=MODEL_ID,revision=revision))
    processor=load_processor(model_dir)
    base_model=WhisperForConditionalGeneration.from_pretrained(
        model_dir,use_safetensors=True,torch_dtype=torch.float32,low_cpu_mem_usage=True
    ).to("cuda")
    base_model.generation_config.language="hi"
    base_model.generation_config.task="transcribe"
    base_model.generation_config.forced_decoder_ids=None
    base_predictions=decode(base_model,processor,rows,root,"BASE")
    adapted_model=PeftModel.from_pretrained(base_model,args.adapter_dir.resolve(),is_trainable=False)
    adapted_model.generation_config.language="hi"
    adapted_model.generation_config.task="transcribe"
    adapted_model.generation_config.forced_decoder_ids=None
    adapted_predictions=decode(adapted_model,processor,rows,root,"ADAPTER")
    base_metrics=aggregate(base_predictions)
    adapted_metrics=aggregate(adapted_predictions)
    ci=paired_speaker_bootstrap(base_predictions,adapted_predictions)
    pred_path=out/"paired_test_predictions.csv"
    fields=[
        "sample_id","speaker_id","reference_raw","base_hypothesis","adapter_hypothesis",
        "scorable","reference_words","base_word_edits","base_wer","adapter_word_edits","adapter_wer",
        "reference_graphemes","base_char_edits","base_cer","adapter_char_edits","adapter_cer"
    ]
    with pred_path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
        for b,a in zip(base_predictions,adapted_predictions):
            w.writerow({
                "sample_id":b["sample_id"],"speaker_id":b["speaker_id"],
                "reference_raw":b["reference_raw"],"base_hypothesis":b["hypothesis"],
                "adapter_hypothesis":a["hypothesis"],"scorable":b["scorable"],
                "reference_words":b["reference_words"],"base_word_edits":b["word_edits"],
                "base_wer":b["wer"],"adapter_word_edits":a["word_edits"],"adapter_wer":a["wer"],
                "reference_graphemes":b["reference_graphemes"],"base_char_edits":b["char_edits"],
                "base_cer":b["cer"],"adapter_char_edits":a["char_edits"],"adapter_cer":a["cer"]
            })
    summary={
        "status":"COMPLETED_PAIRED_BHOJPURI_ADAPTER_TEST_EVALUATION",
        "base_model":MODEL_ID,"base_revision":revision,
        "adapter_dir":str(args.adapter_dir.resolve()),
        "gpu":{"name":props.name,"vram_gb":round(vram,2)},
        "test_rows":len(rows),"test_speakers":len({r["speaker_id"] for r in rows}),
        "base_metrics":base_metrics,"adapter_metrics":adapted_metrics,
        "paired_whole_speaker_bootstrap_95_ci":ci,
        "adapter_minus_base_micro_wer":adapted_metrics["wer_micro"]-base_metrics["wer_micro"],
        "test_used_for_training_or_checkpoint_selection":False,
        "caveats":[
            "This is the first opening of the sealed test cohort after training.",
            "Do not change hyperparameters or select another checkpoint using this result.",
            "A single held-out cohort does not establish population-wide performance."
        ]
    }
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
