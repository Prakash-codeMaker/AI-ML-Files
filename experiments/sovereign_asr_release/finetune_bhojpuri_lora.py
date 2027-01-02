#!/usr/bin/env python3
"""LoRA fine-tuning for Bhojpuri Whisper-small on a CUDA GPU only.

Inputs must be the conservative train_ready.jsonl and dev_reviewed_candidates.jsonl
created by audit_bhojpuri_transcripts.py. There is deliberately no test-manifest
argument: held-out test data is evaluated in a separate post-training workflow.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import HfApi, snapshot_download
from peft import LoraConfig, TaskType, get_peft_model
from scipy.signal import resample_poly
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
    WhisperTokenizer,
    WhisperTokenizerFast,
)

MODEL_ID = "Aditya109/whisper-small-bhojpuri-merged"
MODEL_REVISION = "d39a21ba0f590aaba280da8bf92ca84af894da80"

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows=[]
    with path.open("r",encoding="utf-8") as handle:
        for line_no,line in enumerate(handle,1):
            if not line.strip():
                continue
            row=json.loads(line)
            if not isinstance(row,dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            rows.append(row)
    return rows

def sha256_file(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def normalize(text: str) -> str:
    value=unicodedata.normalize("NFC",str(text)).casefold()
    value="".join(" " if unicodedata.category(ch).startswith("P") else ch for ch in value)
    return re.sub(r"\s+"," ",value).strip()

def edit_distance(a: list[str], b: list[str]) -> int:
    if len(a)<len(b):
        a,b=b,a
    previous=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        current=[i]
        for j,y in enumerate(b,1):
            current.append(min(current[-1]+1,previous[j]+1,previous[j-1]+(x!=y)))
        previous=current
    return previous[-1]

def corpus_wer(references: list[str], hypotheses: list[str]) -> float:
    edits=words=0
    for ref,hyp in zip(references,hypotheses):
        r=normalize(ref).split()
        h=normalize(hyp).split()
        if r:
            edits+=edit_distance(r,h)
            words+=len(r)
    return edits/words if words else float("nan")

class BhojpuriManifestDataset(torch.utils.data.Dataset):
    def __init__(self, rows, audio_root: Path, processor: WhisperProcessor):
        self.rows=rows
        self.audio_root=audio_root.resolve()
        self.processor=processor

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        path=(self.audio_root/str(row["audio_filepath"])).resolve()
        if self.audio_root not in path.parents or not path.is_file():
            raise ValueError(f"missing or unsafe WAV for {row.get('id')}: {path}")
        audio,sr=sf.read(str(path),dtype="float32",always_2d=True)
        if audio.size==0:
            raise ValueError(f"empty audio for {row.get('id')}")
        mono=audio.mean(axis=1,dtype=np.float32)
        if sr!=16000:
            from math import gcd
            g=gcd(int(sr),16000)
            mono=resample_poly(mono,16000//g,int(sr)//g).astype(np.float32)
        if mono.size<1600:
            raise ValueError(f"audio under 100ms for {row.get('id')}")
        features=self.processor.feature_extractor(
            mono,sampling_rate=16000,return_attention_mask=False
        ).input_features[0]
        labels=self.processor.tokenizer(str(row["text"])).input_ids
        return {"input_features":features,"labels":labels}

class WhisperLoraCollator:
    def __init__(self,processor:WhisperProcessor):
        self.processor=processor

    def __call__(self,features):
        input_features=[{"input_features":f["input_features"]} for f in features]
        batch=self.processor.feature_extractor.pad(input_features,return_tensors="pt")
        label_features=[{"input_ids":f["labels"]} for f in features]
        labels_batch=self.processor.tokenizer.pad(label_features,return_tensors="pt")
        labels=labels_batch["input_ids"].masked_fill(
            labels_batch["attention_mask"].ne(1),-100
        )
        if (labels[:,0]==self.processor.tokenizer.bos_token_id).all().item():
            labels=labels[:,1:]
        batch["labels"]=labels
        return batch

def load_processor(model_dir:Path)->WhisperProcessor:
    fast_files=list(model_dir.rglob("tokenizer.json"))
    if fast_files:
        tokenizer_dir=fast_files[0].parent
        tokenizer_cls=WhisperTokenizerFast
    else:
        vocab=list(model_dir.rglob("vocab.json"))
        merges=list(model_dir.rglob("merges.txt"))
        paired=[v.parent for v in vocab for m in merges if v.parent==m.parent]
        if not paired:
            raise RuntimeError("No usable tokenizer files found in pinned checkpoint")
        tokenizer_dir=paired[0]
        tokenizer_cls=WhisperTokenizer
    tokenizer_config=tokenizer_dir/"tokenizer_config.json"
    if tokenizer_config.is_file():
        config=json.loads(tokenizer_config.read_text(encoding="utf-8"))
        if isinstance(config.get("extra_special_tokens"),list):
            config.pop("extra_special_tokens")
            tokenizer_config.write_text(
                json.dumps(config,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"
            )
    feature_extractor=WhisperFeatureExtractor.from_pretrained(
        model_dir,local_files_only=True
    )
    tokenizer=tokenizer_cls.from_pretrained(
        tokenizer_dir,language="hi",task="transcribe",local_files_only=True
    )
    return WhisperProcessor(feature_extractor=feature_extractor,tokenizer=tokenizer)

def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audio-root",type=Path,required=True)
    p.add_argument("--train-manifest",type=Path,required=True)
    p.add_argument("--dev-manifest",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--model-id",default=MODEL_ID)
    p.add_argument("--model-revision",default=MODEL_REVISION)
    p.add_argument("--epochs",type=int,default=3)
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--gradient-accumulation",type=int,default=8)
    p.add_argument("--learning-rate",type=float,default=2e-5)
    p.add_argument("--minimum-vram-gb",type=float,default=16.0)
    p.add_argument("--seed",type=int,default=20270103)
    args=p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA_REQUIRED: refusing to start fine-tuning on CPU")
    if args.batch_size<1 or args.gradient_accumulation<1 or args.epochs<1:
        raise SystemExit("batch size, gradient accumulation and epochs must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32=True

    props=torch.cuda.get_device_properties(0)
    vram_gb=props.total_memory/(1024**3)
    print(f"GPU={props.name}")
    print(f"GPU_VRAM_GB={vram_gb:.2f}")
    if vram_gb<args.minimum_vram_gb:
        raise SystemExit(
            f"INSUFFICIENT_GPU_VRAM: need >= {args.minimum_vram_gb:.1f} GB, found {vram_gb:.2f} GB"
        )

    train_path=args.train_manifest.resolve()
    dev_path=args.dev_manifest.resolve()
    audio_root=args.audio_root.resolve()
    output=args.output_dir.expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    train_rows=read_jsonl(train_path)
    dev_rows=read_jsonl(dev_path)
    if len(train_rows)<1000:
        raise SystemExit(f"too few clean/approved training rows: {len(train_rows)} (minimum 1000)")
    if len(dev_rows)<100:
        raise SystemExit(f"too few clean/approved development rows: {len(dev_rows)} (minimum 100)")
    for split,rows in (("train",train_rows),("dev",dev_rows)):
        seen=set()
        for row in rows:
            sid=str(row.get("id") or "")
            if not sid or sid in seen:
                raise ValueError(f"{split}: missing/duplicate sample ID {sid!r}")
            seen.add(sid)
            if row.get("lang")!="bho" or not str(row.get("text") or "").strip():
                raise ValueError(f"{split}:{sid}: invalid language or empty transcript")
            if row.get("qa_decision") not in {"AUTO_CLEAN","APPROVE"}:
                raise ValueError(f"{split}:{sid}: row is not an approved transcript")
            if "source_text_raw" not in row:
                raise ValueError(f"{split}:{sid}: raw-source provenance missing")

    train_speakers={str(r["speaker_id"]) for r in train_rows}
    dev_speakers={str(r["speaker_id"]) for r in dev_rows}
    if train_speakers & dev_speakers:
        raise SystemExit("SPEAKER_LEAKAGE: train and dev speaker IDs overlap")

    revision=HfApi().model_info(args.model_id,revision=args.model_revision).sha
    model_dir=Path(snapshot_download(repo_id=args.model_id,revision=revision))
    processor=load_processor(model_dir)
    model=WhisperForConditionalGeneration.from_pretrained(
        model_dir,use_safetensors=True,torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    model.config.use_cache=False
    model.generation_config.language="hi"
    model.generation_config.task="transcribe"
    model.generation_config.forced_decoder_ids=None
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora=LoraConfig(
        r=16,lora_alpha=32,lora_dropout=0.05,
        target_modules=["q_proj","v_proj"],
        bias="none",task_type=TaskType.SEQ_2_SEQ_LM,
    )
    model=get_peft_model(model,lora)
    model.print_trainable_parameters()

    train_ds=BhojpuriManifestDataset(train_rows,audio_root,processor)
    dev_ds=BhojpuriManifestDataset(dev_rows,audio_root,processor)
    collator=WhisperLoraCollator(processor)
    bf16=torch.cuda.is_bf16_supported()
    fp16=not bf16

    def compute_metrics(pred):
        pred_ids=pred.predictions[0] if isinstance(pred.predictions,tuple) else pred.predictions
        label_ids=pred.label_ids.copy()
        label_ids[label_ids==-100]=processor.tokenizer.pad_token_id
        hypotheses=processor.tokenizer.batch_decode(pred_ids,skip_special_tokens=True)
        references=processor.tokenizer.batch_decode(label_ids,skip_special_tokens=True)
        return {"wer":corpus_wer(references,hypotheses)}

    training_args=Seq2SeqTrainingArguments(
        output_dir=str(output/"checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        warmup_ratio=0.05,
        weight_decay=0.01,
        num_train_epochs=args.epochs,
        gradient_checkpointing=True,
        fp16=fp16,
        bf16=bf16,
        optim="adamw_torch",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=25,
        predict_with_generate=True,
        generation_max_length=200,
        generation_num_beams=1,
        metric_for_best_model="wer",
        greater_is_better=False,
        load_best_model_at_end=True,
        save_total_limit=2,
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        report_to="none",
        label_names=["labels"],
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer=Seq2SeqTrainer(
        model=model,args=training_args,
        train_dataset=train_ds,eval_dataset=dev_ds,
        data_collator=collator,compute_metrics=compute_metrics,
        processing_class=processor,
    )

    started=time.time()
    trainer.train()
    elapsed=time.time()-started
    final_dir=output/"adapter"
    trainer.model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    summary={
        "status":"COMPLETED_BHOJPURI_WHISPER_LORA_FINETUNE",
        "base_model":args.model_id,
        "base_model_revision":revision,
        "adapter_method":"LoRA",
        "lora_config":{"r":16,"alpha":32,"dropout":0.05,"target_modules":["q_proj","v_proj"]},
        "gpu":{"name":props.name,"vram_gb":round(vram_gb,2),"bf16":bf16,"fp16":fp16},
        "seed":args.seed,
        "epochs":args.epochs,
        "train_rows":len(train_rows),
        "dev_rows":len(dev_rows),
        "train_speakers":len(train_speakers),
        "dev_speakers":len(dev_speakers),
        "train_dev_speaker_overlap":0,
        "train_manifest_sha256":sha256_file(train_path),
        "dev_manifest_sha256":sha256_file(dev_path),
        "training_seconds":round(elapsed,2),
        "best_metric":trainer.state.best_metric,
        "best_checkpoint":trainer.state.best_model_checkpoint,
        "final_adapter_dir":str(final_dir),
        "test_data_accessed":False,
        "caveats":[
            "This is an experimental adapter of an external public checkpoint.",
            "No test manifest was supplied to the trainer; final evaluation is a separate job.",
            "AUTO_CLEAN rows pass conservative automatic screening but are not all manually adjudicated.",
            "Review CC-BY-4.0 dataset and model attribution/licence before redistribution."
        ]
    }
    (output/"training_summary.json").write_text(
        json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"
    )
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
