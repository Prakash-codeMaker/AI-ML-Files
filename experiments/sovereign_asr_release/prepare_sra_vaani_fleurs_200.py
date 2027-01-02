#!/usr/bin/env python3
"""Recreate the frozen four-language FLEURS 200-utterance cohort exactly.

Selection is based on the intersection of parallel prompt IDs across Assamese,
Bengali, Gujarati and Hindi. One recording per prompt/language is selected by
the same deterministic path tie-break used in the existing SOVEREIGN benchmark.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, random, shutil, subprocess, sys, io
from pathlib import Path
from typing import Any, Iterable

DATASET_ID = "google/fleurs"
DATASET_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
LANG_CONFIGS = {"as":"as_in","bn":"bn_in","gu":"gu_in","hi":"hi_in"}
LICENSE = "CC-BY-4.0"
FIELDS = ["sample_id","language","split","speaker_id","reference","audio_path","inference_audio_path","audio_sha256","reference_duration","audio_preprocessing","source","dataset_version","license"]

def dataset_rows(config: str, revision: str, columns: list[str] | None = None) -> Iterable[dict[str,Any]]:
    from datasets import Audio, load_dataset
    ds=load_dataset(DATASET_ID,config,split="test",streaming=True,revision=revision)
    if columns is not None:
        ds=ds.select_columns(columns)
    if columns is None or "audio" in columns:
        ds=ds.cast_column("audio",Audio(decode=False))
    return iter(ds)

def row_id(row: dict[str,Any]) -> int:
    return int(row["id"])

def row_path(row: dict[str,Any]) -> str:
    value=row.get("path")
    if not isinstance(value,str) or not value.strip():
        raise ValueError(f"FLEURS row {row.get('id')} has invalid recording path")
    return value.strip()

def reference(row: dict[str,Any]) -> str:
    value=str(row.get("raw_transcription") or row.get("transcription") or "").strip()
    if not value:
        raise ValueError(f"FLEURS row {row.get('id')} has empty transcript")
    return value

def audio_bytes(audio: dict[str,Any]) -> bytes:
    raw=audio.get("bytes")
    if isinstance(raw,bytes):
        return raw
    src=audio.get("path")
    if src and Path(src).is_file():
        return Path(src).read_bytes()
    raise RuntimeError("FLEURS audio row contains no accessible audio bytes/path")

def prepare(out: Path, per_language: int=50, seed: int=20270101, revision: str=DATASET_REVISION, force: bool=False):
    if per_language<1:
        raise ValueError("per_language must be positive")
    if out.exists() and any(out.iterdir()):
        if not force:
            raise FileExistsError(f"Output directory is not empty: {out}; pass --force")
        shutil.rmtree(out)
    out.mkdir(parents=True,exist_ok=True)
    audio_root=out/"audio"
    audio_root.mkdir(parents=True,exist_ok=True)
    inference_audio_root=out/"inference_audio"
    inference_audio_root.mkdir(parents=True,exist_ok=True)
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to create PCM16 inference copies")

    records={}
    for lang,config in LANG_CONFIGS.items():
        grouped={}
        for row in dataset_rows(config,revision,columns=["id","path"]):
            grouped.setdefault(row_id(row),set()).add(row_path(row))
        records[lang]={k:sorted(v) for k,v in grouped.items()}
    common=sorted(set.intersection(*(set(x) for x in records.values())))
    if len(common)<per_language:
        raise RuntimeError(f"Only {len(common)} common prompt IDs; need {per_language}")
    selected=sorted(random.Random(seed).sample(common,per_language))
    chosen={lang:{sid:records[lang][sid][0] for sid in selected} for lang in LANG_CONFIGS}

    manifest=[]
    for lang,config in LANG_CONFIGS.items():
        found=set()
        for row in dataset_rows(config,revision):
            sid=row_id(row)
            if sid not in chosen[lang] or row_path(row)!=chosen[lang][sid]:
                continue
            if sid in found:
                raise RuntimeError(f"Duplicate selected recording: {lang}/{sid}")
            found.add(sid)
            sample_id=f"fleurs-{lang}-test-{sid:04d}"
            rel=Path("audio")/lang/f"{sample_id}.wav"
            dest=out/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            inference_rel=Path("inference_audio")/lang/f"{sample_id}.wav"
            inference_dest=out/inference_rel
            inference_dest.parent.mkdir(parents=True,exist_ok=True)
            raw=audio_bytes(row.get("audio") or {})
            # Keep audio_path as the exact original FLEURS recording so the
            # frozen legacy manifest/hash contract remains unchanged.
            dest.write_bytes(raw)
            # SoundFile reads PCM and IEEE-float WAV containers. Use it to
            # inspect the original, then create a distinct PCM16 inference
            # copy for the pinned transcribe.cpp WAV reader.
            import soundfile as sf
            info=sf.info(io.BytesIO(raw))
            duration=float(info.duration)
            if duration<=0:
                raise ValueError(f"FLEURS audio has invalid duration: {sample_id}")
            tmp=inference_dest.with_name(inference_dest.stem+".tmp.wav")
            proc=subprocess.run([
                ffmpeg,"-nostdin","-hide_banner","-loglevel","error","-y",
                "-i",str(dest),"-map_metadata","-1","-ac","1","-ar","16000",
                "-c:a","pcm_s16le",str(tmp)
            ],capture_output=True,text=True,check=False)
            if proc.returncode!=0:
                raise RuntimeError(f"ffmpeg conversion failed for {sample_id}: {proc.stderr[-1000:]}")
            tmp.replace(inference_dest)
            manifest.append({
                "sample_id":sample_id,"language":lang,"split":"test","speaker_id":"unknown",
                "reference":reference(row),"audio_path":rel.as_posix(),
                "inference_audio_path":inference_rel.as_posix(),
                "audio_sha256":hashlib.sha256(raw).hexdigest(),
                "reference_duration":round(duration,6),
                "audio_preprocessing":"ffmpeg PCM S16LE, mono, 16000 Hz; original audio_path bytes preserved",
                "source":DATASET_ID,"dataset_version":revision,"license":LICENSE
            })
        if found!=set(selected):
            raise RuntimeError(f"Selected prompt IDs mismatch for {lang}: missing={sorted(set(selected)-found)[:5]}")
    manifest.sort(key=lambda r:(r["language"],r["sample_id"]))
    with (out/"manifest.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader();w.writerows(manifest)
    selection={
        "dataset":DATASET_ID,"revision":revision,"split":"test","license":LICENSE,
        "per_language":per_language,"total_utterances":len(manifest),
        "languages":list(LANG_CONFIGS),"parallel_source_ids":selected,
        "eligible_parallel_source_id_count":len(common),"selection_seed":seed,
        "parallel_unit":"FLEURS source sentence/prompt ID",
        "selection_rule":"seeded common prompt intersection; lexicographically smallest recording path per prompt/language",
        "speaker_id_availability":"FLEURS has no stable speaker ID; use utterance bootstrap",
        "audio_sample_rate_hz":16000,"reference_field":"raw_transcription (fallback transcription)"
    }
    (out/"selection.json").write_text(json.dumps(selection,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return selection

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--per-language",type=int,default=50)
    p.add_argument("--seed",type=int,default=20270101)
    p.add_argument("--revision",default=DATASET_REVISION)
    p.add_argument("--force",action="store_true")
    a=p.parse_args()
    try:
        result=prepare(a.output_dir.resolve(),a.per_language,a.seed,a.revision,a.force)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return 0
    except Exception as e:
        print(f"FLEURS PREPARATION FAILED: {type(e).__name__}: {e}",file=sys.stderr)
        return 2
if __name__=="__main__":
    raise SystemExit(main())
