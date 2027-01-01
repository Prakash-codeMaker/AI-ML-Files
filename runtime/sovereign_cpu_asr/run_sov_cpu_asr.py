#!/usr/bin/env python3
"""Offline CPU speech recognition for seven Scheduled Indian languages."""
from __future__ import annotations
import argparse, gzip, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from sovereign_fast.tinyasr_capi import TinyASRPack

SUPPORTED_LANGUAGES={
    "as":"Assamese","bn":"Bengali","gu":"Gujarati","hi":"Hindi",
    "mr":"Marathi","or":"Odia","pa":"Punjabi",
}
QUALITY_BENCHMARKED_LANGUAGES=frozenset({"as","bn","hi","or"})
PACKS={
    "as":"gu-bn-pa-si-or-as","bn":"gu-bn-pa-si-or-as",
    "gu":"gu-bn-pa-si-or-as","or":"gu-bn-pa-si-or-as",
    "pa":"gu-bn-pa-si-or-as","hi":"hi-mr-ur","mr":"hi-mr-ur",
}

def _ensure_uncompressed(stem: str,suffix: str,root: Path=ROOT)->Path:
    source=root/"models"/(stem+suffix+".gz")
    target=root/"models"/(stem+suffix)
    if target.is_file() and target.stat().st_size>0:return target
    if not source.is_file():raise FileNotFoundError(f"Missing model asset: {source}")
    temp=target.with_suffix(target.suffix+".partial")
    try:
        with gzip.open(source,"rb") as src,temp.open("wb") as dst:shutil.copyfileobj(src,dst,length=1024*1024)
        if temp.stat().st_size==0:raise RuntimeError(f"Decompression produced an empty asset: {source.name}")
        temp.replace(target)
    finally:
        if temp.exists():temp.unlink()
    return target

def _read_audio_16k_mono(path:Path)->np.ndarray:
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg:raise RuntimeError("FFmpeg is required to decode and resample audio.")
    proc=subprocess.run(
        [ffmpeg,"-nostdin","-hide_banner","-loglevel","error","-i",str(path),
         "-vn","-ac","1","-ar","16000","-f","f32le","-acodec","pcm_f32le","pipe:1"],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE,check=False)
    if proc.returncode!=0:
        detail=proc.stderr.decode("utf-8",errors="replace").strip()
        raise RuntimeError(f"FFmpeg could not decode {path}: {detail}")
    audio=np.frombuffer(proc.stdout,dtype="<f4").copy()
    if audio.size==0:raise RuntimeError(f"No audio samples were decoded from {path}")
    if not np.isfinite(audio).all():raise RuntimeError(f"Audio contains non-finite samples: {path}")
    return np.ascontiguousarray(np.clip(audio,-1.0,1.0),dtype=np.float32)

def transcribe_file(audio_path:str|Path,language:str,*,threads:int|None=None,beam:int=4,
                    chunk_samples:int=80000,root:str|Path|None=None)->str:
    """Transcribe a local file; import this function for in-process Python use."""
    language=str(language).strip().lower()
    if language not in SUPPORTED_LANGUAGES:
        raise ValueError(f"Unsupported language {language!r}; choose one of {', '.join(SUPPORTED_LANGUAGES)}")
    if threads is None:threads=max(1,min(4,os.cpu_count() or 1))
    if isinstance(threads,bool) or not 1<=int(threads)<=64:raise ValueError("threads must be in [1,64]")
    if isinstance(beam,bool) or int(beam) not in range(1,9):raise ValueError("beam must be in [1,8]")
    if isinstance(chunk_samples,bool) or int(chunk_samples)<1600:raise ValueError("chunk_samples must be at least 1600")
    runtime_root=Path(root).expanduser().resolve() if root is not None else ROOT
    audio_file=Path(audio_path).expanduser().resolve()
    if not audio_file.is_file():raise FileNotFoundError(f"Audio file does not exist: {audio_file}")
    model_path=_ensure_uncompressed(PACKS[language],".tzf",runtime_root)
    vad_path=_ensure_uncompressed("silero_vad",".onnx",runtime_root)
    library_name="sovereign_tinyasr.dll" if os.name=="nt" else ("libsovereign_tinyasr.dylib" if sys.platform=="darwin" else "libsovereign_tinyasr.so")
    library=runtime_root/"lib"/library_name
    if not library.is_file():raise FileNotFoundError(f"Missing native runtime library: {library}")
    audio=_read_audio_16k_mono(audio_file)
    with TinyASRPack(library,model_path,vad_path,threads=int(threads)) as model:
        available={code.lower() for code in model.languages}
        if language not in available:raise RuntimeError(f"Language {language} unavailable; runtime reports {model.languages}")
        return model.transcribe(audio,language,beam=int(beam),chunk_samples=int(chunk_samples))

def main()->int:
    parser=argparse.ArgumentParser(description="Offline TinyASR INT4 CPU recognition; no GPU or hosted API.")
    parser.add_argument("--audio",type=Path)
    parser.add_argument("--language",choices=tuple(SUPPORTED_LANGUAGES))
    parser.add_argument("--threads",type=int,default=max(1,min(4,os.cpu_count() or 1)))
    parser.add_argument("--beam",type=int,default=4,choices=range(1,9))
    parser.add_argument("--chunk-samples",type=int,default=80000)
    parser.add_argument("--list-languages",action="store_true")
    args=parser.parse_args()
    if args.list_languages:
        for code,name in SUPPORTED_LANGUAGES.items():
            status="accuracy benchmark available" if code in QUALITY_BENCHMARKED_LANGUAGES else "runtime smoke only; accuracy not benchmarked"
            print(f"{code}\t{name}\t{status}")
        return 0
    if args.audio is None or args.language is None:parser.error("--audio and --language are required unless --list-languages is used")
    try:print(transcribe_file(args.audio,args.language,threads=args.threads,beam=args.beam,chunk_samples=args.chunk_samples))
    except (FileNotFoundError,RuntimeError,ValueError) as exc:parser.error(str(exc))
    return 0

if __name__=="__main__":raise SystemExit(main())
