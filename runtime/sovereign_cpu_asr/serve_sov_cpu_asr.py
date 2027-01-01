#!/usr/bin/env python3
"""Local HTTP API for the offline SOVEREIGN CPU ASR runtime."""
from __future__ import annotations
import argparse, tempfile, threading
from pathlib import Path
from fastapi import FastAPI,File,Form,HTTPException,UploadFile
from starlette.concurrency import run_in_threadpool
from run_sov_cpu_asr import QUALITY_BENCHMARKED_LANGUAGES,SUPPORTED_LANGUAGES,transcribe_file

MAX_UPLOAD_BYTES=25*1024*1024
ALLOWED_EXTENSIONS={".wav",".flac",".mp3",".m4a",".ogg",".opus",".aac"}
_INFERENCE_LOCK=threading.Lock()
app=FastAPI(title="SOVEREIGN Offline Indic ASR",
 description="Local CPU ASR. Uploads are temporary and deleted after inference.",version="0.1.0",redoc_url=None)

@app.get("/healthz")
def healthz()->dict:return {"status":"ok","mode":"offline","device":"cpu"}

@app.get("/v1/languages")
def languages()->dict:
    return {"languages":[{"code":c,"name":n,"quality_benchmarked":c in QUALITY_BENCHMARKED_LANGUAGES}
        for c,n in SUPPORTED_LANGUAGES.items()],"automatic_language_detection":False}

def _infer(path:str,language:str,threads:int,beam:int,chunk_samples:int)->str:
    with _INFERENCE_LOCK:
        return transcribe_file(path,language,threads=threads,beam=beam,chunk_samples=chunk_samples)

@app.post("/v1/transcribe")
async def transcribe(file:UploadFile=File(...),language:str=Form(...),threads:int=Form(2),
                     beam:int=Form(4),chunk_samples:int=Form(80000))->dict:
    language=language.strip().lower()
    if language not in SUPPORTED_LANGUAGES:
        raise HTTPException(422,detail=f"Unsupported language. Choose one of: {', '.join(SUPPORTED_LANGUAGES)}")
    if not 1<=threads<=64 or not 1<=beam<=8 or chunk_samples<1600:
        raise HTTPException(422,detail="Invalid threads, beam or chunk_samples value.")
    suffix=Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:raise HTTPException(415,detail="Unsupported audio extension.")
    temp_path=None
    try:
        total=0
        with tempfile.NamedTemporaryFile(prefix="sovereign-asr-",suffix=suffix,delete=False) as tmp:
            temp_path=tmp.name
            while True:
                chunk=await file.read(1024*1024)
                if not chunk:break
                total+=len(chunk)
                if total>MAX_UPLOAD_BYTES:raise HTTPException(413,detail="Audio upload exceeds the 25 MiB limit.")
                tmp.write(chunk)
        if total==0:raise HTTPException(400,detail="The uploaded audio file is empty.")
        text=await run_in_threadpool(_infer,temp_path,language,threads,beam,chunk_samples)
        return {"language":language,"language_name":SUPPORTED_LANGUAGES[language],"text":text,
                "runtime":"local-cpu","quality_benchmarked":language in QUALITY_BENCHMARKED_LANGUAGES}
    except HTTPException:raise
    except FileNotFoundError as exc:raise HTTPException(503,detail=str(exc)) from exc
    except ValueError as exc:raise HTTPException(422,detail=str(exc)) from exc
    except RuntimeError as exc:raise HTTPException(422,detail=str(exc)) from exc
    finally:
        if temp_path:Path(temp_path).unlink(missing_ok=True)
        await file.close()

def main()->int:
    parser=argparse.ArgumentParser(description="Start the local SOVEREIGN offline ASR HTTP API.")
    parser.add_argument("--host",default="127.0.0.1",help="Localhost by default; use 0.0.0.0 only inside a container.")
    parser.add_argument("--port",type=int,default=8000)
    args=parser.parse_args()
    if not 1<=args.port<=65535:parser.error("--port must be in [1,65535]")
    try:import uvicorn
    except ImportError:parser.error("Install API dependencies: python -m pip install -r requirements-api.txt")
    uvicorn.run(app,host=args.host,port=args.port,workers=1)
    return 0

if __name__=="__main__":raise SystemExit(main())
