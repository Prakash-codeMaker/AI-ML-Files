"""Local HTTP API for SOVEREIGN ASR.

The server is intended for localhost development. It keeps uploaded audio in a
temporary file for the duration of one request and deletes it immediately
after transcription. It does not persist recordings or log transcript content.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel

from .engine import (
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_REVISION,
    LANGUAGE_NAMES,
    SovereignASR,
)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
ALLOWED_SUFFIXES = {".wav", ".flac", ".ogg"}


class HealthResponse(BaseModel):
    status: str
    model_id: str
    model_revision: str
    loaded: bool
    supported_languages: int


def create_app(
    recognizer: Any | None = None,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    revision: str = DEFAULT_MODEL_REVISION,
    device: str = "auto",
    decoder: str = "ctc",
) -> FastAPI:
    """Create the API app. Tests can inject a fake recognizer."""
    app = FastAPI(
        title="SOVEREIGN ASR Local API",
        version="0.1.0",
        description=(
            "Local, offline-capable transcription. Uploaded audio is held in a "
            "temporary file and deleted after each request."
        ),
    )
    app.state.recognizer = recognizer
    app.state.model_id = model_id
    app.state.revision = revision
    app.state.device = device
    app.state.decoder = decoder

    def get_recognizer() -> Any:
        if app.state.recognizer is None:
            app.state.recognizer = SovereignASR(
                model_id=app.state.model_id,
                revision=app.state.revision,
                device=app.state.device,
                decoder=app.state.decoder,
            )
        return app.state.recognizer

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        page = Path(__file__).parent / "static" / "index.html"
        if not page.is_file():
            raise HTTPException(status_code=500, detail="Local browser interface is missing.")
        return HTMLResponse(page.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            model_id=app.state.model_id,
            model_revision=app.state.revision,
            loaded=app.state.recognizer is not None,
            supported_languages=len(LANGUAGE_NAMES),
        )

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{
                "id": app.state.model_id,
                "object": "model",
                "owned_by": "SOVEREIGN ASR (wrapper around third-party model)",
            }],
        }

    @app.post("/v1/audio/transcriptions")
    async def transcriptions(
        file: UploadFile = File(...),
        language: str = Form(...),
        response_format: str = Form("json"),
        decoder_override: str | None = Form(None, alias="decoder"),
    ) -> Any:
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise HTTPException(
                status_code=415,
                detail="Supported uploads: WAV, FLAC or OGG. Convert other formats with ffmpeg.",
            )
        if response_format not in {"json", "text"}:
            raise HTTPException(
                status_code=400,
                detail="response_format must be 'json' or 'text'.",
            )
        if decoder_override not in {None, "", "ctc", "rnnt"}:
            raise HTTPException(status_code=400, detail="decoder must be ctc or rnnt.")

        payload = await file.read(MAX_UPLOAD_BYTES + 1)
        if not payload:
            raise HTTPException(status_code=400, detail="Uploaded audio is empty.")
        if len(payload) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Maximum upload size is 25 MiB.")
        if not language.strip():
            raise HTTPException(status_code=400, detail="language is required.")

        tmp_path: str | None = None
        try:
            # The temporary file is deleted in finally, including on model errors.
            with tempfile.NamedTemporaryFile(
                mode="wb", suffix=suffix, prefix="sovereign-asr-", delete=False
            ) as temp:
                temp.write(payload)
                tmp_path = temp.name
            engine = get_recognizer()
            result = engine.transcribe(
                tmp_path,
                language=language,
                decoder=decoder_override or app.state.decoder,
            )
            if response_format == "text":
                return PlainTextResponse(result.text)
            return result.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except FileNotFoundError:
                    pass
            await file.close()

    return app
