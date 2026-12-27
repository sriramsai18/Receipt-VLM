"""FastAPI service: upload a receipt or invoice (image or PDF), get validated JSON
plus the fields a person should check.

  EXTRACTOR_BACKEND=qwen EXTRACTOR_ADAPTER=<hf-user>/<adapter> uvicorn api.main:app --port 8000
  EXTRACTOR_BACKEND=mock uvicorn api.main:app       # no GPU, fixed answer
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from extractor import __version__
from extractor.backends import make_backend
from extractor.schema import Document

from .service import MAX_UPLOAD_BYTES, ExtractResponse, UploadError, handle_extract, model_name

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["backend"] = make_backend()   # loads the model once, before the first request
    yield
    state.clear()


app = FastAPI(title="Invoice & receipt extractor", version=__version__, lifespan=lifespan,
              description="Qwen2.5-VL-7B + QLoRA. Returns schema-validated JSON and review flags.")


@app.get("/health")
def health():
    if "backend" not in state:
        return JSONResponse({"status": "loading"}, status_code=503)
    return {"status": "ok", "model": model_name(state["backend"])}


@app.get("/v1/schema")
def schema():
    """JSON Schema of the `data` object."""
    return Document.model_json_schema()


@app.post("/v1/extract", response_model=ExtractResponse)
async def extract_document(
    file: UploadFile = File(..., description="JPEG / PNG / WebP / TIFF image or PDF (first page)"),
    include_raw: bool = Query(False, description="include the raw model text"),
    threshold: float | None = Query(None, ge=0.0, le=1.0,
                                    description="flag fields whose confidence is below this"),
):
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    try:
        # generation is blocking GPU work: run it off the event loop
        return await run_in_threadpool(handle_extract, data, file.content_type, file.filename,
                                       state["backend"], threshold, include_raw)
    except UploadError as e:
        raise HTTPException(status_code=e.status, detail=e.detail) from e
