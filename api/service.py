"""Request handling, kept free of FastAPI so it can be tested on its own."""
from __future__ import annotations

import io
import logging
import os
import uuid

from PIL import Image, UnidentifiedImageError

from extractor.backends import extract
from extractor.schema import ExtractionResult

log = logging.getLogger("extractor.api")

MAX_UPLOAD_BYTES = int(float(os.environ.get("EXTRACTOR_MAX_UPLOAD_MB", 10)) * 1024 * 1024)
CONF_THRESHOLD = float(os.environ.get("EXTRACTOR_CONF_THRESHOLD", 0.80))
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "image/tiff", "image/bmp"}


class UploadError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


class ExtractResponse(ExtractionResult):
    request_id: str
    model: str
    timings_ms: dict[str, float]
    n_new_tokens: int
    truncated: bool


def load_upload(data: bytes, content_type: str | None, filename: str | None) -> Image.Image:
    if len(data) > MAX_UPLOAD_BYTES:
        raise UploadError(413, f"file larger than {MAX_UPLOAD_BYTES // 2**20} MB")
    if not data:
        raise UploadError(400, "empty file")
    is_pdf = (content_type == "application/pdf" or (filename or "").lower().endswith(".pdf")
              or data[:5] == b"%PDF-")
    if is_pdf:
        try:
            import pypdfium2 as pdfium
        except ImportError as e:
            raise UploadError(415, "PDF support needs pypdfium2") from e
        try:
            pdf = pdfium.PdfDocument(data)
            return pdf[0].render(scale=2).to_pil()  # first page at 144 dpi
        except Exception as e:
            raise UploadError(415, f"could not read PDF: {e}") from e
    if content_type and content_type not in IMAGE_TYPES and content_type != "application/octet-stream":
        raise UploadError(415, f"unsupported content type {content_type}")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        return img
    except (UnidentifiedImageError, OSError) as e:
        raise UploadError(415, "not a readable image") from e


def model_name(backend) -> str:
    if backend.name == "mock":
        return "mock"
    cfg = backend.cfg
    return cfg.model_id + (f" + {cfg.adapter}" if cfg.adapter else "") + f" [{cfg.mode}]"


def handle_extract(data: bytes, content_type: str | None, filename: str | None, backend,
                   threshold: float | None = None, include_raw: bool = False) -> ExtractResponse:
    img = load_upload(data, content_type, filename)
    timed = extract(img, backend, threshold=CONF_THRESHOLD if threshold is None else threshold,
                    keep_raw=include_raw)
    resp = ExtractResponse(**timed.result.model_dump(), request_id=uuid.uuid4().hex[:12],
                           model=model_name(backend), timings_ms=timed.timings_ms,
                           n_new_tokens=timed.n_new_tokens, truncated=timed.truncated)
    log.info("extract id=%s valid=%s review=%s flags=%d tokens=%d total_ms=%.0f",
             resp.request_id, resp.schema_valid, resp.needs_review, len(resp.flags),
             resp.n_new_tokens, resp.timings_ms["total"])
    return resp
