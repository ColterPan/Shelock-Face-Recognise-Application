"""FastAPI application entrypoint."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from google.auth.exceptions import DefaultCredentialsError

from app.config import get_settings
from app.face_engine import (
    MultipleFacesDetectedError,
    NoFaceDetectedError,
    detect_and_embed,
)
from app.search_client import GoogleVisionWebDetectionClient
from app.verify import verify_candidates

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Self Face Search")

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024  # 8 MB


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled exception while processing %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


@app.post("/api/capture")
async def capture(image: UploadFile = File(...)) -> dict:
    if image.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported content type: {image.content_type}")

    raw_bytes = await image.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Image too large (max 8 MB).")

    array = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    try:
        result = detect_and_embed(decoded)
    except NoFaceDetectedError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except MultipleFacesDetectedError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    logger.info("Face detected, confidence=%.3f", result.confidence)
    return {
        "face_detected": True,
        "facial_area": result.facial_area,
        "confidence": result.confidence,
    }


@lru_cache
def _get_search_client() -> GoogleVisionWebDetectionClient:
    # Lazily constructed (and cached) so importing this module, and using
    # /api/capture, never requires GCP credentials to be configured.
    return GoogleVisionWebDetectionClient()


@app.post("/api/search")
async def search(image: UploadFile = File(...)) -> dict:
    """Validate exactly one face is present, search the public web for where
    this image already appears, then verify each candidate locally against
    the query face and return ranked, confidence-scored matches.
    """
    if image.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=400, detail=f"Unsupported content type: {image.content_type}")

    raw_bytes = await image.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="Image too large (max 8 MB).")

    array = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if decoded is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    try:
        query_face = detect_and_embed(decoded)
    except NoFaceDetectedError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except MultipleFacesDetectedError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        candidates = _get_search_client().search(raw_bytes)
    except DefaultCredentialsError as exc:
        logger.error("Google Cloud credentials not configured: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=(
                "Google Cloud Vision credentials are not configured. See "
                "docs/architecture.md for setup steps (GOOGLE_APPLICATION_CREDENTIALS in .env)."
            ),
        ) from exc
    except RuntimeError as exc:
        logger.error("Reverse image search failed: %s", exc)
        raise HTTPException(status_code=502, detail="Reverse image search failed. Check server logs.") from exc

    logger.info("Reverse image search returned %d candidates", len(candidates))

    settings = get_settings()
    matches = await verify_candidates(
        candidates,
        query_embedding=query_face.embedding,
        min_confidence_percent=settings.min_confidence_percent,
        max_candidates=settings.max_candidates,
    )
    logger.info("%d candidates verified as matches above threshold", len(matches))

    return {
        "match_count": len(matches),
        "matches": [
            {
                "image_url": m.image_url,
                "source_page_url": m.source_page_url,
                "confidence_percent": m.confidence_percent,
            }
            for m in matches
        ],
    }


# Registered last: an explicit route above always wins over this catch-all,
# but Starlette checks routes in registration order, so this must stay last.
app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
