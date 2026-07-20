"""Candidate verification: download each reverse-image-search candidate and
score it against the query face using deepface's own confidence metric.

Nothing here is persisted — downloaded candidate bytes and their embeddings
exist only for the duration of a single search request.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

import cv2
import httpx
import numpy as np
from numpy.typing import NDArray

from app.face_engine import MultipleFacesDetectedError, NoFaceDetectedError, verify_faces
from app.search_client import SearchCandidate

logger = logging.getLogger(__name__)

DOWNLOAD_TIMEOUT_SECONDS = 10.0
MAX_DOWNLOAD_BYTES = 8 * 1024 * 1024
MAX_CONCURRENT_DOWNLOADS = 8


@dataclass
class MatchResult:
    image_url: str
    source_page_url: str | None
    confidence_percent: float


async def _download_image(client: httpx.AsyncClient, url: str) -> bytes | None:
    try:
        response = await client.get(url, timeout=DOWNLOAD_TIMEOUT_SECONDS, follow_redirects=True)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Failed to download candidate image %s: %s", url, exc)
        return None

    content_type = response.headers.get("content-type", "")
    if not content_type.startswith("image/"):
        logger.warning("Candidate %s is not an image (content-type=%s)", url, content_type)
        return None

    if len(response.content) > MAX_DOWNLOAD_BYTES:
        logger.warning("Candidate %s exceeds max download size", url)
        return None

    return response.content


def _decode_image(raw_bytes: bytes) -> NDArray[np.uint8] | None:
    array = np.frombuffer(raw_bytes, dtype=np.uint8)
    return cv2.imdecode(array, cv2.IMREAD_COLOR)


async def _verify_one(
    client: httpx.AsyncClient,
    candidate: SearchCandidate,
    query_embedding: list[float],
    semaphore: asyncio.Semaphore,
) -> MatchResult | None:
    async with semaphore:
        raw_bytes = await _download_image(client, candidate.image_url)

    if raw_bytes is None:
        return None

    decoded = _decode_image(raw_bytes)
    if decoded is None:
        logger.warning("Could not decode candidate image %s", candidate.image_url)
        return None

    try:
        # verify_faces runs the (synchronous, CPU-bound) face model, so push it
        # to a worker thread rather than blocking the event loop.
        result = await asyncio.to_thread(verify_faces, query_embedding, decoded)
    except (NoFaceDetectedError, MultipleFacesDetectedError):
        return None

    return MatchResult(
        image_url=candidate.image_url,
        source_page_url=candidate.source_page_url,
        confidence_percent=result.confidence_percent,
    )


async def verify_candidates(
    candidates: list[SearchCandidate],
    query_embedding: list[float],
    *,
    min_confidence_percent: float = 75.0,
    max_candidates: int = 25,
) -> list[MatchResult]:
    """Download, verify, and rank candidates by confidence.

    Candidates with no downloadable/decodable image, no detectable face, or
    confidence below min_confidence_percent are dropped. The rest are sorted
    by confidence, highest first.
    """
    trimmed = candidates[:max_candidates]
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_DOWNLOADS)

    async with httpx.AsyncClient() as client:
        tasks = [_verify_one(client, candidate, query_embedding, semaphore) for candidate in trimmed]
        results = await asyncio.gather(*tasks)

    matches = [r for r in results if r is not None and r.confidence_percent >= min_confidence_percent]
    matches.sort(key=lambda m: m.confidence_percent, reverse=True)
    return matches
