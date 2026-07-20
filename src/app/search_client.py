"""Reverse-image-search client abstraction.

Google Cloud Vision's Web Detection feature is the default provider. The
interface exists so another provider (e.g. TinEye) can be swapped in later
without touching callers.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class SearchCandidate:
    image_url: str
    source_page_url: str | None
    match_score: float | None  # provider-reported visual-match score, not a face-confidence score


class ReverseImageSearchClient(ABC):
    @abstractmethod
    def search(self, image_bytes: bytes) -> list[SearchCandidate]:
        """Return candidate images that visually match the given image."""


def _candidates_from_web_detection(detection: Any) -> list[SearchCandidate]:
    """Flatten a Vision API WebDetection annotation into SearchCandidates.

    Takes any object with the WebDetection attribute shape (duck-typed) so
    this can be unit tested with a plain stub, without needing the real
    google-cloud-vision package installed.
    """
    candidates: list[SearchCandidate] = []

    for match in detection.full_matching_images:
        candidates.append(SearchCandidate(image_url=match.url, source_page_url=None, match_score=match.score))
    for match in detection.partial_matching_images:
        candidates.append(SearchCandidate(image_url=match.url, source_page_url=None, match_score=match.score))
    for match in detection.visually_similar_images:
        candidates.append(SearchCandidate(image_url=match.url, source_page_url=None, match_score=match.score))

    for page in detection.pages_with_matching_images:
        for match in page.full_matching_images:
            candidates.append(SearchCandidate(image_url=match.url, source_page_url=page.url, match_score=match.score))
        for match in page.partial_matching_images:
            candidates.append(SearchCandidate(image_url=match.url, source_page_url=page.url, match_score=match.score))

    return candidates


class GoogleVisionWebDetectionClient(ReverseImageSearchClient):
    def __init__(self) -> None:
        from google.cloud import vision  # imported lazily so this module doesn't require GCP creds to import

        self._vision = vision
        self._client = vision.ImageAnnotatorClient()

    def search(self, image_bytes: bytes) -> list[SearchCandidate]:
        image = self._vision.Image(content=image_bytes)
        response = self._client.web_detection(image=image)

        if response.error.message:
            raise RuntimeError(f"Vision API error: {response.error.message}")

        return _candidates_from_web_detection(response.web_detection)
