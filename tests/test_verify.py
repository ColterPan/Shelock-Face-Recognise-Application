"""Unit tests for the candidate verification pipeline. HTTP downloads and
face_engine.verify_faces are mocked throughout, so these tests run offline
and don't need model weights or real network access.
"""

from unittest.mock import AsyncMock, patch

import cv2
import numpy as np
import pytest

from app.face_engine import NoFaceDetectedError, VerifyResult
from app.search_client import SearchCandidate
from app.verify import verify_candidates


def _fake_jpeg_bytes() -> bytes:
    array = np.zeros((10, 10, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", array)
    assert success
    return encoded.tobytes()


class _FakeResponse:
    def __init__(self, content: bytes, content_type: str = "image/jpeg") -> None:
        self.content = content
        self.headers = {"content-type": content_type}

    def raise_for_status(self) -> None:
        pass


@pytest.mark.asyncio
@patch("app.verify.verify_faces")
@patch("httpx.AsyncClient.get", new_callable=AsyncMock)
async def test_verify_candidates_keeps_high_confidence_match(mock_get, mock_verify_faces):
    mock_get.return_value = _FakeResponse(_fake_jpeg_bytes())
    mock_verify_faces.return_value = VerifyResult(
        verified=True, confidence_percent=90.0, distance=0.1, threshold=0.3
    )

    candidates = [SearchCandidate("https://example.com/a.jpg", "https://example.com/page", 0.9)]
    matches = await verify_candidates(candidates, query_embedding=[0.1, 0.2], min_confidence_percent=75.0)

    assert len(matches) == 1
    assert matches[0].confidence_percent == 90.0
    assert matches[0].image_url == "https://example.com/a.jpg"


@pytest.mark.asyncio
@patch("app.verify.verify_faces")
@patch("httpx.AsyncClient.get", new_callable=AsyncMock)
async def test_verify_candidates_drops_low_confidence_match(mock_get, mock_verify_faces):
    mock_get.return_value = _FakeResponse(_fake_jpeg_bytes())
    mock_verify_faces.return_value = VerifyResult(
        verified=False, confidence_percent=40.0, distance=0.8, threshold=0.3
    )

    candidates = [SearchCandidate("https://example.com/a.jpg", None, 0.9)]
    matches = await verify_candidates(candidates, query_embedding=[0.1, 0.2], min_confidence_percent=75.0)

    assert matches == []


@pytest.mark.asyncio
@patch("app.verify.verify_faces")
@patch("httpx.AsyncClient.get", new_callable=AsyncMock)
async def test_verify_candidates_drops_candidate_with_no_face(mock_get, mock_verify_faces):
    mock_get.return_value = _FakeResponse(_fake_jpeg_bytes())
    mock_verify_faces.side_effect = NoFaceDetectedError("no face")

    candidates = [SearchCandidate("https://example.com/a.jpg", None, 0.9)]
    matches = await verify_candidates(candidates, query_embedding=[0.1, 0.2])

    assert matches == []


@pytest.mark.asyncio
@patch("httpx.AsyncClient.get", new_callable=AsyncMock)
async def test_verify_candidates_drops_non_image_content_type(mock_get):
    mock_get.return_value = _FakeResponse(b"<html>not an image</html>", content_type="text/html")

    candidates = [SearchCandidate("https://example.com/a.html", None, 0.9)]
    matches = await verify_candidates(candidates, query_embedding=[0.1, 0.2])

    assert matches == []


@pytest.mark.asyncio
@patch("app.verify.verify_faces")
@patch("httpx.AsyncClient.get", new_callable=AsyncMock)
async def test_verify_candidates_sorts_by_confidence_descending(mock_get, mock_verify_faces):
    mock_get.return_value = _FakeResponse(_fake_jpeg_bytes())
    mock_verify_faces.side_effect = [
        VerifyResult(verified=True, confidence_percent=80.0, distance=0.2, threshold=0.3),
        VerifyResult(verified=True, confidence_percent=95.0, distance=0.05, threshold=0.3),
    ]

    candidates = [
        SearchCandidate("https://example.com/lower.jpg", None, 0.5),
        SearchCandidate("https://example.com/higher.jpg", None, 0.9),
    ]
    matches = await verify_candidates(candidates, query_embedding=[0.1, 0.2], min_confidence_percent=50.0)

    assert [m.image_url for m in matches] == [
        "https://example.com/higher.jpg",
        "https://example.com/lower.jpg",
    ]
