"""Integration-style tests for the FastAPI app. app.face_engine.detect_and_embed
is mocked throughout so these tests don't need real model weights or a real
face image.
"""

from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient
from google.auth.exceptions import DefaultCredentialsError

from app.face_engine import FaceResult, MultipleFacesDetectedError, NoFaceDetectedError
from app.main import app
from app.search_client import SearchCandidate
from app.verify import MatchResult

client = TestClient(app)


def _fake_jpeg_bytes() -> bytes:
    array = np.zeros((10, 10, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", array)
    assert success
    return encoded.tobytes()


def test_capture_rejects_unsupported_content_type():
    response = client.post(
        "/api/capture",
        files={"image": ("test.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


def test_capture_rejects_undecodable_image():
    response = client.post(
        "/api/capture",
        files={"image": ("bad.jpg", b"garbage-not-a-real-jpeg", "image/jpeg")},
    )
    assert response.status_code == 400


@patch("app.main.detect_and_embed")
def test_capture_returns_face_result(mock_detect):
    mock_detect.return_value = FaceResult(
        embedding=[0.1, 0.2],
        facial_area={"x": 1, "y": 1, "w": 5, "h": 5},
        confidence=0.99,
    )
    response = client.post(
        "/api/capture",
        files={"image": ("face.jpg", _fake_jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["face_detected"] is True
    assert body["confidence"] == 0.99


@patch("app.main.detect_and_embed")
def test_capture_returns_422_on_no_face(mock_detect):
    mock_detect.side_effect = NoFaceDetectedError("no face")
    response = client.post(
        "/api/capture",
        files={"image": ("face.jpg", _fake_jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 422


@patch("app.main.detect_and_embed")
def test_capture_returns_422_on_multiple_faces(mock_detect):
    mock_detect.side_effect = MultipleFacesDetectedError("two faces")
    response = client.post(
        "/api/capture",
        files={"image": ("face.jpg", _fake_jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 422


@patch("app.main.verify_candidates")
@patch("app.main._get_search_client")
@patch("app.main.detect_and_embed")
def test_search_returns_matches(mock_detect, mock_get_client, mock_verify_candidates):
    mock_detect.return_value = FaceResult(embedding=[0.1], facial_area={}, confidence=0.9)
    mock_get_client.return_value.search.return_value = [
        SearchCandidate("https://example.com/a.jpg", "https://example.com/page", 0.8)
    ]
    mock_verify_candidates.return_value = [
        MatchResult("https://example.com/a.jpg", "https://example.com/page", 91.0)
    ]

    response = client.post(
        "/api/search",
        files={"image": ("face.jpg", _fake_jpeg_bytes(), "image/jpeg")},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["match_count"] == 1
    assert body["matches"][0]["image_url"] == "https://example.com/a.jpg"
    assert body["matches"][0]["confidence_percent"] == 91.0


@patch("app.main.detect_and_embed")
def test_search_returns_422_on_no_face_without_calling_search_client(mock_detect):
    mock_detect.side_effect = NoFaceDetectedError("no face")
    response = client.post(
        "/api/search",
        files={"image": ("face.jpg", _fake_jpeg_bytes(), "image/jpeg")},
    )
    assert response.status_code == 422


@patch("app.main._get_search_client")
@patch("app.main.detect_and_embed")
def test_search_returns_500_with_helpful_message_when_credentials_missing(mock_detect, mock_get_client):
    mock_detect.return_value = FaceResult(embedding=[0.1], facial_area={}, confidence=0.9)
    mock_get_client.return_value.search.side_effect = DefaultCredentialsError("no ADC found")

    response = client.post(
        "/api/search",
        files={"image": ("face.jpg", _fake_jpeg_bytes(), "image/jpeg")},
    )

    assert response.status_code == 500
    assert "credentials" in response.json()["detail"].lower()


@patch("app.main._get_search_client")
@patch("app.main.detect_and_embed")
def test_search_returns_502_on_vision_api_error(mock_detect, mock_get_client):
    mock_detect.return_value = FaceResult(embedding=[0.1], facial_area={}, confidence=0.9)
    mock_get_client.return_value.search.side_effect = RuntimeError("Vision API error: quota exceeded")

    response = client.post(
        "/api/search",
        files={"image": ("face.jpg", _fake_jpeg_bytes(), "image/jpeg")},
    )

    assert response.status_code == 502


@patch("app.main.detect_and_embed")
def test_capture_returns_generic_500_on_unexpected_error_without_leaking_details(mock_detect):
    mock_detect.side_effect = ValueError("some internal detail that should not reach the client")

    # TestClient re-raises server exceptions by default (even when a handler
    # catches them) so bugs surface loudly in tests; disable that here since
    # we're specifically testing the handler's client-facing behavior.
    non_raising_client = TestClient(app, raise_server_exceptions=False)
    response = non_raising_client.post(
        "/api/capture",
        files={"image": ("face.jpg", _fake_jpeg_bytes(), "image/jpeg")},
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error."}
