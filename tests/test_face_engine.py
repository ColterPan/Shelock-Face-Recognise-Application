"""Unit tests for face_engine. deepface.DeepFace.represent is mocked
throughout so these tests run offline and don't need model weights
downloaded or a real face image on disk.
"""

from unittest.mock import patch

import pytest

from app.face_engine import (
    FaceResult,
    MultipleFacesDetectedError,
    NoFaceDetectedError,
    VerifyResult,
    detect_and_embed,
    verify_faces,
)

ONE_FACE = [
    {
        "embedding": [0.1, 0.2, 0.3],
        "facial_area": {"x": 10, "y": 10, "w": 50, "h": 50},
        "face_confidence": 0.98,
    }
]

TWO_FACES = ONE_FACE + [
    {
        "embedding": [0.4, 0.5, 0.6],
        "facial_area": {"x": 100, "y": 100, "w": 40, "h": 40},
        "face_confidence": 0.91,
    }
]


@patch("deepface.DeepFace.represent", return_value=ONE_FACE)
def test_detect_and_embed_returns_face_result(mock_represent):
    result = detect_and_embed("fake/path.jpg")

    assert isinstance(result, FaceResult)
    assert result.embedding == [0.1, 0.2, 0.3]
    assert result.facial_area == {"x": 10, "y": 10, "w": 50, "h": 50}
    assert result.confidence == 0.98
    mock_represent.assert_called_once()


@patch("deepface.DeepFace.represent", return_value=[])
def test_detect_and_embed_raises_on_zero_faces(mock_represent):
    with pytest.raises(NoFaceDetectedError):
        detect_and_embed("fake/path.jpg")


@patch("deepface.DeepFace.represent", return_value=TWO_FACES)
def test_detect_and_embed_raises_on_multiple_faces(mock_represent):
    with pytest.raises(MultipleFacesDetectedError):
        detect_and_embed("fake/path.jpg")


@patch("deepface.DeepFace.represent")
def test_detect_and_embed_wraps_face_not_detected_exception(mock_represent):
    from app.face_engine import _FaceNotDetected

    mock_represent.side_effect = _FaceNotDetected("no face here")

    with pytest.raises(NoFaceDetectedError):
        detect_and_embed("fake/path.jpg")


@patch("deepface.DeepFace.represent", return_value=ONE_FACE)
def test_detect_and_embed_passes_through_model_and_backend_args(mock_represent):
    detect_and_embed("fake/path.jpg", model_name="ArcFace", detector_backend="mtcnn")

    _, kwargs = mock_represent.call_args
    assert kwargs["model_name"] == "ArcFace"
    assert kwargs["detector_backend"] == "mtcnn"
    assert kwargs["enforce_detection"] is True


VERIFY_RESPONSE = {
    "verified": True,
    "distance": 0.12,
    "threshold": 0.30,
    "confidence": 92.5,
}


@patch("deepface.DeepFace.verify", return_value=VERIFY_RESPONSE)
def test_verify_faces_returns_verify_result(mock_verify):
    result = verify_faces([0.1, 0.2, 0.3], "fake/candidate.jpg")

    assert isinstance(result, VerifyResult)
    assert result.verified is True
    assert result.confidence_percent == 92.5
    assert result.distance == 0.12
    assert result.threshold == 0.30
    mock_verify.assert_called_once()


@patch("deepface.DeepFace.verify")
def test_verify_faces_wraps_face_not_detected_exception(mock_verify):
    from app.face_engine import _FaceNotDetected

    mock_verify.side_effect = _FaceNotDetected("no face here")

    with pytest.raises(NoFaceDetectedError):
        verify_faces([0.1, 0.2, 0.3], "fake/candidate.jpg")
