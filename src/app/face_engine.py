"""Local face detection and embedding, wrapping deepface.

No image or embedding produced here is ever persisted by this module — that
constraint is enforced by callers (nothing is written to disk/DB), not by
this module itself.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# deepface's own logger prints emoji (e.g. weight-download progress messages),
# which raises UnicodeEncodeError on Windows consoles stuck on the legacy
# 'charmap' codepage instead of UTF-8. Reconfigure before deepface ever logs.
for _stream in (sys.stdout, sys.stderr):
    if getattr(_stream, "encoding", "").lower() != "utf-8":
        _stream.reconfigure(encoding="utf-8", errors="replace")

# deepface's internal exception module path has moved before across versions,
# so fall back to a plain ValueError if it's ever renamed/removed again.
try:
    from deepface.modules.exceptions import FaceNotDetected as _FaceNotDetected
except ImportError:
    _FaceNotDetected = ValueError

# Facenet512 gives noticeably better accuracy than the VGG-Face default for
# roughly the same inference cost; opencv is the lightest detector backend
# and needs no extra model download.
DEFAULT_MODEL_NAME = "Facenet512"
DEFAULT_DETECTOR_BACKEND = "opencv"


class NoFaceDetectedError(Exception):
    """Raised when zero faces are found in an image."""


class MultipleFacesDetectedError(Exception):
    """Raised when more than one face is found where exactly one is required."""


@dataclass
class FaceResult:
    embedding: list[float]
    facial_area: dict[str, Any]
    confidence: float


def detect_and_embed(
    image_path_or_array: Any,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    detector_backend: str = DEFAULT_DETECTOR_BACKEND,
) -> FaceResult:
    """Detect exactly one face in an image and return its embedding.

    Args:
        image_path_or_array: a file path, or an image already loaded as a
            numpy array (BGR, as deepface/opencv expect).
        model_name: deepface embedding model to use.
        detector_backend: deepface face detector backend to use.

    Raises:
        NoFaceDetectedError: no face was found in the image.
        MultipleFacesDetectedError: more than one face was found.
    """
    from deepface import DeepFace  # imported lazily: deepface pulls in TensorFlow at import time

    try:
        results = DeepFace.represent(
            img_path=image_path_or_array,
            model_name=model_name,
            detector_backend=detector_backend,
            enforce_detection=True,
        )
    except _FaceNotDetected as exc:
        raise NoFaceDetectedError(
            "No face detected in the image. Make sure your face is clearly visible and well-lit."
        ) from exc

    if len(results) == 0:
        raise NoFaceDetectedError(
            "No face detected in the image. Make sure your face is clearly visible and well-lit."
        )
    if len(results) > 1:
        raise MultipleFacesDetectedError(
            f"Found {len(results)} faces; this tool needs exactly one face per image."
        )

    face = results[0]
    return FaceResult(
        embedding=face["embedding"],
        facial_area=face["facial_area"],
        confidence=face["face_confidence"],
    )


@dataclass
class VerifyResult:
    verified: bool
    confidence_percent: float
    distance: float
    threshold: float


def verify_faces(
    image1: Any,
    image2: Any,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    detector_backend: str = DEFAULT_DETECTOR_BACKEND,
) -> VerifyResult:
    """Compare two faces and return deepface's own confidence that they're
    the same person.

    Either argument may be a file path, an image array, or a precomputed
    embedding (list[float]) — deepface skips re-detection for the embedding
    case, which matters here since the query face is embedded once and
    compared against many candidates.

    Raises:
        NoFaceDetectedError: no face was found in an image argument (not
            raised if that argument is already a precomputed embedding).
    """
    from deepface import DeepFace  # imported lazily: deepface pulls in TensorFlow at import time

    try:
        result = DeepFace.verify(
            img1_path=image1,
            img2_path=image2,
            model_name=model_name,
            detector_backend=detector_backend,
            distance_metric="cosine",
            enforce_detection=True,
        )
    except _FaceNotDetected as exc:
        raise NoFaceDetectedError(
            "No face detected in one of the images being compared."
        ) from exc

    return VerifyResult(
        verified=result["verified"],
        confidence_percent=result["confidence"],
        distance=result["distance"],
        threshold=result["threshold"],
    )
