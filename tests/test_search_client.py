"""Unit tests for search_client's response-parsing logic.

Uses a plain stub object shaped like a Vision API WebDetection annotation,
so these tests don't need the google-cloud-vision package installed or any
network/credentials.
"""

from types import SimpleNamespace

from app.search_client import SearchCandidate, _candidates_from_web_detection


def _image(url: str, score: float) -> SimpleNamespace:
    return SimpleNamespace(url=url, score=score)


def test_candidates_from_web_detection_flattens_all_categories():
    page = SimpleNamespace(
        url="https://example.com/page",
        full_matching_images=[_image("https://example.com/full-on-page.jpg", 0.9)],
        partial_matching_images=[_image("https://example.com/partial-on-page.jpg", 0.7)],
    )
    detection = SimpleNamespace(
        full_matching_images=[_image("https://example.com/full.jpg", 0.95)],
        partial_matching_images=[_image("https://example.com/partial.jpg", 0.6)],
        visually_similar_images=[_image("https://example.com/similar.jpg", 0.4)],
        pages_with_matching_images=[page],
    )

    candidates = _candidates_from_web_detection(detection)

    assert SearchCandidate("https://example.com/full.jpg", None, 0.95) in candidates
    assert SearchCandidate("https://example.com/partial.jpg", None, 0.6) in candidates
    assert SearchCandidate("https://example.com/similar.jpg", None, 0.4) in candidates
    assert SearchCandidate("https://example.com/full-on-page.jpg", "https://example.com/page", 0.9) in candidates
    assert SearchCandidate("https://example.com/partial-on-page.jpg", "https://example.com/page", 0.7) in candidates
    assert len(candidates) == 5


def test_candidates_from_web_detection_handles_no_matches():
    detection = SimpleNamespace(
        full_matching_images=[],
        partial_matching_images=[],
        visually_similar_images=[],
        pages_with_matching_images=[],
    )

    assert _candidates_from_web_detection(detection) == []
