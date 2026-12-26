"""Tests for the main FastAPI application."""

import warnings

import pytest
from fastapi.testclient import TestClient

from app.identification import FeatureStore
from app.main import app
from tests.test_identification import _SAL_OTHER, _SAL_SPOTS, _png_bytes, _salamander

# Suppress httpx deprecation warning about 'app' shortcut
warnings.filterwarnings("ignore", category=DeprecationWarning, module="httpx")

client = TestClient(app)


def test_health_endpoint():
    """Test the health check endpoint."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "yolo_loaded" in data
    assert "version" in data


def test_root_endpoint():
    """Test the root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_model_info_endpoint():
    """Test the model info endpoint."""
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "detection" in data
    assert "segmentation" in data
    assert "loaded" in data["detection"]
    assert "loaded" in data["segmentation"]


@pytest.mark.asyncio
async def test_crop_salamander_missing_file():
    """Test crop endpoint without a file."""
    response = client.post("/crop-salamander")
    assert response.status_code == 422  # Validation error


@pytest.mark.asyncio
async def test_crop_salamander_invalid_confidence():
    """Test crop endpoint with invalid confidence value."""
    response = client.post("/crop-salamander?confidence=2.0")
    assert response.status_code == 422  # Validation error (confidence > 1.0)


def test_verify_urls_rejects_disallowed_host():
    """Only allow-listed image hosts may be fetched (no open proxy)."""
    with TestClient(app) as c:  # runs lifespan so the verifier/feature store exist
        response = c.post(
            "/verify-urls",
            json={
                "query_url": "https://evil.example.com/q.jpg",
                "candidate_urls": ["https://pub-x.r2.dev/c.jpg"],
            },
        )
    assert response.status_code == 400


def test_verify_urls_requires_candidates():
    response = client.post(
        "/verify-urls", json={"query_url": "https://pub-x.r2.dev/q.jpg", "candidate_urls": []}
    )
    assert response.status_code == 422


def test_verify_urls_returns_a_spot_score_per_candidate(monkeypatch):
    """Scores follow candidate_index (results are sorted), and never set is_same."""
    images = {
        "q": _salamander(_SAL_SPOTS, bend=0.0),
        "other": _salamander(_SAL_OTHER, bend=0.9),
        "same": _salamander(_SAL_SPOTS, bend=0.9),
    }

    def fake_download(_store, url):
        if "missing" in url:
            raise OSError("404")
        return _png_bytes(images[url.rsplit("/", 1)[1]])

    monkeypatch.setattr(FeatureStore, "_download", fake_download)
    with TestClient(app) as c:
        response = c.post(
            "/verify-urls",
            json={
                "query_url": "https://pub-x.r2.dev/q",
                "candidate_urls": [
                    f"https://pub-x.r2.dev/{n}" for n in ("other", "missing", "same")
                ],
            },
        )
    assert response.status_code == 200
    scores = {r["candidate_index"]: r["spot_score"] for r in response.json()["results"]}
    assert scores[1] == 0.0
    assert scores[2] > scores[0] > 0.0
