"""HTTP-level tests; run where fastapi + httpx are installed (CI, requirements/dev.txt)."""
import io
import os

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
os.environ["EXTRACTOR_BACKEND"] = "mock"

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from api.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (500, 1000), "white").save(buf, format="JPEG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model"] == "mock"


def test_extract(client):
    r = client.post("/v1/extract", files={"file": ("r.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["schema_valid"] and not body["needs_review"]
    assert body["data"]["line_items"][0]["amount"] == 9
    assert body["raw_output"] is None


def test_extract_threshold_and_raw(client):
    r = client.post("/v1/extract?threshold=0.99&include_raw=true",
                    files={"file": ("r.jpg", _jpeg(), "image/jpeg")})
    body = r.json()
    assert body["needs_review"] and body["raw_output"]
    assert all(f["reason"] == "low_confidence" for f in body["flags"])


def test_rejects_text(client):
    r = client.post("/v1/extract", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_schema_endpoint(client):
    assert "line_items" in client.get("/v1/schema").json()["properties"]
