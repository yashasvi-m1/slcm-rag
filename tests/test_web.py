from contextlib import contextmanager

import httpx
import pytest

pytest.importorskip("fastapi")

from backend.main import app  # noqa: E402
from slcm_rag.demo import create_demo_service  # noqa: E402

QUESTION = "Where do I submit a scholarship application?"


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(anyio_backend, monkeypatch):
    monkeypatch.setenv("SLCM_RAG_MODE", "demo")
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api,
    ):
        yield api


@pytest.mark.anyio
async def test_scholarship_api_answers_with_citation_and_uses_recent_history(client):
    health = await client.get("/api/v1/health")
    assert health.json() == {"status": "ok", "mode": "demo"}
    response = await client.post("/api/v1/ask", json={"question": QUESTION})
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "answered"
    assert "through the student portal" in result["answer"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["title"] == "Synthetic Scholarship Guide"
    assert result["sources"][0]["locator"]["page"] == 2

    follow_up = await client.post(
        "/api/v1/ask",
        json={
            "question": "Where do I submit it?",
            "history": [
                {"role": "user", "content": QUESTION},
                {"role": "assistant", "content": result["answer"]},
            ],
        },
    )
    assert follow_up.status_code == 200
    assert follow_up.json()["answer"] == result["answer"]


@pytest.mark.anyio
async def test_scholarship_api_distinguishes_missing_evidence_from_invalid_input(client):
    response = await client.post("/api/v1/ask", json={"question": "When does the gym open?"})
    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_evidence"
    assert response.json()["sources"] == []
    invalid = await client.post("/api/v1/ask", json={"question": "  "})
    assert invalid.status_code == 422


@pytest.mark.anyio
async def test_gemini_mode_opens_the_configured_service_for_the_app_lifespan(monkeypatch):
    monkeypatch.setenv("SLCM_RAG_MODE", "gemini")
    monkeypatch.setenv("QDRANT_LOCAL_COLLECTION", "test_scholarship_web")
    service_events = []

    @contextmanager
    def open_test_service(*, collection_name):
        service_events.append(collection_name)
        yield create_demo_service()
        service_events.append("closed")

    monkeypatch.setattr("slcm_rag.gemini.open_gemini_service", open_test_service)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as api,
    ):
        health = await api.get("/api/v1/health")
        assert health.json() == {"status": "ok", "mode": "gemini"}
        response = await api.post("/api/v1/ask", json={"question": QUESTION})
        assert response.status_code == 200
        assert response.json()["sources"][0]["locator"]["page"] == 2
    assert service_events == ["test_scholarship_web", "closed"]
