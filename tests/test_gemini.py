import json

import pytest

from slcm_rag.models import Metrics
from slcm_rag.service import RagError

httpx = pytest.importorskip("httpx")
pytest.importorskip("fastembed")

from slcm_rag.gemini import GEMINI_API_URL, GeminiAnswerProvider  # noqa: E402


def test_gemini_returns_validated_answer_and_usage():
    def respond(request):
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.url.path.endswith("/models/gemini-test:generateContent")
        assert request.url.query == b""
        assert request.headers["x-goog-api-key"] == "fixture-only"
        body = json.loads(request.content)
        assert "tools" not in body
        assert body["systemInstruction"]["parts"][0]["text"] == "test instructions"
        assert body["generationConfig"]["responseMimeType"] == "application/json"
        assert (
            "cited_chunk_ids"
            in body["generationConfig"]["responseJsonSchema"]["required"]
        )
        draft = {
            "status": "answered",
            "answer": "Use the portal.",
            "cited_chunk_ids": ["chunk-id"],
        }
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "STOP",
                        "content": {
                            "parts": [
                                {"text": "Reasoning text", "thought": True},
                                {"text": json.dumps(draft)},
                            ]
                        },
                    }
                ],
                "usageMetadata": {"promptTokenCount": 40, "candidatesTokenCount": 9},
            },
        )

    with httpx.Client(
        base_url=GEMINI_API_URL,
        headers={"x-goog-api-key": "fixture-only"},
        transport=httpx.MockTransport(respond),
    ) as client:
        provider = GeminiAnswerProvider(client, answer_model="gemini-test")
        metrics = Metrics(embedding_model="test", answer_model="gemini-test")
        result = provider.answer("test instructions", "test payload", metrics)
    assert result.cited_chunk_ids == ["chunk-id"]
    assert metrics.token_usage.generation_input_tokens == 40
    assert metrics.token_usage.generation_output_tokens == 9


def test_gemini_quota_errors_do_not_leak_the_provider_response():
    def respond(request):
        return httpx.Response(
            429, json={"error": {"message": "private provider details"}}
        )

    with httpx.Client(
        base_url=GEMINI_API_URL, transport=httpx.MockTransport(respond)
    ) as client:
        provider = GeminiAnswerProvider(client, answer_model="gemini-test")
        metrics = Metrics(embedding_model="test", answer_model="gemini-test")
        with pytest.raises(RagError, match="quota limit reached") as error:
            provider.answer("test instructions", "test payload", metrics)
    assert error.value.code == "provider_error"
    assert "private provider details" not in str(error.value)


def test_gemini_retries_a_service_unavailable_response_once(monkeypatch):
    requests = []

    def respond(request):
        requests.append(request.content)
        return httpx.Response(503)

    monkeypatch.setattr("slcm_rag.gemini.sleep", lambda seconds: None)
    with httpx.Client(
        base_url=GEMINI_API_URL, transport=httpx.MockTransport(respond)
    ) as client:
        provider = GeminiAnswerProvider(client, answer_model="gemini-test")
        metrics = Metrics(embedding_model="test", answer_model="gemini-test")
        with pytest.raises(RagError, match="HTTP 503"):
            provider.answer("test instructions", "test payload", metrics)
    assert len(requests) == 2
    assert requests[0] == requests[1]
