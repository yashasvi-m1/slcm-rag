import json
import os
from contextlib import closing

import pytest
from test_rag import QUESTION, allow, load_bundle

from slcm_rag.chunking import byte_encoding, chunk_document
from slcm_rag.models import Metrics, RagFilters, RagRequest
from slcm_rag.service import RagError

pytest.importorskip("openai")
pytest.importorskip("qdrant_client")

import httpx  # noqa: E402
from openai import OpenAI  # noqa: E402

from slcm_rag.live import OpenAIProvider, create_live_service  # noqa: E402
from slcm_rag.qdrant import QdrantIndex  # noqa: E402


def test_qdrant_filters_exact_versions_and_documents_before_top_k(
    qdrant_test_collection,
):
    guide = load_bundle()
    updated = guide.model_copy(update={"version": 2})
    memo = load_bundle("conflicting-scholarship-bundle.json")
    client, collection = qdrant_test_collection
    index = QdrantIndex(
        client, collection, "fake", 2, lambda texts: ([[1.0, 0.0] for _ in texts], 12)
    )
    for bundle in (guide, updated, memo, guide):
        index.upsert(chunk_document(bundle, byte_encoding()))
    assert client.count(collection, exact=True).count == 3

    hits, tokens = index.search(
        "scholarship", allow(updated, memo), RagFilters(department="MATH"), 6
    )
    assert tokens == 12
    assert [(chunk.document_id, chunk.version) for chunk in hits] == [
        (updated.document_id, 2)
    ]
    assert index.search("scholarship", [], RagFilters(), 6) == ([], None)
    hits, _ = index.search(
        "scholarship", allow(updated, memo), RagFilters(academic_year="2026-27"), 6
    )
    assert [chunk.document_id for chunk in hits] == [memo.document_id]

    for _ in range(2):
        index.delete(updated.document_id, updated.version)
    assert client.count(collection, exact=True).count == 2
    assert index.search("scholarship", allow(updated), RagFilters(), 6)[0] == []
    with pytest.raises(RagError, match="incompatible index"):
        QdrantIndex(client, collection, "other-model", 2, index.embed)


@pytest.mark.skipif(
    os.getenv("SLCM_RUN_LIVE_TEST") != "1", reason="Paid OpenAI smoke test is opt-in"
)
def test_openai_qdrant_cited_answer(qdrant_test_collection, monkeypatch):
    target = os.getenv("SLCM_TEST_QDRANT_URL")
    if not target or not os.getenv("OPENAI_API_KEY"):
        pytest.fail(
            "Set SLCM_TEST_QDRANT_URL and OPENAI_API_KEY for the paid smoke test."
        )
    client, collection = qdrant_test_collection
    monkeypatch.setenv("QDRANT_URL", target)
    monkeypatch.setenv("QDRANT_COLLECTION", collection)

    guide = load_bundle()
    exams = load_bundle("exam-bundle.json")
    service = create_live_service()
    with service.provider.client, closing(service.index.client):
        for bundle in (guide, exams):
            service.index_document(bundle)
        result = service.answer_question(
            RagRequest(
                question=QUESTION,
                eligible_documents=allow(guide, exams),
            )
        )

    assert client.count(collection, exact=True).count == 2
    assert result.status == "answered"
    assert "student portal" in result.answer.casefold()
    assert [
        (source.document_id, source.version, source.locator.page)
        for source in result.sources
    ] == [(guide.document_id, guide.version, 2)]
    assert result.metrics.token_usage.embedding_input_tokens > 0
    assert result.metrics.token_usage.generation_output_tokens > 0


def test_openai_embedding_orders_results_and_reports_usage():
    def respond(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/embeddings"
        assert body["dimensions"] == 2
        return httpx.Response(
            200,
            json={
                "object": "list",
                "model": "test-model",
                "usage": {"prompt_tokens": 7, "total_tokens": 7},
                "data": [
                    {"object": "embedding", "index": 1, "embedding": [0.0, 1.0]},
                    {"object": "embedding", "index": 0, "embedding": [1.0, 0.0]},
                ],
            },
        )

    with OpenAI(
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    ) as client:
        provider = OpenAIProvider(
            client, embedding_model="test-model", answer_model="test", dimensions=2
        )
        assert provider.embed(["one", "two"]) == ([[1.0, 0.0], [0.0, 1.0]], 7)


def test_openai_timeout_is_a_provider_error():
    def timeout(request):
        raise httpx.ReadTimeout("test timeout", request=request)

    http_client = httpx.Client(transport=httpx.MockTransport(timeout))
    with OpenAI(api_key="test-key", http_client=http_client, max_retries=0) as client:
        provider = OpenAIProvider(client, embedding_model="test", answer_model="test")
        with pytest.raises(RagError) as error:
            provider.embed(["test"])
        assert error.value.code == "provider_timeout"


def test_openai_structured_answer_preserves_opaque_citation_ids_and_token_usage():
    def respond(request):
        body = json.loads(request.content)
        assert request.url.path == "/v1/responses"
        assert body["max_output_tokens"] == 600
        assert body["store"] is False
        assert body["text"]["format"]["strict"] is True
        return httpx.Response(
            200,
            json={
                "id": "resp_test",
                "object": "response",
                "status": "completed",
                "created_at": 1.0,
                "model": "test-model",
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
                "usage": {
                    "input_tokens": 21,
                    "output_tokens": 9,
                    "total_tokens": 30,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "id": "msg_test",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "annotations": [],
                                "text": json.dumps(
                                    {
                                        "status": "answered",
                                        "answer": "Example.",
                                        "cited_chunk_ids": ["chunk-id"],
                                    }
                                ),
                            }
                        ],
                    }
                ],
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(respond))
    with OpenAI(api_key="test-key", http_client=http_client) as client:
        provider = OpenAIProvider(
            client, embedding_model="test", answer_model="test-model"
        )
        metrics = Metrics(embedding_model="test", answer_model="test-model")
        assert provider.answer(
            "test instructions", "test payload", metrics
        ).cited_chunk_ids == ["chunk-id"]
        assert metrics.token_usage.generation_input_tokens == 21
        assert metrics.token_usage.generation_output_tokens == 9
