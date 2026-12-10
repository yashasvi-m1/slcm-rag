import os

import pytest
from test_rag import allow, load_bundle

from slcm_rag.models import RagRequest


@pytest.mark.skipif(
    os.getenv("SLCM_RUN_LOCAL_TEST") != "1", reason="FastEmbed model test is opt-in"
)
def test_local_model_ranks_the_expected_source_page_first(
    qdrant_test_collection, monkeypatch
):
    from slcm_rag.local import EMBEDDING_MODEL, retrieve_local

    target = os.getenv("SLCM_TEST_QDRANT_URL")
    if not target:
        pytest.fail(
            "Set SLCM_TEST_QDRANT_URL to the Qdrant server for the local retrieval test."
        )

    client, collection = qdrant_test_collection
    monkeypatch.setenv("QDRANT_URL", target)
    monkeypatch.setenv("QDRANT_LOCAL_COLLECTION", collection)

    guide = load_bundle()
    exams = load_bundle("exam-bundle.json")
    request = RagRequest(
        question="Can I apply for financial aid online?",
        eligible_documents=allow(guide, exams),
    )
    matches = retrieve_local([guide, exams], request)
    assert [match.document_id for match in matches] == [
        guide.document_id,
        exams.document_id,
    ]
    assert matches[0].locator.page == 2
    assert "student portal" in matches[0].excerpt

    request.eligible_documents = allow(exams)
    assert [match.document_id for match in retrieve_local([], request)] == [
        exams.document_id
    ]
    config = client.get_collection(collection).config
    assert config.params.vectors.size == 384
    assert config.metadata["embedding_model"] == EMBEDDING_MODEL
