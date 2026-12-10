import os
from contextlib import closing
from uuid import uuid4

import pytest


@pytest.fixture
def qdrant_test_collection():
    from qdrant_client import QdrantClient

    target = os.getenv("SLCM_TEST_QDRANT_URL", ":memory:")
    collection = f"slcm_smoke_{uuid4().hex}"
    with closing(QdrantClient(target, timeout=10)) as client:
        try:
            yield client, collection
        finally:
            if client.collection_exists(collection):
                client.delete_collection(collection)
