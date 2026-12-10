import os
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager

from fastembed import TextEmbedding
from qdrant_client import QdrantClient

from .chunking import byte_encoding, chunk_document
from .models import Chunk, DocumentBundle, RagRequest
from .qdrant import QdrantIndex

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_COLLECTION = "slcm_docs_bge_small_en_v1_5"


@contextmanager
def open_local_index(collection_name: str | None = None) -> Iterator[QdrantIndex]:
    model = TextEmbedding(model_name=EMBEDDING_MODEL)

    def embed(texts: list[str]) -> tuple[list[list[float]], None]:
        return [vector.tolist() for vector in model.embed(texts)], None

    with closing(
        QdrantClient(url=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"), timeout=10)
    ) as client:
        yield QdrantIndex(
            client,
            collection_name or os.getenv("QDRANT_LOCAL_COLLECTION", DEFAULT_COLLECTION),
            EMBEDDING_MODEL,
            384,
            embed,
            chunking="utf8-window-v1",
        )


def chunk_local_bundles(bundles: Sequence[DocumentBundle]) -> list[Chunk]:
    encoding = byte_encoding()
    chunks = []
    for bundle in bundles:
        bundle_chunks = chunk_document(bundle, encoding)
        if not bundle_chunks:
            raise ValueError(
                f"Document bundle {bundle.document_id} contains no usable text."
            )
        chunks.extend(bundle_chunks)
    return chunks


def retrieve_local(
    bundles: Sequence[DocumentBundle], request: RagRequest
) -> list[Chunk]:
    chunks = chunk_local_bundles(bundles)

    with open_local_index() as index:
        if chunks:
            index.upsert(chunks)
        matches, _ = index.search(
            request.question, request.eligible_documents, request.filters, limit=6
        )
    return matches
