from collections.abc import Callable, Sequence
from functools import wraps
from uuid import UUID

import httpx
from pydantic import ValidationError
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import (
    ApiException,
    ResponseHandlingException,
    UnexpectedResponse,
)

from .models import Chunk, DocumentVersion, RagFilters
from .service import RagError


def _qdrant_call[**P, T](operation: Callable[P, T]) -> Callable[P, T]:
    @wraps(operation)
    def call(*args: P.args, **kwargs: P.kwargs) -> T:
        try:
            return operation(*args, **kwargs)
        except (ApiException, httpx.TransportError) as exc:
            timeout = (
                isinstance(exc, httpx.TimeoutException)
                or (
                    isinstance(exc, ResponseHandlingException)
                    and isinstance(exc.source, httpx.TimeoutException)
                )
                or (
                    isinstance(exc, UnexpectedResponse)
                    and exc.status_code in {408, 504}
                )
            )
            if timeout:
                raise RagError(
                    "provider_timeout", "The vector store timed out."
                ) from exc
            raise RagError(
                "provider_error", "The vector store request failed."
            ) from exc

    return call


class QdrantIndex:
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        embedding_model: str,
        dimensions: int,
        embed: Callable[[list[str]], tuple[list[list[float]], int | None]],
        *,
        chunking: str = "locator-window-v1",
    ):
        self.client = client
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.embed = embed
        self._ensure_collection(dimensions, chunking)

    @_qdrant_call
    def _ensure_collection(self, dimensions: int, chunking: str) -> None:
        expected = models.VectorParams(size=dimensions, distance=models.Distance.COSINE)
        identity = {
            "embedding_model": self.embedding_model,
            "chunking": chunking,
        }
        if not self.client.collection_exists(self.collection_name):
            try:
                self.client.create_collection(
                    self.collection_name, vectors_config=expected, metadata=identity
                )
            except UnexpectedResponse as exc:
                if exc.status_code != 409:
                    raise
        config = self.client.get_collection(self.collection_name).config
        vectors = config.params.vectors
        if (
            not isinstance(vectors, models.VectorParams)
            or vectors.size != dimensions
            or vectors.distance != models.Distance.COSINE
            or not config.metadata
            or any(config.metadata.get(key) != value for key, value in identity.items())
        ):
            raise RagError(
                "provider_error",
                "The Qdrant collection has an incompatible index configuration.",
            )

    @staticmethod
    def _key(document_id: UUID, version: int) -> str:
        return f"{document_id}:{version}"

    @_qdrant_call
    def upsert(self, chunks: Sequence[Chunk]) -> None:
        for start in range(0, len(chunks), 64):
            batch = chunks[start : start + 64]
            vectors, _ = self.embed([chunk.excerpt for chunk in batch])
            points = []
            for chunk, vector in zip(batch, vectors, strict=True):
                payload = chunk.model_dump(mode="json")
                payload["document_version"] = self._key(
                    chunk.document_id, chunk.version
                )
                points.append(
                    models.PointStruct(
                        id=str(chunk.chunk_id), vector=vector, payload=payload
                    )
                )
            self.client.upsert(self.collection_name, points, wait=True)

    @_qdrant_call
    def search(
        self,
        query: str,
        eligible: Sequence[DocumentVersion],
        filters: RagFilters,
        limit: int,
    ) -> tuple[list[Chunk], int | None]:
        if not eligible:
            return [], None
        conditions = [
            models.FieldCondition(
                key="document_version",
                match=models.MatchAny(
                    any=sorted(
                        {self._key(item.document_id, item.version) for item in eligible}
                    )
                ),
            )
        ]
        for name in ("category", "academic_year"):
            value = getattr(filters, name)
            if value is not None:
                conditions.append(
                    models.FieldCondition(
                        key=name, match=models.MatchValue(value=value)
                    )
                )
        if filters.department is not None:
            allowed = sorted({filters.department, "ALL"})
            conditions.append(
                models.FieldCondition(
                    key="department", match=models.MatchAny(any=allowed)
                )
            )

        vectors, token_count = self.embed([query])
        response = self.client.query_points(
            self.collection_name,
            query=vectors[0],
            query_filter=models.Filter(must=conditions),
            limit=limit,
            with_payload=True,
        )
        chunks = []
        try:
            for point in response.points:
                payload = dict(point.payload or {})
                payload.pop("document_version", None)
                chunks.append(Chunk.model_validate(payload))
        except ValidationError as exc:
            raise RagError(
                "provider_error", "The vector store returned an invalid chunk."
            ) from exc
        return chunks, token_count

    @_qdrant_call
    def delete(self, document_id: UUID, version: int) -> None:
        condition = models.FieldCondition(
            key="document_version",
            match=models.MatchValue(value=self._key(document_id, version)),
        )
        self.client.delete(
            self.collection_name, models.Filter(must=[condition]), wait=True
        )
