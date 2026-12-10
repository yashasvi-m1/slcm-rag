import re
from collections.abc import Sequence
from time import perf_counter
from typing import Literal, Protocol
from uuid import UUID

from tiktoken import Encoding

from .chunking import chunk_document
from .models import (
    AnswerDraft,
    Chunk,
    DeleteResult,
    DocumentBundle,
    DocumentVersion,
    IndexResult,
    Metrics,
    QueryDraft,
    RagFilters,
    RagRequest,
    RagResult,
    Source,
    TokenUsage,
)
from .prompts import (
    ANSWER_INSTRUCTIONS,
    REWRITE_INSTRUCTIONS,
    answer_payload,
    rewrite_payload,
)

NO_EVIDENCE = "I could not find this information in the available documents."
CLARIFY = "Could you clarify which policy you are asking about?"
ANSWER_LINK = re.compile(r"(?:https?://|www\.|\]\s*\()", re.IGNORECASE)


class RagError(RuntimeError):
    def __init__(
        self,
        code: Literal["provider_error", "provider_timeout", "invalid_model_output"],
        message: str,
    ):
        super().__init__(message)
        self.code = code


class ChunkIndex(Protocol):
    collection_name: str
    embedding_model: str

    def upsert(self, chunks: Sequence[Chunk]) -> None: ...

    def search(
        self,
        query: str,
        eligible: Sequence[DocumentVersion],
        filters: RagFilters,
        limit: int,
    ) -> tuple[list[Chunk], int | None]: ...

    def delete(self, document_id: UUID, version: int) -> None: ...


class AnswerProvider(Protocol):
    answer_model: str

    def rewrite(
        self, instructions: str, payload: str, metrics: Metrics
    ) -> QueryDraft: ...

    def answer(
        self, instructions: str, payload: str, metrics: Metrics
    ) -> AnswerDraft: ...


class RagService:
    def __init__(self, index: ChunkIndex, provider: AnswerProvider, encoding: Encoding):
        self.index = index
        self.provider = provider
        self.encoding = encoding

    def index_document(self, bundle: DocumentBundle) -> IndexResult:
        chunks = chunk_document(bundle, self.encoding)
        if not chunks:
            raise ValueError("Document bundle contains no usable text.")
        self.index.upsert(chunks)
        return IndexResult(
            document_id=bundle.document_id,
            version=bundle.version,
            chunk_count=len(chunks),
            collection_name=self.index.collection_name,
            embedding_model=self.index.embedding_model,
        )

    def delete_document(self, document_id: UUID, version: int) -> DeleteResult:
        result = DeleteResult(document_id=document_id, version=version)
        self.index.delete(result.document_id, result.version)
        return result

    def answer_question(self, request: RagRequest) -> RagResult:
        metrics = Metrics(
            embedding_model=self.index.embedding_model,
            answer_model=self.provider.answer_model,
        )
        if not request.eligible_documents:
            return self._abstain(metrics)

        query = request.question
        if request.history:
            started = perf_counter()
            history = request.history[:]
            payload = rewrite_payload(query, history)
            while (
                history
                and len(self.encoding.encode_ordinary(REWRITE_INSTRUCTIONS + payload))
                > 4000
            ):
                history.pop(0)
                payload = rewrite_payload(query, history)
            rewrite = self.provider.rewrite(
                REWRITE_INSTRUCTIONS,
                payload,
                metrics,
            )
            metrics.generation_ms += (perf_counter() - started) * 1000
            query = (rewrite.standalone_query or "").strip()
            if not query:
                if not (rewrite.clarification or "").strip():
                    raise RagError(
                        "invalid_model_output", "The query rewrite was empty."
                    )
                return self._abstain(metrics, CLARIFY)

        started = perf_counter()
        chunks, embedding_tokens = self.index.search(
            query,
            request.eligible_documents,
            request.filters,
            limit=6,
        )
        metrics.retrieval_ms = (perf_counter() - started) * 1000
        if embedding_tokens is not None:
            usage = metrics.token_usage or TokenUsage()
            usage.embedding_input_tokens += embedding_tokens
            metrics.token_usage = usage

        eligible = {
            (item.document_id, item.version) for item in request.eligible_documents
        }
        evidence = []
        for chunk in chunks:
            if (chunk.document_id, chunk.version) not in eligible:
                continue
            candidate = answer_payload(query, [*evidence, chunk])
            if (
                len(self.encoding.encode_ordinary(ANSWER_INSTRUCTIONS + candidate))
                <= 4000
            ):
                evidence.append(chunk)
        if not evidence:
            return self._abstain(metrics)

        started = perf_counter()
        draft = self.provider.answer(
            ANSWER_INSTRUCTIONS, answer_payload(query, evidence), metrics
        )
        metrics.generation_ms += (perf_counter() - started) * 1000
        return self._validate_answer(draft, evidence, metrics)

    @staticmethod
    def _abstain(metrics: Metrics, answer: str = NO_EVIDENCE) -> RagResult:
        return RagResult(
            status="insufficient_evidence", answer=answer, sources=[], metrics=metrics
        )

    @staticmethod
    def _validate_answer(
        draft: AnswerDraft, evidence: list[Chunk], metrics: Metrics
    ) -> RagResult:
        by_id = {str(chunk.chunk_id): chunk for chunk in evidence}
        ids = list(dict.fromkeys(draft.cited_chunk_ids))
        if any(chunk_id not in by_id for chunk_id in ids):
            raise RagError(
                "invalid_model_output", "The model cited a chunk outside its evidence."
            )
        if draft.status == "insufficient_evidence" and not ids:
            return RagService._abstain(metrics)
        if (
            draft.status == "insufficient_evidence"
            or not ids
            or not draft.answer.strip()
        ):
            raise RagError(
                "invalid_model_output", "The model returned an inconsistent answer."
            )
        if ANSWER_LINK.search(draft.answer):
            raise RagError(
                "invalid_model_output", "The model returned an unsupported link."
            )
        cited = [by_id[chunk_id] for chunk_id in ids]
        if (
            draft.status == "conflicting_evidence"
            and len({chunk.document_id for chunk in cited}) < 2
        ):
            raise RagError(
                "invalid_model_output",
                "The model did not cite both conflicting sources.",
            )
        sources = [
            Source.model_validate(
                chunk.model_dump(
                    exclude={
                        "category",
                        "department",
                        "academic_year",
                    }
                )
            )
            for chunk in cited
        ]
        markers = " ".join(f"[{number}]" for number in range(1, len(sources) + 1))
        return RagResult(
            status=draft.status,
            answer=f"{draft.answer.strip()} {markers}",
            sources=sources,
            metrics=metrics,
        )
