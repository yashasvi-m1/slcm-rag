import json
import re
from collections import Counter
from collections.abc import Sequence
from math import sqrt
from uuid import UUID

from .chunking import byte_encoding
from .models import AnswerDraft, Chunk, DocumentVersion, Metrics, QueryDraft, RagFilters
from .service import RagService


def _terms(text: str) -> Counter:
    return Counter(re.findall(r"\w+", text.casefold()))


def _cosine(query: Counter, excerpt: Counter) -> float:
    dot = sum(count * excerpt[word] for word, count in query.items())
    return (
        dot
        / sqrt(
            sum(count**2 for count in query.values())
            * sum(count**2 for count in excerpt.values())
        )
        if dot
        else 0.0
    )


class DemoIndex:
    collection_name = "synthetic-demo"
    embedding_model = "demo-word-counts"

    def __init__(self):
        self.points: dict[UUID, Chunk] = {}

    def upsert(self, chunks: Sequence[Chunk]) -> None:
        self.points.update((chunk.chunk_id, chunk) for chunk in chunks)

    def search(
        self,
        query: str,
        eligible: Sequence[DocumentVersion],
        filters: RagFilters,
        limit: int,
    ) -> tuple[list[Chunk], None]:
        pairs = {(item.document_id, item.version) for item in eligible}
        terms = _terms(query)
        scored = []
        for chunk in self.points.values():
            if (chunk.document_id, chunk.version) not in pairs:
                continue
            if filters.category is not None and chunk.category != filters.category:
                continue
            if filters.department is not None and chunk.department not in {
                filters.department,
                "ALL",
            }:
                continue
            if (
                filters.academic_year is not None
                and chunk.academic_year != filters.academic_year
            ):
                continue
            score = _cosine(terms, _terms(chunk.excerpt))
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda item: (-item[0], str(item[1].chunk_id)))
        return [chunk for _, chunk in scored[:limit]], None

    def delete(self, document_id: UUID, version: int) -> None:
        ids = [
            chunk_id
            for chunk_id, chunk in self.points.items()
            if (chunk.document_id, chunk.version) == (document_id, version)
        ]
        for chunk_id in ids:
            del self.points[chunk_id]


class DemoAnswerProvider:
    answer_model = "demo-fixture-rules"
    questions = {
        "where do i submit a scholarship application": "Submit scholarship applications ",
        "where do i collect my exam admit card": "Collect exam admit cards ",
    }

    def rewrite(self, instructions: str, payload: str, metrics: Metrics) -> QueryDraft:
        data = json.loads(payload)
        question = data["question"].casefold().rstrip("?")
        if question not in {"where", "where do i submit it"}:
            return QueryDraft(standalone_query=data["question"], clarification=None)
        if any(
            "scholarship" in message["content"].casefold()
            for message in data["history"]
        ):
            return QueryDraft(
                standalone_query="Where do I submit a scholarship application?",
                clarification=None,
            )
        return QueryDraft(standalone_query=None, clarification="Which application?")

    def answer(self, instructions: str, payload: str, metrics: Metrics) -> AnswerDraft:
        data = json.loads(payload)
        prefix = self.questions.get(data["question"].casefold().rstrip("?"))
        facts = {}
        if prefix is not None:
            for chunk in data["evidence"]:
                if chunk["title"].startswith("Synthetic ") and chunk[
                    "excerpt"
                ].startswith(prefix):
                    sentence = chunk["excerpt"].split(".", 1)[0] + "."
                    facts.setdefault(sentence, chunk["chunk_id"])
        if not facts:
            return AnswerDraft(
                status="insufficient_evidence", answer="", cited_chunk_ids=[]
            )
        if len(facts) > 1:
            return AnswerDraft(
                status="conflicting_evidence",
                answer="The sources disagree. " + " ".join(facts),
                cited_chunk_ids=list(facts.values()),
            )
        return AnswerDraft(
            status="answered",
            answer=next(iter(facts)),
            cited_chunk_ids=list(facts.values()),
        )


def create_demo_service() -> RagService:
    return RagService(DemoIndex(), DemoAnswerProvider(), byte_encoding())
