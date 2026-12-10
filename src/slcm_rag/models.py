from datetime import date
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

PositiveInt = Annotated[int, Field(gt=0)]
NonEmptyText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Question = Annotated[NonEmptyText, StringConstraints(max_length=2000)]
Category = Literal[
    "admissions", "academics", "exams", "fees", "scholarships", "placements", "general"
]
Status = Literal["answered", "insufficient_evidence", "conflicting_evidence"]


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Locator(ContractModel):
    kind: Literal["pdf", "docx", "txt"]
    page: PositiveInt | None = None
    section: NonEmptyText | None = None
    paragraph: PositiveInt | None = None
    line_start: PositiveInt | None = None
    line_end: PositiveInt | None = None


class SourceBlock(ContractModel):
    block_id: NonEmptyText
    text: Annotated[str, StringConstraints(min_length=1)]
    locator: Locator


class DocumentVersion(ContractModel):
    document_id: UUID
    version: PositiveInt


class DocumentBundle(DocumentVersion):
    schema_version: Literal["1.0"]
    title: NonEmptyText
    category: Category
    department: NonEmptyText
    academic_year: NonEmptyText | None
    effective_date: date | None
    expires_on: date | None
    visibility: Literal["students"]
    source_url: str | None
    sha256: Annotated[str, StringConstraints(pattern=r"^[0-9a-fA-F]{64}$")]
    file_type: Literal["pdf", "docx", "txt"]
    blocks: Annotated[list[SourceBlock], Field(min_length=1)]


class HistoryMessage(ContractModel):
    role: Literal["user", "assistant"]
    content: NonEmptyText


class RagFilters(ContractModel):
    category: Category | None = None
    department: NonEmptyText | None = None
    academic_year: NonEmptyText | None = None


class RagRequest(ContractModel):
    question: Question
    history: list[HistoryMessage] = Field(default_factory=list, max_length=6)
    eligible_documents: list[DocumentVersion]
    filters: RagFilters = Field(default_factory=RagFilters)


class Source(DocumentVersion):
    chunk_id: UUID
    title: NonEmptyText
    locator: Locator
    excerpt: NonEmptyText


class Chunk(Source):
    category: Category
    department: NonEmptyText
    academic_year: NonEmptyText | None


class IndexResult(DocumentVersion):
    chunk_count: int
    collection_name: str
    embedding_model: str


class DeleteResult(DocumentVersion):
    pass


class TokenUsage(ContractModel):
    embedding_input_tokens: int = 0
    generation_input_tokens: int = 0
    generation_output_tokens: int = 0


class Metrics(ContractModel):
    retrieval_ms: float = 0
    generation_ms: float = 0
    embedding_model: str
    answer_model: str
    token_usage: TokenUsage | None = None


class RagResult(ContractModel):
    status: Status
    answer: str
    sources: list[Source]
    metrics: Metrics


class AnswerDraft(ContractModel):
    status: Status
    answer: str
    cited_chunk_ids: list[str]


class QueryDraft(ContractModel):
    standalone_query: str | None
    clarification: str | None
