import os

import tiktoken
from openai import APIError, APIResponseValidationError, APITimeoutError, OpenAI
from pydantic import ValidationError
from qdrant_client import QdrantClient

from .models import AnswerDraft, Metrics, QueryDraft, TokenUsage
from .qdrant import QdrantIndex
from .service import RagError, RagService


class OpenAIProvider:
    def __init__(
        self,
        client: OpenAI,
        *,
        embedding_model: str,
        answer_model: str,
        dimensions: int = 1536,
    ):
        self.client = client
        self.embedding_model = embedding_model
        self.answer_model = answer_model
        self.dimensions = dimensions

    def embed(self, texts: list[str]) -> tuple[list[list[float]], int | None]:
        try:
            response = self.client.embeddings.create(
                input=texts,
                model=self.embedding_model,
                dimensions=self.dimensions,
            )
        except APITimeoutError as exc:
            raise RagError(
                "provider_timeout", "The embedding request timed out."
            ) from exc
        except APIError as exc:
            raise RagError("provider_error", "The embedding request failed.") from exc
        items = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in items] != list(range(len(texts))) or any(
            len(item.embedding) != self.dimensions for item in items
        ):
            raise RagError(
                "provider_error", "The embedding provider returned unexpected vectors."
            )
        return [item.embedding for item in items], response.usage.prompt_tokens

    def _generate[T: (AnswerDraft, QueryDraft)](
        self,
        instructions: str,
        payload: str,
        schema: type[T],
        max_tokens: int,
        metrics: Metrics,
    ) -> T:
        try:
            response = self.client.responses.parse(
                model=self.answer_model,
                instructions=instructions,
                input=payload,
                text_format=schema,
                max_output_tokens=max_tokens,
                store=False,
            )
        except APITimeoutError as exc:
            raise RagError("provider_timeout", "The answer model timed out.") from exc
        except (APIResponseValidationError, ValidationError, ValueError) as exc:
            raise RagError(
                "invalid_model_output", "The answer model returned invalid output."
            ) from exc
        except APIError as exc:
            raise RagError(
                "provider_error", "The answer model request failed."
            ) from exc
        if response.usage is not None:
            usage = metrics.token_usage or TokenUsage()
            usage.generation_input_tokens += response.usage.input_tokens
            usage.generation_output_tokens += response.usage.output_tokens
            metrics.token_usage = usage
        if response.status != "completed" or response.output_parsed is None:
            raise RagError(
                "invalid_model_output",
                "The answer model did not return a complete result.",
            )
        return response.output_parsed

    def rewrite(self, instructions: str, payload: str, metrics: Metrics) -> QueryDraft:
        return self._generate(instructions, payload, QueryDraft, 300, metrics)

    def answer(self, instructions: str, payload: str, metrics: Metrics) -> AnswerDraft:
        return self._generate(instructions, payload, AnswerDraft, 600, metrics)


def create_live_service() -> RagService:
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY before starting a live service.")
    encoding = tiktoken.get_encoding("cl100k_base")
    provider = OpenAIProvider(
        OpenAI(timeout=15.0, max_retries=2),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        answer_model=os.getenv("ANSWER_MODEL", "gpt-4.1-mini"),
    )
    index = QdrantIndex(
        QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"), timeout=10),
        os.getenv("QDRANT_COLLECTION", "slcm_docs_v1"),
        provider.embedding_model,
        provider.dimensions,
        provider.embed,
    )
    return RagService(index, provider, encoding)
