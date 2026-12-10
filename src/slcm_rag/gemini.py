import os
from collections.abc import Iterator
from contextlib import contextmanager
from time import sleep

import httpx
from pydantic import BaseModel

from .chunking import byte_encoding
from .models import AnswerDraft, Metrics, QueryDraft, TokenUsage
from .service import RagError, RagService

GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_ANSWER_MODEL = "gemini-3.5-flash-lite"


class GeminiAnswerProvider:
    def __init__(self, client: httpx.Client, *, answer_model: str):
        self.client = client
        self.answer_model = answer_model

    def generate[T: BaseModel](
        self,
        instructions: str,
        parts: list[dict],
        schema: type[T],
        max_tokens: int,
        metrics: Metrics | None = None,
    ) -> T:
        path = f"models/{self.answer_model}:generateContent"
        request = {
            "systemInstruction": {"parts": [{"text": instructions}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseJsonSchema": schema.model_json_schema(),
                "maxOutputTokens": max_tokens,
            },
        }
        try:
            response = self.client.post(path, json=request)
            if response.status_code == 503:
                sleep(1)
                response = self.client.post(path, json=request)
        except httpx.TimeoutException:
            raise RagError(
                "provider_timeout", "The Gemini request timed out."
            ) from None
        except httpx.RequestError:
            raise RagError(
                "provider_error", "Could not reach the Gemini API."
            ) from None

        if not response.is_success:
            status = response.status_code
            if status in {408, 504}:
                raise RagError("provider_timeout", "The Gemini request timed out.")
            if status in {401, 403}:
                raise RagError(
                    "provider_error",
                    f"Gemini denied access (HTTP {status}). Check key and project access.",
                )
            if status == 429:
                raise RagError(
                    "provider_error", "Gemini rate or quota limit reached (HTTP 429)."
                )
            raise RagError(
                "provider_error", f"Gemini rejected the request (HTTP {status})."
            )

        try:
            data = response.json()
            candidate = data["candidates"][0]
            if candidate.get("finishReason") != "STOP":
                raise RagError(
                    "invalid_model_output",
                    "Gemini did not finish the structured response.",
                )
            text = "".join(
                part.get("text", "")
                for part in candidate["content"]["parts"]
                if not part.get("thought", False)
            )
            draft = schema.model_validate_json(text)
            reported = data.get("usageMetadata")
            if reported and metrics is not None:
                usage = metrics.token_usage or TokenUsage()
                usage.generation_input_tokens += reported.get("promptTokenCount", 0)
                usage.generation_output_tokens += reported.get(
                    "candidatesTokenCount", 0
                )
                metrics.token_usage = usage
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise RagError(
                "invalid_model_output",
                "Gemini returned an invalid structured response.",
            ) from None
        return draft

    def rewrite(self, instructions: str, payload: str, metrics: Metrics) -> QueryDraft:
        return self.generate(
            instructions, [{"text": payload}], QueryDraft, 300, metrics
        )

    def answer(self, instructions: str, payload: str, metrics: Metrics) -> AnswerDraft:
        return self.generate(
            instructions, [{"text": payload}], AnswerDraft, 600, metrics
        )


@contextmanager
def open_gemini_client() -> Iterator[httpx.Client]:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("Set GEMINI_API_KEY before using Gemini.")
    with httpx.Client(
        base_url=GEMINI_API_URL, headers={"x-goog-api-key": key}, timeout=20
    ) as client:
        yield client


@contextmanager
def open_gemini_service(collection_name: str | None = None) -> Iterator[RagService]:
    from .local import open_local_index

    model = os.getenv("GEMINI_ANSWER_MODEL", DEFAULT_ANSWER_MODEL)
    with open_gemini_client() as client, open_local_index(collection_name) as index:
        yield RagService(
            index, GeminiAnswerProvider(client, answer_model=model), byte_encoding()
        )
