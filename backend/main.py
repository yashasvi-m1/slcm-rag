import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import Field

from slcm_rag.demo import create_demo_service
from slcm_rag.models import (
    ContractModel,
    DocumentBundle,
    DocumentVersion,
    HistoryMessage,
    Question,
    RagRequest,
    RagResult,
)
from slcm_rag.service import RagError, RagService

SCHOLARSHIP_BUNDLE = (
    Path(__file__).resolve().parents[1]
    / "contracts"
    / "examples"
    / "scholarship-bundle.json"
)


class AskRequest(ContractModel):
    question: Question
    history: list[HistoryMessage] = Field(default_factory=list, max_length=6)


@dataclass(frozen=True)
class ScholarshipDemo:
    service: RagService
    document: DocumentVersion
    mode: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    bundle = DocumentBundle.model_validate_json(SCHOLARSHIP_BUNDLE.read_bytes())
    mode = os.getenv("SLCM_RAG_MODE", "demo")
    if mode == "demo":
        service_context = nullcontext(create_demo_service())
    elif mode == "gemini":
        from slcm_rag.gemini import open_gemini_service

        collection = os.getenv("QDRANT_LOCAL_COLLECTION", "slcm_scholarship_web")
        service_context = open_gemini_service(collection_name=collection)
    else:
        raise ValueError("Set SLCM_RAG_MODE to 'demo' or 'gemini'.")

    with service_context as service:
        service.index_document(bundle)
        app.state.demo = ScholarshipDemo(
            service=service,
            document=DocumentVersion(document_id=bundle.document_id, version=bundle.version),
            mode=mode,
        )
        yield


app = FastAPI(
    title="SLCM Scholarship Demo",
    lifespan=lifespan,
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
    redoc_url=None,
)


@app.get("/api/v1/health")
def health(request: Request) -> dict[str, str]:
    demo: ScholarshipDemo = request.app.state.demo
    return {"status": "ok", "mode": demo.mode}


@app.post("/api/v1/ask")
def ask(body: AskRequest, request: Request) -> RagResult:
    demo: ScholarshipDemo = request.app.state.demo
    try:
        return demo.service.answer_question(
            RagRequest(
                question=body.question,
                history=body.history,
                eligible_documents=[demo.document],
            )
        )
    except RagError as error:
        status = 504 if error.code == "provider_timeout" else 502
        raise HTTPException(status_code=status, detail=str(error)) from error
