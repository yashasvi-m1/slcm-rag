import argparse
import json
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Literal

from pydantic import field_validator

from .models import (
    ContractModel,
    DocumentBundle,
    DocumentVersion,
    Locator,
    NonEmptyText,
    Question,
    RagFilters,
    RagRequest,
    RagResult,
    Source,
    Status,
)
from .service import ChunkIndex, RagError, RagService

TOP_K = 6
DEFAULT_EVALUATION_COLLECTION = "slcm_eval_bge_small_en_v1_5"


class Evidence(DocumentVersion):
    locator: Locator

    @field_validator("locator")
    @classmethod
    def require_location(cls, value: Locator) -> Locator:
        if value.kind == "pdf" and value.page is not None:
            return value
        if value.kind == "docx" and (
            value.section is not None or value.paragraph is not None
        ):
            return value
        if (
            value.kind == "txt"
            and value.line_start is not None
            and value.line_end is not None
        ):
            if value.line_start <= value.line_end:
                return value
        raise ValueError(
            "Provide a PDF page, a DOCX heading or paragraph, or an ordered TXT line range."
        )

    def matches(self, source: Source) -> bool:
        if self.document_id != source.document_id or self.version != source.version:
            return False
        expected, actual = self.locator, source.locator
        if expected.kind != actual.kind:
            return False
        if expected.kind == "pdf":
            return expected.page == actual.page
        if expected.kind == "docx":
            return (
                expected.section is None or expected.section == actual.section
            ) and (expected.paragraph is None or expected.paragraph == actual.paragraph)
        return (
            actual.line_start is not None
            and actual.line_end is not None
            and expected.line_start is not None
            and expected.line_end is not None
            and actual.line_start
            <= expected.line_start
            <= expected.line_end
            <= actual.line_end
        )


class EvaluationCase(ContractModel):
    case_id: NonEmptyText
    question: Question
    category: NonEmptyText
    expected_status: Status
    expected_facts: list[NonEmptyText]
    evidence: list[Evidence]
    split: Literal["dev", "test"]


class CaseResult(ContractModel):
    case: EvaluationCase
    first_evidence_rank: int | None
    evidence_locations_found: int
    retrieved: list[Source]
    retrieval_ms: float
    answer_result: RagResult | None = None
    expected_citations_found: int | None = None
    answer_error: str | None = None
    response_ms: float | None = None


def load_cases(path: Path) -> list[EvaluationCase]:
    cases = []
    seen = set()
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            case = EvaluationCase.model_validate_json(line)
        except ValueError as exc:
            raise ValueError(
                f"Invalid evaluation case in {path} on line {line_number}: {exc}"
            ) from None
        if case.case_id in seen:
            raise ValueError(
                f"Duplicate evaluation case ID {case.case_id!r} on line {line_number}."
            )
        if (
            case.expected_status in {"answered", "conflicting_evidence"}
            and not case.evidence
        ):
            raise ValueError(
                f"Evaluation case {case.case_id!r} requires expected evidence."
            )
        seen.add(case.case_id)
        cases.append(case)
    return cases


def _summarize(results: Sequence[CaseResult]) -> dict:
    answerable = [item for item in results if item.case.expected_status == "answered"]
    attempted = [item for item in results if item.response_ms is not None]
    retrieval_times = [item.retrieval_ms for item in results]
    response_times = [
        item.response_ms for item in results if item.response_ms is not None
    ]
    return {
        "cases": len(results),
        "answerable_cases": len(answerable),
        "answerable_hits_at_6": sum(
            item.first_evidence_rank is not None for item in answerable
        ),
        "median_retrieval_ms": median(retrieval_times) if retrieval_times else None,
        "slowest_retrieval_ms": max(retrieval_times, default=None),
        "answers_attempted": len(attempted),
        "statuses_correct": (
            sum(
                item.answer_result is not None
                and item.answer_result.status == item.case.expected_status
                for item in attempted
            )
            if attempted
            else None
        ),
        "answer_errors": sum(item.answer_error is not None for item in attempted),
        "median_response_ms": median(response_times) if response_times else None,
        "slowest_response_ms": max(response_times, default=None),
    }


def evaluate(
    index: ChunkIndex,
    cases: Sequence[EvaluationCase],
    eligible_documents: list[DocumentVersion],
    answer_service: RagService | None = None,
) -> dict:
    results = []
    for case in cases:
        started = perf_counter()
        chunks, _ = index.search(
            case.question, eligible_documents, RagFilters(), limit=TOP_K
        )
        retrieval_ms = (perf_counter() - started) * 1000
        ranks = [
            next(
                (rank for rank, chunk in enumerate(chunks, 1) if target.matches(chunk)),
                None,
            )
            for target in case.evidence
        ]
        present = [rank for rank in ranks if rank is not None]
        item = CaseResult(
            case=case,
            first_evidence_rank=min(present, default=None),
            evidence_locations_found=len(present),
            retrieved=[
                Source.model_validate(chunk, from_attributes=True) for chunk in chunks
            ],
            retrieval_ms=retrieval_ms,
        )
        if answer_service is not None:
            started = perf_counter()
            try:
                item.answer_result = answer_service.answer_question(
                    RagRequest(
                        question=case.question,
                        eligible_documents=eligible_documents,
                    )
                )
                item.expected_citations_found = sum(
                    any(target.matches(source) for source in item.answer_result.sources)
                    for target in case.evidence
                )
            except RagError as exc:
                item.answer_error = f"{exc.code}: {exc}"
            item.response_ms = (perf_counter() - started) * 1000
        results.append(item)

    return {
        "embedding_model": index.embedding_model,
        "collection": index.collection_name,
        "top_k": TOP_K,
        "answer_model": answer_service.provider.answer_model
        if answer_service is not None
        else None,
        "overall": _summarize(results),
        "by_split": {
            split: _summarize([item for item in results if item.case.split == split])
            for split in ("dev", "test")
        },
        "by_category": {
            category: _summarize(
                [item for item in results if item.case.category == category]
            )
            for category in sorted({item.case.category for item in results})
        },
        "cases": [item.model_dump(mode="json") for item in results],
    }


def load_corpus(
    paths: Iterable[Path],
) -> tuple[list[DocumentBundle], list[DocumentVersion]]:
    bundles = [DocumentBundle.model_validate_json(path.read_bytes()) for path in paths]
    allowed = [
        DocumentVersion(document_id=b.document_id, version=b.version) for b in bundles
    ]
    keys = {(item.document_id, item.version) for item in allowed}
    if len(keys) != len(allowed):
        raise ValueError("Supply one bundle per document/version pair.")
    return bundles, allowed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure local retrieval on labeled SLCM questions."
    )
    parser.add_argument("--bundle", action="append", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "test", "all"], default="all")
    parser.add_argument("--collection", default=DEFAULT_EVALUATION_COLLECTION)
    parser.add_argument(
        "--gemini", action="store_true", help="Also generate answers with Gemini."
    )
    parser.add_argument(
        "--output", type=Path, help="Write the JSON report to this file."
    )
    args = parser.parse_args()

    try:
        from .local import chunk_local_bundles, open_local_index

        cases = [
            case for case in load_cases(args.cases) if args.split in {"all", case.split}
        ]
        if not cases:
            raise ValueError(f"No evaluation cases found for split {args.split!r}.")
        bundles, allowed = load_corpus(args.bundle)
        keys = {(item.document_id, item.version) for item in allowed}
        for case in cases:
            if any(
                (target.document_id, target.version) not in keys
                for target in case.evidence
            ):
                raise ValueError(
                    f"Evaluation case {case.case_id!r} references a bundle you did not supply."
                )
        chunks = chunk_local_bundles(bundles)

        if args.gemini:
            from .gemini import open_gemini_service

            with open_gemini_service(args.collection) as service:
                service.index.upsert(chunks)
                report = evaluate(service.index, cases, allowed, service)
        else:
            with open_local_index(args.collection) as index:
                index.upsert(chunks)
                report = evaluate(index, cases, allowed)

        report["corpus"] = [
            bundle.model_dump(
                mode="json",
                include={"document_id", "version", "title", "sha256", "source_url"},
            )
            for bundle in bundles
        ]
        output = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (RagError, ValueError, OSError, ImportError) as exc:
        print(f"slcm-rag evaluation: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
