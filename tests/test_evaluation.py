from pathlib import Path

import pytest
from test_rag import allow, load_bundle

from slcm_rag.chunking import byte_encoding, chunk_document
from slcm_rag.demo import DemoAnswerProvider, DemoIndex
from slcm_rag.evaluation import Evidence, evaluate, load_cases
from slcm_rag.models import Locator
from slcm_rag.service import RagService

EXAMPLES = Path(__file__).resolve().parents[1] / "contracts" / "examples"


def test_evaluation_reports_retrieved_evidence_and_status_separately():
    scholarship = load_bundle()
    exam = load_bundle("exam-bundle.json")
    encoding = byte_encoding()
    index = DemoIndex()
    for bundle in (scholarship, exam):
        index.upsert(chunk_document(bundle, encoding))
    service = RagService(index, DemoAnswerProvider(), encoding)

    cases = load_cases(EXAMPLES / "evaluation.jsonl")
    # Use the demo generator's fixture wording for its exam question.
    cases[2].question = "Where do I collect my exam admit card?"
    report = evaluate(index, cases, allow(scholarship, exam), service)

    assert report["overall"]["answerable_hits_at_6"] == 2
    assert report["overall"]["statuses_correct"] == 4
    for split in ("dev", "test"):
        assert report["by_split"][split]["answerable_cases"] == 1
        assert report["by_split"][split]["answerable_hits_at_6"] == 1
    assert report["by_category"]["unanswerable"]["statuses_correct"] == 2
    assert report["cases"][0]["first_evidence_rank"] == 1
    assert report["cases"][0]["expected_citations_found"] == 1
    assert report["cases"][1]["first_evidence_rank"] is None


def test_evidence_matching_uses_versions_and_covers_the_whole_line_range():
    exam = load_bundle("exam-bundle.json")
    hit = chunk_document(exam, byte_encoding())[0]
    matching = Evidence(document_id=exam.document_id, version=1, locator=hit.locator)
    too_wide = matching.model_copy(
        update={"locator": Locator(kind="txt", line_start=1, line_end=2)}
    )

    assert matching.matches(hit)
    assert not matching.matches(hit.model_copy(update={"version": 2}))
    assert not too_wide.matches(hit)


def test_loader_rejects_duplicate_case_ids(tmp_path):
    line = (EXAMPLES / "evaluation.jsonl").read_text(encoding="utf-8").splitlines()[0]
    cases = tmp_path / "cases.jsonl"
    cases.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate evaluation case ID"):
        load_cases(cases)
