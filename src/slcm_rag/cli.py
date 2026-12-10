import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from .demo import create_demo_service
from .models import DocumentBundle, DocumentVersion, RagFilters, RagRequest
from .service import RagError


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Index DocumentBundles and ask a policy question."
    )
    parser.add_argument("--bundle", type=Path, action="append", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--department")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--live", action="store_true", help="Use OpenAI and write to Qdrant."
    )
    mode.add_argument(
        "--retrieve-local",
        action="store_true",
        help="Use FastEmbed and Qdrant to return ranked source passages.",
    )
    mode.add_argument(
        "--gemini",
        action="store_true",
        help="Use FastEmbed and Qdrant for retrieval and Gemini for cited answers.",
    )
    args = parser.parse_args()

    try:
        bundles = [
            DocumentBundle.model_validate_json(path.read_bytes())
            for path in args.bundle
        ]
        request = RagRequest(
            question=args.question,
            eligible_documents=[
                DocumentVersion(document_id=b.document_id, version=b.version)
                for b in bundles
            ],
            filters=RagFilters(department=args.department),
        )
        if args.retrieve_local:
            from .local import EMBEDDING_MODEL, retrieve_local

            matches = retrieve_local(bundles, request)
            print(
                json.dumps(
                    {
                        "embedding_model": EMBEDDING_MODEL,
                        "matches": [chunk.model_dump(mode="json") for chunk in matches],
                    },
                    indent=2,
                    ensure_ascii=True,
                )
            )
            return 0
        if args.gemini:
            from .gemini import open_gemini_service

            service_context = open_gemini_service()
        elif args.live:
            from .live import create_live_service

            service_context = nullcontext(create_live_service())
        else:
            service_context = nullcontext(create_demo_service())
        with service_context as service:
            for bundle in bundles:
                service.index_document(bundle)
            result = service.answer_question(request)
    except (RagError, ValueError, OSError, ImportError) as exc:
        print(f"slcm-rag: {exc}", file=sys.stderr)
        return 1

    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
