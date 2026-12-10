# SLCM RAG

`slcm_rag` is the question-answering module for the Student Lifecycle Management (SLCM) project. It searches college policy documents and cites the page, section, or lines that support each answer.

## What’s implemented

- Splits versioned documents into chunks while preserving their source locations. Supports repeatable indexing and deletion by document version.
- Uses FastEmbed for local embeddings and Qdrant to search eligible documents.
- Uses Gemini to answer from retrieved passages and handle follow-up questions. The module validates citations, abstains when evidence is missing, and cites both sources when policies conflict.
- Includes a CLI, synthetic examples, automated tests, and an evaluation runner for retrieval and answer quality.

## Try it

Use Python 3.12 and [uv](https://docs.astral.sh/uv/). The offline demo uses the bundled scholarship guide.

```powershell
uv run --frozen slcm-rag --bundle contracts/examples/scholarship-bundle.json --question "Where do I submit a scholarship application?"
```

For live answers, start Qdrant on port `6333` and set `GEMINI_API_KEY` in a local `.env` using [`.env.example`](.env.example). Gemini is the only API used in this workflow. FastEmbed downloads its model on the first run, then generates embeddings locally.

```powershell
$env:QDRANT_LOCAL_COLLECTION = 'slcm_local_demo'
uv run --frozen --extra local --env-file .env slcm-rag --gemini --bundle contracts/examples/scholarship-bundle.json --question "Where do I submit a scholarship application?"
```

Run the default tests with `uv run --frozen --extra local pytest`. They do not need an API key. See evaluation options with `uv run --frozen --extra local python -m slcm_rag.evaluation --help`.

## Index diagrams from a PDF

Extract text and ask Gemini to describe diagrams on selected pages. The output is a `DocumentBundle` with the original page numbers. Selected page images are sent to Gemini. Omit `--pages` to scan every page.

```powershell
uv run --frozen --extra diagrams --env-file .env python -m slcm_rag.pdf_diagrams --pdf college.pdf --pages 2 4 --output college-bundle.json
```

Pass `college-bundle.json` to `slcm-rag --gemini` or `--retrieve-local`. FastEmbed indexes the extracted text and diagram descriptions locally. Keep the bundle if you want to reindex the same descriptions later.

## Backend handoff

Open `slcm_rag.gemini.open_gemini_service()` once per backend process. It exposes `index_document`, `answer_question`, and `delete_document`. The backend supplies eligible document versions and serves the cited files.
