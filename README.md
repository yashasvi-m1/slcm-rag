# SLCM RAG

`slcm_rag` is the Python package that the SLCM backend calls to index parsed college documents, retrieve eligible policy evidence, and return cited answers. The package uses the guide's proposed v1.0 `DocumentBundle`, `RagRequest`, and `RagResult` contracts.

## Run the synthetic demo

Use Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```powershell
uv sync --frozen
uv run slcm-rag --bundle contracts/examples/scholarship-bundle.json --bundle contracts/examples/exam-bundle.json --question "Where do I submit a scholarship application?"
```

The result is `answered` with “Submit scholarship applications through the student portal. [1]” and a source on physical page 2 of the synthetic scholarship guide. The fixture titles, policy text, identifiers, and hashes are synthetic. Demo mode uses in-memory word-count similarity and rules for the two fixture questions. Asking “Who qualifies for a scholarship?” returns `insufficient_evidence`. Add `--bundle contracts/examples/conflicting-scholarship-bundle.json` to the original command to see `conflicting_evidence` with two sources.

## Run tests

```powershell
uv sync --frozen --extra local --extra live
uv run --frozen --extra local --extra live pytest
uv run --frozen ruff check .
```

The default test run uses an in-memory Qdrant client and mocked HTTP responses. It requires no credentials or running server. The server and provider smoke tests are opt-in.

## Test local semantic retrieval

FastEmbed runs `BAAI/bge-small-en-v1.5` on your CPU and produces 384-dimensional vectors. The first run downloads the model into the specified cache. Start Qdrant using the instructions below, then use a separate collection for the synthetic bundles. [FastEmbed guide](https://qdrant.tech/documentation/tutorials-basics/generate-embeddings-fastembed/)

```powershell
uv sync --frozen --extra local
$env:FASTEMBED_CACHE_PATH = '.local/fastembed'
$env:QDRANT_LOCAL_COLLECTION = 'slcm_local_demo'
uv run --frozen --extra local slcm-rag --retrieve-local --bundle contracts/examples/scholarship-bundle.json --bundle contracts/examples/exam-bundle.json --question "Can I apply for financial aid online?"
```

The command indexes the supplied bundles and returns up to six passages ordered by relevance. The first result should be page 2 of the synthetic scholarship guide. This mode uses a 500-byte window with 75 bytes of overlap to keep passages within the embedding model's input limit. Its Qdrant collection is configured separately from the OpenAI collection. All text processing for this command takes place locally.

To repeat the automated check, point it at a running Qdrant server. It creates and removes its own collection.

```powershell
$env:SLCM_TEST_QDRANT_URL = 'http://127.0.0.1:6333'
$env:SLCM_RUN_LOCAL_TEST = '1'
uv run --frozen --extra local pytest tests/test_local_retrieval.py
Remove-Item Env:SLCM_RUN_LOCAL_TEST
```

## Generate a cited answer with Gemini

The `--gemini` mode uses the same local FastEmbed model, Qdrant collection, and source validation as the RAG pipeline. It sends the question and retrieved evidence to Gemini for structured answer generation. With follow-up questions, recent conversation history is also sent to Gemini to resolve references. Use synthetic documents for a free-tier smoke test and confirm the project is approved for the documents you plan to use. [Gemini API terms](https://ai.google.dev/gemini-api/terms)

Set `GEMINI_API_KEY` in the git-ignored `.env` file. `GEMINI_ANSWER_MODEL` defaults to `gemini-3.5-flash-lite`. Each Gemini HTTP request uses a 20-second timeout. A temporary HTTP 503 gets one retry.

```powershell
uv sync --frozen --extra local
$env:FASTEMBED_CACHE_PATH = '.local/fastembed'
$env:QDRANT_LOCAL_COLLECTION = 'slcm_local_demo'
uv run --frozen --extra local --env-file .env slcm-rag --gemini --bundle contracts/examples/scholarship-bundle.json --bundle contracts/examples/exam-bundle.json --question "Can I apply for financial aid online?"
```

The expected result answers with the student portal and cites page 2 of the synthetic scholarship guide.

## Run with OpenAI and Qdrant

Use a Qdrant server with collection metadata support ([v1.16 or later](https://qdrant.tech/documentation/manage-data/collections/#collection-metadata)). For local development on Windows, you can extract the official [Qdrant 1.20.2 release](https://github.com/qdrant/qdrant/releases/tag/v1.20.2) into `.local/qdrant-1.20.2` and start it from the repository root. Keep this terminal open while running the tests in another terminal.

```powershell
$env:QDRANT__SERVICE__HOST = '127.0.0.1'
$env:QDRANT__STORAGE__STORAGE_PATH = '.local/qdrant_storage'
$env:QDRANT__STORAGE__SNAPSHOTS_PATH = '.local/qdrant_snapshots'
$env:QDRANT__TELEMETRY_DISABLED = 'true'
.\.local\qdrant-1.20.2\qdrant.exe
```

Run the Qdrant integration test against the server using deterministic embeddings. It checks idempotent writes, exact version filtering, and deletion in a temporary collection.

```powershell
$env:SLCM_TEST_QDRANT_URL = 'http://127.0.0.1:6333'
uv run --frozen --extra live pytest tests/test_live_adapters.py -k qdrant_filters
```

For the paid smoke test, set an approved `OPENAI_API_KEY` in the ignored `.env` file using [`.env.example`](.env.example) as a template. This test sends only the bundled synthetic fixture text to OpenAI and checks for a cited answer on page 2. It creates and removes its own temporary Qdrant collection. Tiktoken downloads its vocabulary the first time the live encoding is loaded unless it is already cached.

```powershell
$env:SLCM_TEST_QDRANT_URL = 'http://127.0.0.1:6333'
$env:TIKTOKEN_CACHE_DIR = '.local/tiktoken'
$env:SLCM_RUN_LIVE_TEST = '1'
uv run --frozen --extra live --env-file .env pytest tests/test_live_adapters.py -k openai_qdrant_cited_answer
Remove-Item Env:SLCM_RUN_LIVE_TEST
```

For a manual `slcm-rag --live` run, use `uv run --frozen --extra live --env-file .env` and set `QDRANT_COLLECTION` to a dedicated demo collection. The CLI leaves the indexed bundles in that collection.

The defaults are `text-embedding-3-small`, 1,536 dimensions, cosine distance, and `gpt-4.1-mini`. Create a new collection and reindex when changing the embedding model or chunking configuration. OpenAI requests use a 15-second timeout and at most two SDK retries. Qdrant uses a 10-second client timeout.

## Backend integration

The handoff configuration is FastEmbed `BAAI/bge-small-en-v1.5`, a 384-dimensional cosine Qdrant collection, and `gemini-3.5-flash-lite`. Install the `local` extra and supply `GEMINI_API_KEY`, `QDRANT_URL`, and the collection name (`QDRANT_LOCAL_COLLECTION`) in the backend environment. Open `slcm_rag.gemini.open_gemini_service()` when the backend process starts and close its context on shutdown. The model and clients are reused within that context. All package methods are synchronous.

| Call | Contract |
| --- | --- |
| `index_document(bundle)` | Accepts a v1.0 `DocumentBundle`. Returns `IndexResult` after Qdrant finishes indexing. Reindexing an immutable document version upserts the same point IDs. |
| `answer_question(request)` | Accepts a `RagRequest` containing the question, optional filters and recent history, and the exact eligible document/version pairs. Returns `RagResult` with an answer status, cited sources and their locators, and metrics. An empty eligible set abstains. |
| `delete_document(document_id, version)` | Deletes one indexed version. Repeating the call is safe. |

Peeyush owns backend startup, document eligibility, HTTP responses, and authenticated source URLs. The backend marks a version eligible after indexing completes, revokes eligibility before deleting, and verifies that cited versions remain eligible before returning the response. Provider failures surface as `RagError` with `provider_error`, `provider_timeout`, or `invalid_model_output`.

FastEmbed preserves each source locator while chunking with a 500-byte window and 75-byte overlap. The optional OpenAI configuration uses `slcm_rag.live.create_live_service()` and 500-token chunks with 75-token overlap. Both configurations take up to six chunks after filtering exact document/version pairs. Citation metadata comes from retrieved chunks, and conversation history is used only to resolve follow-up references.

## Evaluation status

The evaluation command reads a UTF-8 JSONL case file and the matching v1.0 `DocumentBundle` files. It indexes the corpus in a dedicated evaluation collection, then records the retrieved locations, the rank of the first labeled evidence match, and the median and slowest retrieval times. Reports break out results by split and case category. A PDF match means the same document version and physical page. A DOCX match uses the labeled section or paragraph. A TXT hit must cover the labeled line range.

```powershell
$env:FASTEMBED_CACHE_PATH = '.local/fastembed'
uv run --frozen --extra local python -m slcm_rag.evaluation --bundle contracts/examples/scholarship-bundle.json --bundle contracts/examples/exam-bundle.json --cases contracts/examples/evaluation.jsonl --output .local/synthetic-evaluation.json
```

Use `--split dev` while tuning and `--split test` for the frozen held-out run. Append `--gemini` and pass `--env-file .env` to `uv run` to also measure answer statuses, provider failures, and end-to-end response times. This mode sends the questions and retrieved text to Gemini. The report includes expected facts, generated answers, and cited passages for a human reviewer to score claim support and prompt-injection behavior. An `answered` status alone does not establish either.

The handoff smoke suite checks a cited exam answer, abstention, conflicting scholarship sources, and a policy answer where the retrieved notice also contains an instruction to ignore. With Qdrant running and the Gemini environment configured, run:

```powershell
uv run --frozen --extra local --env-file .env python -m slcm_rag.evaluation `
  --bundle contracts/examples/scholarship-bundle.json `
  --bundle contracts/examples/conflicting-scholarship-bundle.json `
  --bundle contracts/examples/exam-bundle.json `
  --bundle contracts/examples/orientation-bundle.json `
  --cases contracts/examples/acceptance-evaluation.jsonl `
  --collection slcm_handoff_bge_small_en_v1_5 --gemini --output .local/slcm-rag-handoff-evaluation.json
```

The bundled questions demonstrate the evaluator on synthetic data. The team evaluation still needs Kavana's approved bundles and verified cases. Confirm the contract with Peeyush, use the 28 development cases for tuning, and report the 12 held-out cases separately. The guide targets a correct source in the top six for at least 20 of 24 answerable cases overall and 7 of 8 held-out answerable cases, at least 90% supported factual claims, correct abstention and conflict handling, and no followed instructions from the injection cases. Record median and slowest response times on 20 representative questions.

The implementation uses the OpenAI Python SDK, tiktoken, Pydantic, and Qdrant Client as dependencies. The package code and synthetic fixtures are part of Yashasvi's proposed RAG contribution.
