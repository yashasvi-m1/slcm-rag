# SLCM RAG

`slcm_rag` is the question-answering module for the Student Lifecycle Management (SLCM) project. It searches college policy documents and cites the page, section, or lines that support each answer.

## What’s implemented

- Splits versioned documents into chunks while preserving their source locations. Supports repeatable indexing and deletion by document version.
- Uses FastEmbed for local embeddings and Qdrant to search eligible documents.
- Uses Gemini to answer from retrieved passages and handle follow-up questions. The module validates citations, abstains when evidence is missing, and cites both sources when policies conflict.
- Includes a CLI, synthetic examples, automated tests, and an evaluation runner for retrieval and answer quality.

## Run the scholarship demo in a browser

Use Python 3.12, [uv](https://docs.astral.sh/uv/), and Node.js 22.12 or newer. Start two terminals from the repository root.

In the first terminal, install and start FastAPI:

```powershell
uv sync --locked --extra web
uv run --locked --extra web uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

In the second terminal, install and start React:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Open [the local app](http://127.0.0.1:5173) and click **Where do I submit a scholarship application?** The answer should cite page 2 of the Synthetic Scholarship Guide. Try **Where do I submit it?** as a follow-up, or start a new conversation and ask about an unrelated policy to see the insufficient-evidence response. This demo uses an in-memory index and the existing rule-based demo provider. It runs without a Gemini key or a Qdrant server. Conversation history lives in the current browser tab and resets on refresh.

To trace the request, start in `frontend/src/App.tsx`. The form calls `askQuestion` in `frontend/src/api.ts`, which sends `POST /api/v1/ask` through the Vite proxy in `frontend/vite.config.ts`. In `backend/main.py`, the startup handler indexes the bundled guide once and the route passes the question and recent history to `RagService.answer_question`. The same JSON is visible in the browser's Network tab or in [FastAPI's interactive docs](http://127.0.0.1:8000/api/docs).

Stop either server with `Ctrl+C` in its terminal. Run `uv run --locked --extra web pytest tests/test_web.py` from the repository root to check the API, or `npm.cmd run build` from `frontend` to type-check and build the React app. On macOS and Linux, use `npm` in place of `npm.cmd`.

### Use Gemini, FastEmbed, and Qdrant in the browser

Use the same React app and switch the FastAPI process to Gemini mode. Point it at a running local Qdrant instance on port `6333`. FastAPI indexes the bundled scholarship guide at startup. FastEmbed embeds the guide and each question locally, Qdrant retrieves eligible passages, and Gemini receives the question and retrieved excerpts. The guide is synthetic. The Gemini key stays on the backend.

1. **Start Qdrant.** If Docker is installed, run the following from a terminal and leave it open. The named volume persists the collection across container restarts. For the Windows checkout with the existing standalone Qdrant executable, use the native command below instead. [Qdrant local setup](https://qdrant.tech/documentation/quickstart/)

   ```powershell
   docker run --rm --name slcm-qdrant -p 127.0.0.1:6333:6333 -v slcm-qdrant:/qdrant/storage qdrant/qdrant:v1.20.2
   ```

   ```powershell
   $qdrant = (Resolve-Path .\.local\qdrant-1.20.2\qdrant.exe).Path
   $qdrantDir = (New-Item -ItemType Directory -Path .\.local\slcm-web-qdrant -Force).FullName
   $env:QDRANT__SERVICE__HOST = '127.0.0.1'
   Push-Location $qdrantDir
   try { & $qdrant } finally { Pop-Location }
   ```

2. **Configure and start FastAPI.** If `.env` is missing, copy `.env.example` to `.env`. Open `.env` in your editor and set `GEMINI_API_KEY` to your Google AI Studio key. The `.env` file is ignored by Git. Stop the previous FastAPI process before reusing port `8000`. From the repository root, run:

   ```powershell
   $env:SLCM_RAG_MODE = 'gemini'
   $env:QDRANT_URL = 'http://127.0.0.1:6333'
   $env:QDRANT_LOCAL_COLLECTION = 'slcm_scholarship_web'
   uv run --locked --extra web --extra local --env-file .env uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```

   If this checkout already has the model under `.local/fastembed`, set `$env:FASTEMBED_CACHE_PATH = (Resolve-Path .\.local\fastembed).Path` before launching FastAPI to reuse that cache. Otherwise, FastEmbed downloads the model on its first run. [Gemini API keys](https://ai.google.dev/gemini-api/docs/api-key)

3. **Try the browser flow.** Run the frontend as above if needed, then refresh [the local app](http://127.0.0.1:5173). The sidebar should show **Gemini · FastEmbed · Qdrant**. Click **Where do I submit a scholarship application?** and check that the answer says to use the student portal and cites **Page 2**. Try **Where do I submit it?** to exercise the follow-up flow.

4. **Verify which services answered.** Open the browser's Network tab before submitting, select `POST /api/v1/ask`, and inspect the response JSON. Look for `status: "answered"`, `sources[0].locator.page: 2`, `metrics.embedding_model: "BAAI/bge-small-en-v1.5"`, and a Gemini model in `metrics.answer_model`. Gemini token counts are available in `metrics.token_usage` when reported. The health route at `/api/v1/health` shows the configured mode. A successful answer with these metrics verifies the live request.

If FastAPI fails to start, check that [Qdrant is ready](http://127.0.0.1:6333/readyz) and that `.env` has the key. A quota or provider error after clicking Send appears in the browser. To return to the offline demo, stop FastAPI, set `$env:SLCM_RAG_MODE = 'demo'`, and rerun the offline startup command above.

## Deploy the scholarship demo

Follow the [single-server deployment walkthrough](deploy/README.md) to run the React build, FastAPI, and Qdrant behind one HTTPS address with Docker Compose.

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
