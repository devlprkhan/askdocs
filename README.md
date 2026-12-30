# askdocs

Async Retrieval-Augmented Generation (RAG) assistant that indexes Markdown and text documents in SQLite, retrieves context using **BM25 + vector cosine hybrid search (RRF)**, generates grounded answers with validated chunk citations, supports a multi-turn tool-using documentation agent, and exposes both a CLI and a FastAPI HTTP API.

## Features

- **Hybrid retrieval:** SQLite FTS5 BM25 + `numpy` cosine similarity merged with weighted Reciprocal Rank Fusion.
- **Async pipeline:** `httpx.AsyncClient` and `asyncio.Semaphore` for concurrent ingestion, retrieval, LLM calls, and evals.
- **Grounded generation:** source-only prompts, Pydantic JSON validation, and filtering of hallucinated citations.
- **Multi-tenant isolation:** every ingest and retrieval query is scoped to an `owner`, with owner-prefixed chunk IDs.
- **HTTP API:** API-key authentication and endpoints for health, ingestion, Q&A, and the agent.
- **Agent:** stateful multi-turn `DocAgent` with short-term history and three tools: `search_docs`, `fetch_url`, and a safe AST-based `calculator`.
- **Evaluation suite:** retrieval (Recall@k, MRR) and generation (citation validity, faithfulness) metrics with a golden CSV.
- **Deployment ready:** Alembic migrations, Dockerfile, and Docker Compose setup.
- **Observability hook:** optional Langfuse `@observe` tracing for agent turns, with a no-op fallback when Langfuse is unavailable.

## Architecture

```text
INGEST
  .md/.txt files -> chunker -> nomic-embed-text (Ollama)
                       |                |
                       v                v
             SQLite: chunks + FTS5 index + vector BLOBs (owner-scoped)

ASK
  question --+--> BM25 (FTS5) ----------+
             |                          +--> weighted RRF --> top-k chunks
             +--> embed -> cosine ------+                         |
                                                                  v
                  answer + citations <-- validation <-- LLM (OpenRouter)

AGENT
  user message + session history
        -> LLM planner -> tool call -> observation -> ... -> final answer
        tools: search_docs (real chunk text), fetch_url, calculator
```

- **Storage:** SQLite (`chunks` table with `owner`, FTS5 virtual table for BM25, and `FLOAT32` vector `BLOB`s in `embeddings`). Schema is managed by Alembic.
- **Embeddings:** `nomic-embed-text` via an OpenAI-compatible embeddings endpoint (Ollama by default).
- **Retrieval:** Weighted RRF (`rrf_k=60`, default BM25/vector weights `0.5/0.5`).
- **Generation:** OpenRouter-compatible chat completions with strict source-only grounding and citation validation.
- **Agent sessions:** keyed by `(owner, session_id)` and kept in memory for the process lifetime.

## Setup

1. Install dependencies with [`uv`](https://docs.astral.sh/uv/):
   ```bash
   uv sync
   ```
2. Pull the local embedding model in [Ollama](https://ollama.com):
   ```bash
   ollama pull nomic-embed-text
   ```
3. Configure environment variables:

   ```bash
   cp .env.example .env
   ```

   - `BASE_URL`: OpenAI-compatible LLM endpoint (default: `https://openrouter.ai/api/v1`)
   - `API_KEY`: OpenRouter API key (required for `ask`, `eval`, and `/agent`)
   - `MODEL`: LLM model slug
   - `EMBED_BASE_URL`: Embeddings base URL (default: `http://localhost:11434/v1`)
   - `EMBED_MODEL`: Embedding model name (default: `nomic-embed-text`)
   - `DB_PATH`: SQLite database path (default: `askdocs.db`)
   - `API_KEYS`: comma-separated `key:owner` pairs for HTTP API auth, e.g. `dev-key-alice:alice,dev-key-bob:bob`

4. Apply database migrations (optional locally; Docker runs this automatically):
   ```bash
   uv run alembic upgrade head
   ```

## Usage

Quick end-to-end demo (after setting up `.env`, API keys, and Ollama):

```bash
uv run askdocs ingest docs && uv run askdocs ask "How do you disable SSL verification in HTTPX?"
```

CLI commands:

```bash
# 1. Chunk and embed a folder of .md/.txt files
uv run askdocs ingest docs --db askdocs.db

# 2. Ask a question with grounded citations
uv run askdocs ask "What is the default timeout in HTTPX?" --top-k 5

# 3. Run the evaluation suite
uv run askdocs eval --golden evals/golden.csv --out evals/results.csv
```

### HTTP API

Start the API:

```bash
uv run uvicorn askdocs.api.main:app --reload
```

Protected endpoints require an `X-API-Key` header matching an entry in `API_KEYS`. `GET /health` is public.

| Method | Path | Description |
| :----- | :--- | :---------- |
| `GET` | `/health` | Health check |
| `POST` | `/ingest` | Ingest a folder for the authenticated owner |
| `POST` | `/ask` | Answer a question with citations and sources |
| `POST` | `/agent` | Multi-turn agent chat scoped by owner and `session_id` |

`POST /ask` request body:

| Field | Type | Default | Notes |
| :---- | :--- | :------ | :---- |
| `question` | string | required | Must be non-empty |
| `k` | integer | `5` | Between `1` and `20` |
| `mode` | string | `hybrid` | One of `bm25`, `vector`, `hybrid` |

Example request:

```json
{
  "question": "What is the default timeout?",
  "k": 5,
  "mode": "hybrid"
}
```

The response returns `question`, `answer`, `citations`, and `sources`:

```json
{
  "question": "What is the default timeout?",
  "answer": "The default timeout is 5.0 seconds [1].",
  "citations": ["alice:timeouts.md#0"],
  "sources": [
    {
      "doc": "timeouts.md",
      "chunk_id": "alice:timeouts.md#0",
      "score": 0.03278688524590164
    }
  ]
}
```

Example:

```bash
# Ingest documents for Alice
curl -X POST http://localhost:8000/ingest \
  -H "X-API-Key: dev-key-alice" \
  -H "Content-Type: application/json" \
  -d '{"folder": "docs"}'

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "X-API-Key: dev-key-alice" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the default timeout?", "k": 5, "mode": "hybrid"}'

# Chat with the agent
curl -X POST http://localhost:8000/agent \
  -H "X-API-Key: dev-key-alice" \
  -H "Content-Type: application/json" \
  -d '{"message": "What is 25 * 4?", "session_id": "demo"}'
```

### Docker

```bash
docker compose up --build
```

The compose setup stores SQLite data in the `askdocs_data` volume (`DB_PATH=/data/askdocs.db`) and points the container at an Ollama server running on the host via `EMBED_BASE_URL=http://host.docker.internal:11434/v1`.

Standalone `docker build` / `docker run` equivalent:

```bash
docker build -t askdocs .
docker run --rm -p 8000:8000 --env-file .env \
  -e DB_PATH=/data/askdocs.db \
  -e EMBED_BASE_URL=http://host.docker.internal:11434/v1 \
  -v askdocs_data:/data \
  askdocs
```

On Linux, add `--add-host=host.docker.internal:host-gateway` so the container can reach Ollama on the host.

## Project Structure

```text
src/askdocs/
  api/
    __init__.py
    config.py     pydantic-settings configuration
    schemas.py    Pydantic request/response models and SearchMode enum
    deps.py       Shared FastAPI dependencies (settings, HTTP client, owner auth)
    main.py       FastAPI app and lifespan-managed shared httpx.AsyncClient
    routers/
      health.py   GET /health
      ask.py      POST /ask
      ingest.py   POST /ingest
      agent.py    POST /agent
  auth.py         API-key auth and owner resolution
  agent.py        DocAgent loop and tools (search_docs, fetch_url, calculator)
  ingest.py       Document loading, chunking, embedding, SQLite writes
  retrieve.py     BM25, vector cosine, and weighted RRF hybrid search
  generate.py     Prompting, citation validation
  llm.py          Async LLM client with retries and backoff
  embed.py        Async embeddings client and fake offline embedder
  eval.py         Retrieval and generation evaluation
  cli.py          CLI entry point
migrations/       Alembic schema migrations
tests/            Pytest suite
evals/            Golden questions and evaluation results
```

## Evaluation Results (`k=5`, 20 Golden Questions)

Evaluated on 19 HTTPX documentation files (`17` answerable + `3` out-of-corpus abstain questions). With `17` answerable questions, one query shifts Recall@5 by about `0.059`, so these numbers describe this small corpus, not a general benchmark.

| Retrieval Mode | Recall@5 | MRR |
| :--- | :---: | :---: |
| **BM25 (SQLite FTS5)** | 0.941 | 0.706 |
| **Vector (`nomic-embed-text`)** | 0.941 | **0.882** |
| **Hybrid (equal RRF 50/50)** | **1.000** | 0.725 |
| **Hybrid (weighted RRF 30/70)** | 0.941 | 0.814 |

- **Citation validity:** `1.000` (all citations matched retrieved chunks; 3/3 unanswerable queries abstained)
- **Faithfulness (LLM-as-a-judge):** `0.950` (judged by the same model family)

**Trade-off:** Moving from equal to weighted RRF raised MRR from `0.725` to `0.814` but lowered Recall@5 from `1.000` to `0.941`. On this set, vector-only still has the best MRR at the same recall as weighted hybrid. The weights were compared on these same questions, so the gain may not carry over to new ones.

## What I'd Change for Production

- **Reranker:** Retrieve 20 candidates with hybrid search, rerank them with a cross-encoder, and measure whether MRR improves without losing recall.
- **Vector scale:** Replace SQLite and the full-table `numpy` scan with PostgreSQL and `pgvector` (HNSW index).
- **Distributed agent state:** Move in-memory agent sessions to Redis or a database so multiple API workers share conversation history.
- **Independent judge:** Use a stronger model from a different family for faithfulness to reduce self-preference bias.

## Running Tests

```bash
uv run pytest
uv run ruff check .
```
