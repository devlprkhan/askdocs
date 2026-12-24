# askdocs

CLI Retrieval-Augmented Generation (RAG) assistant that indexes Markdown and text documents in SQLite, retrieves context using **BM25 + vector cosine hybrid search (RRF)**, generates grounded answers with chunk citations, and evaluates retrieval and generation quality separately.

## Architecture

```text
INGEST
  .md/.txt files -> chunker -> nomic-embed-text (Ollama)
                       |                |
                       v                v
                  SQLite: chunks + FTS5 index + vector BLOBs

ASK
  question --+--> BM25 (FTS5) ----------+
             |                          +--> weighted RRF --> top-k chunks
             +--> embed -> cosine ------+                         |
                                                                  v
                  answer + citations <-- validation <-- LLM (OpenRouter)
```

- **Storage:** SQLite (`chunks` table, FTS5 virtual table for BM25, and `FLOAT32` vector `BLOB`s).
- **Embeddings:** Local `nomic-embed-text` via Ollama's OpenAI-compatible `/v1/embeddings` endpoint.
- **Retrieval:** Weighted Reciprocal Rank Fusion (`k=60`, BM25 `0.3`, vector `0.7`) merging SQLite FTS5 BM25 and `numpy` cosine similarity rankings.
- **Generation:** OpenRouter chat completions with strict source-only grounding, Pydantic output validation, and hallucinated-citation filtering.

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
   - `API_KEY`: Your OpenRouter API key (required for `ask` and `eval`)
   - `MODEL`: LLM slug (default: `nvidia/nemotron-3.5-lightning:free`)
   - `EMBED_BASE_URL`: Ollama embeddings base URL (default: `http://localhost:11434/v1`)
   - `EMBED_MODEL`: Embedding model name (default: `nomic-embed-text`)
   - `DB_PATH`: SQLite database path (default: `askdocs.db`)

## Usage

Quick end-to-end demo (after setting `API_KEY` in `.env` and starting Ollama):

```bash
uv run askdocs ingest docs && uv run askdocs ask "How do you disable SSL verification in HTTPX?"
```

Individual commands:

```bash
# 1. Chunk and embed a folder of .md/.txt files
uv run askdocs ingest docs

# 2. Ask a question with grounded citations
uv run askdocs ask "What is the default timeout in HTTPX?"

# 3. Run the evaluation suite
uv run askdocs eval
```

## Evaluation Results (`k=5`, 20 Golden Questions)

Evaluated on 19 HTTPX documentation files (`17` answerable + `3` out-of-corpus abstain questions). With `17` answerable questions, one query shifts Recall@5 by about `0.059`, so these numbers describe this small corpus, not a general benchmark.

| Retrieval Mode                  | Recall@5  |    MRR    |
| :------------------------------ | :-------: | :-------: |
| **BM25 (SQLite FTS5)**          |   0.941   |   0.706   |
| **Vector (`nomic-embed-text`)** |   0.941   | **0.882** |
| **Hybrid (equal RRF 50/50)**    | **1.000** |   0.725   |
| **Hybrid (weighted RRF 30/70)** |   0.941   |   0.814   |

- **Citation validity:** `1.000` (all citations matched retrieved chunks; 3/3 unanswerable queries abstained)
- **Faithfulness (LLM-as-a-judge):** `0.950` (judged by the same model family)

**Trade-off:** Moving from equal to weighted RRF raised MRR from `0.725` to `0.814` but lowered Recall@5 from `1.000` to `0.941`. On this set, vector-only still has the best MRR at the same recall as weighted hybrid. The weights were compared on these same questions, so the gain may not carry over to new ones.

## What I'd Change for Production

- **Reranker:** Retrieve 20 candidates with hybrid search, rerank them with a cross-encoder, and measure whether MRR improves without losing recall.
- **Vector scale:** Replace SQLite and the full-table `numpy` scan with PostgreSQL and `pgvector` (HNSW index).
- **Async concurrency:** Use `httpx.AsyncClient` with `asyncio.Semaphore` to speed up ingestion and evals, within provider rate limits.
- **Independent judge:** Use a stronger model from a different family for faithfulness to reduce self-preference bias.

## Running Tests

```bash
uv run pytest
```
