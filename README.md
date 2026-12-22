# askdocs

CLI Retrieval-Augmented Generation (RAG) assistant that indexes Markdown and text documents in SQLite, retrieves context using **BM25 + vector cosine hybrid search (RRF)**, generates grounded answers with chunk citations, and evaluates retrieval and generation quality separately.

## Architecture

- **Storage:** SQLite (`chunks` table, FTS5 virtual table for BM25, and `FLOAT32` vector `BLOB`s).
- **Embeddings:** Local `nomic-embed-text` via Ollama's OpenAI-compatible `/v1/embeddings` endpoint.
- **Retrieval:** Reciprocal Rank Fusion (`RRF`, `k=60`) merging SQLite FTS5 BM25 rankings and `numpy` cosine similarity rankings.
- **Generation:** OpenRouter chat completions with strict source-only grounding, Pydantic output validation, and hallucinated-citation filtering.

## Setup

1. Install dependencies with [`uv`](https://astral.sh):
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

   - `BASE_URL`: OpenAI-compatible LLM endpoint (default: `https://openrouter.ai`)
   - `API_KEY`: Your OpenRouter API key (required for `ask` and `eval`)
   - `MODEL`: LLM slug (default: `nvidia/nemotron-3.5-lightning:free`)
   - `EMBED_BASE_URL`: Ollama embeddings base URL (default: `http://localhost:11434/v1`)
   - `EMBED_MODEL`: Embedding model name (default: `nomic-embed-text`)
   - `DB_PATH`: SQLite database path (default: `askdocs.db`)

## Usage

```bash
# 1. Chunk and embed a folder of .md/.txt files
uv run askdocs ingest docs

# 2. Ask a question with grounded citations
uv run askdocs ask "What is the default timeout in HTTPX?"

# 3. Run the evaluation suite
uv run askdocs eval
```

## Evaluation Results (`k=5`, 20 Golden Questions)

Evaluated on 19 HTTPX documentation files (`17` answerable + `3` out-of-corpus abstain questions):

| Retrieval Mode                  | Recall@5  |  MRR  |
| :------------------------------ | :-------: | :---: |
| **BM25 (SQLite FTS5)**          |   0.941   | 0.706 |
| **Vector (`nomic-embed-text`)** |   0.941   | 0.882 |
| **Hybrid (RRF)**                | **1.000** | 0.725 |

- **Citation Validity:** `1.000` (all citations verified against retrieved chunks; 3/3 unanswerable queries properly abstained)
- **Faithfulness (LLM-as-a-Judge):** `0.950`

## Running Tests

```bash
uv run pytest
```
