# Advanced Caching FastAPI (Dockerized)

This demo adds **Semantic LLM Caching** (Qdrant vector DB) and **E2E caching** (SQLite) to your existing LangGraph/LangChain stack.

## Quickstart

1. Put a PDF in `./data/example.pdf` (relative to `docker-compose.yml`).
2. Export your OpenAI key in terminal:
   ```bash
   export OPENAI_API_KEY=sk-...   # Powers embeddings + LLM
   ```
3. Launch:
   ```bash
   cd /mnt/data/advanced_cache_app
   docker compose up --build
   ```

4. Health check:
   - http://localhost:8080/healthz

5. Ask:
   ```bash
   curl -X POST http://localhost:8080/ask      -H 'Content-Type: application/json'      -d '{"question":"What is this document about?","use_semantic_cache":true,"use_e2e_cache":true}'
   ```

## How caching works

- **Semantic Cache (Qdrant):** stores an embedding of the normalized prompt with payload `{ question, answer, doc_ids, model }`. 
  On queries, we search by vector and use a similarity threshold (`CACHE_SIM_THRESHOLD`, default `0.92`) plus a minimum context overlap check.

- **E2E Cache (SQLite):** hashes `(normalized_question, model, prompt_version, doc_ids)` to a stable key. 
  Useful when you want deterministic cache hits tied to the exact retrieval context.
  Default TTL is 7 days; change with `e2e_ttl_seconds` per request or via the E2ECache config.

- **LangChain LLM Cache:** additionally, we enable a **global SQLite cache for LangChain LLM calls** via your `setup_llm_cache(...)`.

This app uses your `ProductionRAGChain` for retrieval + generation and your `CacheBackedEmbeddings` for embedding caching.
