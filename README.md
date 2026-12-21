# RAG Document Q&A

![CI](https://github.com/shahza-najeeb/rag-document-qa/actions/workflows/ci.yml/badge.svg)

Ask questions over your own documents and get answers **with citations** to the
exact passages used. Built with FastAPI. Runs with **no API key and no model
download** by default; semantic embeddings, FAISS and LLM generation are
optional upgrades behind environment flags.

By [Shahza Najeeb](https://github.com/shahza-najeeb) — backend/full-stack developer.

## How RAG works here

```mermaid
flowchart LR
    A[Document<br/>paste / .txt / .md / .pdf] --> B[Chunking<br/>~180 words, 40 overlap]
    B --> C[Embeddings<br/>TF-IDF default]
    C --> D[(Vector index<br/>in-memory cosine / FAISS)]
    B --> E[(PostgreSQL / SQLite<br/>document + chunk metadata)]
    Q[Question] --> F[Embed query]
    F --> D
    D --> G[Top-k chunks]
    G --> H{LLM enabled?}
    H -- no --> I[Extractive answer<br/>sentences from sources]
    H -- yes --> J[LLM answer<br/>grounded in sources]
    I --> K[Answer + citations]
    J --> K
```

1. **Chunking** (`app/chunking.py`) — documents are split into ~180-word chunks
   with 40-word overlap, preferring sentence boundaries. Small chunks keep the
   retrieval signal sharp; overlap protects context on chunk boundaries.
2. **Embeddings** (`app/embeddings.py`) — default TF-IDF (1–2 grams) needs no
   key and is fully transparent. Set `EMBEDDING_PROVIDER=sentence-transformers`
   for semantic embeddings that match meaning, not just keywords.
3. **Retrieval** — cosine similarity over chunk vectors, top-k returned with
   scores. `VECTOR_BACKEND=faiss` swaps in a FAISS index for larger corpora.
4. **Answering** (`app/rag.py`) — by default the answer is *extractive*: the
   most relevant sentences from the retrieved chunks, each tagged `[1]`, `[2]`.
   Nothing is invented. With `LLM_ENABLED=true` and an OpenAI-compatible key,
   an LLM writes the answer from the same chunks and must cite them; any LLM
   failure falls back to the extractive answer.
5. **Citations** — every response includes document title, chunk id, score and
   an excerpt, so a reader can verify the answer in seconds.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
# Swagger UI: http://localhost:8000/docs
```

Or with Docker (API + PostgreSQL):

```bash
docker compose up --build
```

Try it with the fictional sample documents:

```bash
curl -X POST localhost:8000/api/documents/upload -F file=@samples/leave-policy.txt
curl -X POST localhost:8000/api/documents/upload -F file=@samples/onboarding-guide.txt

curl -X POST localhost:8000/api/ask -H 'Content-Type: application/json' \
  -d '{"question": "How many days of annual leave do employees get?"}'
```

Response (abridged):

```json
{
  "question": "How many days of annual leave do employees get?",
  "answer": "Every full-time employee receives 24 days of paid annual leave per calendar year. [1]",
  "answer_type": "extractive",
  "citations": [
    {"ref": 1, "document_title": "leave-policy.txt", "score": 0.42, "excerpt": "..."}
  ]
}
```

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health + active embedding provider |
| `POST` | `/api/documents` | Ingest `{title, text}` |
| `POST` | `/api/documents/upload` | Ingest `.txt` / `.md` / `.pdf` file |
| `GET` | `/api/documents` | List documents with chunk counts |
| `DELETE` | `/api/documents/{id}` | Delete a document and its chunks |
| `POST` | `/api/ask` | `{question, top_k}` → answer + citations |
| `GET` | `/api/stats` | Document/chunk counts |

## Configuration

Copy `.env.example` to `.env`. Key switches:

| Variable | Default | Options |
|---|---|---|
| `DATABASE_URL` | SQLite file | PostgreSQL via `postgresql+psycopg://...` |
| `EMBEDDING_PROVIDER` | `tfidf` | `sentence-transformers` (extra install) |
| `VECTOR_BACKEND` | `memory` | `faiss` (extra install) |
| `CHUNK_SIZE_WORDS` / `CHUNK_OVERLAP_WORDS` | `180` / `40` | tune per document type |
| `LLM_ENABLED` + `LLM_API_KEY` | `false` | OpenAI-compatible chat completions |

## Retrieval evaluation

A RAG system is only as good as its retrieval. `app/evaluation.py` implements
Recall@k, Precision@k and MRR over labelled questions, and
`python -m scripts.evaluate` runs them against the sample documents. In a real
deployment you would label 50–200 real questions, then tune chunk size, top-k
and the embedding model against these metrics before touching the LLM prompt.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Tests cover chunking, retrieval ranking, cited extractive answers, honest
no-match behaviour, deletion, evaluation metrics, and the full API flow
(including upload validation).

## Design decisions & limitations

- **Extractive by default** — zero hallucination risk and zero cost; the LLM is
  an optional fluency layer, never a source of facts.
- **Index rebuild on ingest** — simple and correct for a demo corpus. At scale,
  embed incrementally and store vectors in pgvector/Qdrant/FAISS on disk.
- **TF-IDF is lexical** — it misses synonyms ("holiday" vs "leave").
  Sentence-transformers fixes that at the cost of a model download.
- **No auth / multi-tenancy** — add JWT + per-user document scoping before
  exposing this to real users (see my other repos for that pattern).
- Sample documents are fictional; no real or personal data is included.

## Tech stack

Python 3.12 · FastAPI · SQLAlchemy · scikit-learn · PostgreSQL/SQLite ·
Docker · GitHub Actions · pytest
