# Telecom Knowledge Assistant

A retrieval-augmented generation (RAG) application for asking questions about telecommunications PDF documents and checking answers against cited passages.

## Problem

Engineers searching long telecommunications standards and technical documents—such as GPON, XGS-PON, and fibre specifications—lose time finding relevant details. Answers also need to be verifiable against their source.

## Why RAG

The assistant retrieves passages from uploaded documents and gives those passages to the language model as context. Answers are grounded in that context, with source pages attached from retrieved metadata. If retrieval does not find sufficiently relevant passages, the application refuses to answer; the model is also instructed to refuse when the context does not contain an answer.

## How it works

1. A PDF is uploaded and its text is extracted page by page with PyMuPDF.
2. Each page is split into chunks of up to about 700 tokens, with 100 tokens of overlap. Page and document metadata are retained.
3. Chunks and questions are embedded locally with `sentence-transformers/all-MiniLM-L6-v2` by default (384 dimensions).
4. Chunk text, metadata, and vectors are stored in PostgreSQL with pgvector.
5. A question is embedded and matched to the top five chunks using cosine distance.
6. The retrieved passages are sent to an OpenAI-compatible LLM API. The model's passage references are mapped to source details from retrieved chunk metadata; page citations are not made up by the model.

```text
PDF upload
    |
    v
PyMuPDF page extraction -> page-aware chunking -> local embeddings
                                                     |
                                                     v
                                             PostgreSQL + pgvector
                                                     ^
                                                     |
Question -> embedding -> cosine top-5 retrieval -----+
                                  |
                                  v
                         OpenAI-compatible LLM
                                  |
                                  v
                     Answer + metadata-backed sources
```

## Tech stack

| Technology | Use |
|---|---|
| Python 3.12 | Application runtime |
| FastAPI | Backend API |
| Streamlit | User interface |
| PostgreSQL + pgvector | Document, chunk, and vector storage |
| SQLAlchemy | Database access and models |
| Docker Compose | Local PostgreSQL service |
| sentence-transformers | Local text embeddings |
| tiktoken | Token counting and chunking |
| PyMuPDF | PDF text extraction |

## Project structure

```text
.
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   ├── chat.py
│   │   │   └── documents.py
│   │   ├── ingestion/
│   │   │   ├── __init__.py
│   │   │   ├── chunker.py
│   │   │   ├── ingest.py
│   │   │   └── pdf_loader.py
│   │   ├── retrieval/
│   │   │   ├── __init__.py
│   │   │   ├── embeddings.py
│   │   │   ├── rag.py
│   │   │   └── search.py
│   │   ├── __init__.py
│   │   ├── database.py
│   │   └── main.py
│   └── __init__.py
├── documents/                 # Local PDFs; ignored by Git
├── docs/
│   └── screenshots/
│       └── .gitkeep
├── evaluation/                # Empty in this checkout
├── frontend/
│   └── app.py
├── tests/                     # Empty in this checkout
├── .env.example
├── .gitignore
├── docker-compose.yml
└── README.md
```

## Installation and run

The commands below are for Windows Command Prompt. Python 3.12, Git, and Docker Compose are expected to be available.

```bat
git clone https://github.com/litaiemali/telecom-knowledge-assistant.git
cd telecom-knowledge-assistant
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and set the values described below. The checked-in `.env.example` currently contains only:

| Variable | Meaning |
|---|---|
| `OPENAI_API_KEY` | API key used when OpenAI embeddings are selected. |
| `OPENAI_EMBEDDING_MODEL` | Embedding model name used by the OpenAI embedding provider; the template value is `text-embedding-3-small`. |

Local embeddings are the default (`EMBEDDING_PROVIDER=local`) and use `sentence-transformers/all-MiniLM-L6-v2`. The chat implementation also reads `LLM_MODEL` and `LLM_API_KEY`; `LLM_MODEL` must be set to enable answer generation. It supports `LLM_PROVIDER` (`openai` by default, or `anthropic`) and optional `LLM_BASE_URL` for an OpenAI-compatible endpoint. These LLM settings are not included in the current `.env.example`, so add the settings required by your provider to `.env`. The code also accepts `TOP_K` and `MIN_SCORE` to configure retrieval count and the refusal threshold.

> **Dependency file missing:** `requirements.txt` is not present in this checkout, so `pip install -r requirements.txt` cannot run until that file is provided.
>
> **Keep secrets private:** Never commit `.env` or API keys. `.env` is ignored by Git; keep it that way.

Start PostgreSQL with Docker Compose:

```bat
docker compose up -d
```

In one activated Command Prompt, start the backend:

```bat
uvicorn backend.app.main:app --reload
```

In a second activated Command Prompt, start the Streamlit interface:

```bat
streamlit run frontend/app.py
```

The Streamlit app uses `http://127.0.0.1:8000` as its backend URL by default.

## API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check. |
| `POST` | `/chat` | Answer a question from indexed documents, returning answer, sources, and retrieved passages. |
| `POST` | `/search` | Return retrieved passages without calling the LLM. |
| `POST` | `/documents/upload` | Upload and index a PDF. |
| `GET` | `/documents` | List indexed documents and their chunk counts. |
| `DELETE` | `/documents/{document_id}` | Delete a document and its chunks. |

## Screenshots

<!-- Add your PNG files to docs/screenshots/ with these exact names -->

![Cited answer](docs/screenshots/chat-olt-answer.png)

![Retrieved passages expander](docs/screenshots/retrieved-passages.png)

![Refusal on a question outside the documents](docs/screenshots/out-of-scope-refusal.png)

![Document management sidebar](docs/screenshots/documents-list.png)

## Example questions and answers

Fill in this table after testing the application.

| Question | Expected behaviour | Source |
|---|---|---|
|  |  |  |

## Roadmap

### Done

1. PDF ingestion
2. Page-aware chunking
3. Embeddings
4. pgvector storage
5. RAG pipeline
6. FastAPI + Streamlit

### Planned

- Hybrid search (vector + PostgreSQL full-text search with Reciprocal Rank Fusion)
- Reranking
- LangGraph agent with document search, page lookup, and optical link budget calculator tools
- Evaluation (Recall@K, MRR, citation accuracy, faithfulness, and latency)
- Cloud deployment

## Evaluation results

| Retrieval strategy | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|
| Vector search only (baseline) | 0.75 | 0.80 | 0.95 | 0.640 |
| Hybrid: vector + PostgreSQL full-text (RRF) | 0.75 | 0.80 | 0.90 | 0.571 |
| **Vector + cross-encoder reranking (pool 30)** | **0.90** | **0.90** | **1.00** | **0.754** |

Evaluated on 20 manually labelled questions over 2 ITU-T standards. Plain full-text ranking
added noise because one document has about 7x more chunks than the other; reranking the
top 30 candidates with a cross-encoder gave the largest gain.

## Limitations

- Scanned PDFs need OCR; OCR is not supported yet.
- Page-level chunking can split sentences across pages.
- The default embedding model is small.
- Free LLM tiers may have rate limits.
- Citations use the PDF page index, not the page number printed on the document.

## Documents and licensing

PDFs are not included in the repository. Obtain public documents, such as ITU-T G.984.1 and ITU-T G.9807.1, from their official sources and follow their terms of use. The `documents/` directory is ignored by Git so local PDFs are not added to commits.
