# Askora

A Retrieval-Augmented Generation (RAG) enterprise knowledge assistant powered by **Google Gemini**, **LangChain**, **ChromaDB**, **BM25 + Reciprocal Rank Fusion (RRF)**, **Ragas**, and **Streamlit**. Upload internal documents, switch between vector and hybrid retrieval, ask follow-up questions with session-scoped memory, inspect cited source excerpts, and benchmark retrieval quality against a 30-question evaluation dataset.

## Key Features

- **Google Gemini integration**: Uses `ChatGoogleGenerativeAI` (`gemini-3.5-flash-lite` by default) and `GoogleGenerativeAIEmbeddings` (`gemini-embedding-001` by default) with automatic retry/backoff for transient rate limits and clear user-facing error handling.
- **Multi-document ingestion**: Upload multiple `PDF`, `DOCX`, `TXT`, and Markdown files with SHA-256 deduplication, automatic replacement when an updated file shares the same filename, and per-document removal.
- **Structure-aware extraction**: Extracts PDF page numbers, preserves DOCX paragraph-and-table reading order, and keeps Markdown heading breadcrumbs in chunk metadata.
- **Source citations & safe fallback**: Highlights which retrieved chunks were actually cited (`[1]`, `[2]`, ...) alongside filename, page number, section, relevance score, and HTML-escaped excerpts. Never fabricates citations and returns a clear fallback message when no sufficiently relevant context exists.
- **Hybrid retrieval (Vector + BM25 + RRF)**: Switch live between **Vector Similarity** (cosine distance in ChromaDB) and **Hybrid** retrieval combining dense vector search with `rank-bm25` keyword search via Reciprocal Rank Fusion (`RRF`). All parameters (`top_k`, candidate pool, `rrf_k`, weights, minimum relevance threshold) are configurable.
- **Conversational memory**: Maintains isolated chat history per browser session, rewrites follow-up questions into standalone search queries before retrieval, streams answers token by token, and includes a **Clear chat** button.
- **Ragas evaluation dashboard**: Includes a 30-question benchmark dataset (`eval/eval_dataset.json`) paired with a sample enterprise policy corpus (`eval/sample_corpus/`). Runs real Ragas evaluations for **Faithfulness**, **Answer Relevancy**, **Context Precision**, and **Context Recall**, compares Vector vs Hybrid on the exact same dataset, charts results in Streamlit, and saves every run to CSV under `storage/eval_results/`. No scores are hardcoded or fabricated.
- **Security hardening**: Untrusted retrieved context is placed inside `<context>` tags in the `HumanMessage` (not inside the `SystemMessage`), reducing indirect prompt-injection risk.

## Architecture

```mermaid
flowchart LR
    A[User uploads PDF/DOCX/TXT/MD] --> B[Structure-aware extraction]
    B --> C[Recursive chunking + metadata]
    C --> D[Gemini embeddings]
    D --> E[(ChromaDB cosine collection)]
    D --> K[BM25 keyword index]
    F[User question + chat history] --> G[Follow-up query rewrite]
    G --> H[Vector search]
    G --> I[BM25 search]
    E --> H
    K --> I
    H --> J[Reciprocal Rank Fusion]
    I --> J
    J --> L[Prompt-safe Gemini generation]
    L --> M[Streaming answer + cited sources]
```

## Project Structure

```text
.
├── app.py                         # Streamlit UI (Ask Assistant + Evaluation Dashboard)
├── src/
│   ├── config.py                  # Dynamic env-aware settings (Gemini, retrieval, eval)
│   ├── document_processing.py     # PDF/DOCX/TXT/MD extraction & chunking
│   ├── retrieval.py               # RetrievalConfig, BM25Index, and Reciprocal Rank Fusion
│   ├── rag_service.py             # Gemini RAG service, retries, memory, query rewrite, citations
│   └── evaluation.py              # Version-compatible Ragas runner, CSV export & comparison
├── eval/
│   ├── eval_dataset.json          # 30 curated Q&A items with reference answers & contexts
│   └── sample_corpus/             # 3 realistic enterprise policy docs backing the dataset
├── tests/                         # Unit tests for parsing, retrieval, RAG service & eval
├── requirements.txt               # Runtime dependencies
├── requirements-dev.txt           # Runtime + pytest + ruff
├── Dockerfile                     # Non-root container with healthcheck
├── .github/workflows/ci.yml       # Ruff lint, compileall, pytest
├── ARCHITECTURE.md                # Design decisions & trade-offs
├── SECURITY.md                    # Security notes & production checklist
└── docs/DEPLOYMENT.md             # Deployment guidance
```

## Local Setup

### 1. Prerequisites

- Python 3.10 or newer (Python 3.11/3.12 recommended)
- A Google Gemini API key from Google AI Studio (`GEMINI_API_KEY`)

### 2. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
```

Edit `.env` and set your Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here

# Optional overrides
CHAT_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=gemini-embedding-001
RETRIEVAL_MODE=hybrid
RETRIEVAL_COUNT=5
CANDIDATE_POOL_SIZE=15
RRF_K=60
VECTOR_WEIGHT=1.0
BM25_WEIGHT=1.0
MIN_RELEVANCE_SCORE=0.25
```

> **Note:** `GOOGLE_API_KEY` is also accepted as a fallback if `GEMINI_API_KEY` is unset. You can alternatively paste a session-only API key in the sidebar.

### 4. Run the application

```bash
streamlit run app.py
```

1. In **Ask Assistant**, upload one or more documents and click **Index documents**.
2. Adjust **Retrieval settings** in the sidebar to switch between **Hybrid (Vector + BM25 + RRF)** and **Vector Similarity**.
3. Ask questions and follow-ups; use **Clear chat** to reset conversation history without deleting indexed files.
4. Open the **Evaluation Dashboard** tab to run real Ragas evaluations on the 30-question dataset and compare Vector vs Hybrid retrieval. Every run exports a CSV under `storage/eval_results/`.

## Running Tests & Quality Checks

```bash
ruff check app.py src tests
python -m compileall app.py src tests
pytest -q
```

## Docker

```bash
docker build -t askora .
docker run --rm -p 8501:8501 --env-file .env -v "$(pwd)/storage:/app/storage" askora
```

Then open `http://localhost:8501`.

## Limitations & Next Steps

- Scanned PDFs require OCR before upload.
- Session-based workspace IDs provide application-level separation, not enterprise SSO/RBAC.
- Local ChromaDB storage is ideal for development/small teams; use a managed vector store for multi-node production deployments.
