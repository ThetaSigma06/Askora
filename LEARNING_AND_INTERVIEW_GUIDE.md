# Learning and Interview Guide

This guide explains the project in simple terms so you can understand, extend, and accurately discuss it in an interview. Read the code alongside this document and run the application with your own sample files.

## One-minute project explanation

> I built an Enterprise Knowledge Assistant using Retrieval-Augmented Generation. Users upload company documents such as policies or manuals, and the system converts the text into embeddings stored in ChromaDB. When a user asks a question, the app retrieves the most relevant chunks, sends only those chunks with the question to the LLM, and displays an answer with source evidence. This reduces hallucination compared with asking a general LLM directly.

## The business problem

Companies store important knowledge in PDFs, handbooks, standard operating procedures, and technical manuals. Finding an exact answer takes time, while a general LLM may give an answer that sounds convincing but is not in the company policy. The application creates a conversational search layer over approved documents.

## Key terms in plain language

| Term | Simple definition | How it appears here |
| --- | --- | --- |
| LLM | A model that generates human-like text. | OpenAI chat model generates the final answer. |
| Embedding | A list of numbers representing a text's meaning. | Each document chunk and user question become embeddings. |
| Vector database | A database that finds vectors with similar meaning. | ChromaDB stores and searches chunk embeddings. |
| RAG | Retrieve relevant knowledge before generating an answer. | The question triggers retrieval before the LLM is called. |
| Chunk | A manageable section of a long document. | Documents are split into 900-character chunks. |
| Metadata | Extra information stored with a chunk. | Filename, page, chunk number, and document hash. |
| Hallucination | An answer invented by an LLM without evidence. | The system prompt limits the LLM to retrieved context. |

## Build process, step by step

### 1. Define the scope

The first decision was to build for text-based enterprise documents, not a generic internet chatbot. That decision drives the most important requirement: every answer must come from the uploaded knowledge base.

### 2. Build the ingestion pipeline

The app accepts PDF, DOCX, TXT, and Markdown because these are common workplace formats. In `src/document_processing.py`, PDF text is extracted page by page, DOCX text comes from paragraphs and tables, and simple text files are decoded directly.

The parser keeps source information with every extracted document. This is important because source metadata becomes visible evidence later.

### 3. Split documents into chunks

An LLM cannot receive an entire employee handbook efficiently. The application uses LangChain's `RecursiveCharacterTextSplitter` to make chunks of 900 characters with a 150-character overlap.

The overlap is intentional. Imagine a rule that starts near the end of one chunk and finishes at the beginning of the next. Overlap gives both chunks enough surrounding context to preserve the rule's meaning.

### 4. Generate embeddings and store them

The app sends each chunk to the embedding model. The returned numeric vector is stored by ChromaDB together with the text and metadata. On a later question, semantic search can find “annual leave rules” even if the question says “vacation policy,” because embeddings compare meaning rather than exact words only.

### 5. Retrieve before generation

When a user sends a question, the same embedding model represents the question as a vector. ChromaDB searches the active workspace collection and returns the five most relevant chunks. Only those chunks are placed in the prompt.

This is the core RAG pattern:

```text
Question → Embed question → Retrieve related chunks → Give chunks to LLM → Answer with evidence
```

### 6. Enforce grounded answers

`src/rag_service.py` creates a system instruction telling the LLM to answer only from supplied context, identify missing information, and cite context block numbers. Temperature is set to zero to make output more repeatable.

The interface separately shows source cards from the retrieval result. This is better than relying only on generated citations because the UI has direct access to the original retrieved documents.

### 7. Add product safeguards

The project rejects empty files, unsupported formats, encrypted PDFs, and scanned PDFs without extractable text. It uses a SHA-256 hash to prevent embedding the same file twice. It partitions each browser session into a random ChromaDB workspace collection so that an ordinary user does not search another session's documents.

### 8. Make it deployable and testable

The repository contains `requirements.txt`, `.env.example`, a Dockerfile, unit tests, and GitHub Actions. This turns a notebook-style prototype into an application somebody else can run and evaluate.

## Files to know before an interview

| File | What to explain |
| --- | --- |
| `app.py` | Streamlit UI, session state, upload flow, chat history, sources, and workspace controls. |
| `src/document_processing.py` | Extension validation, file-specific extraction, metadata preservation, and recursive chunking. |
| `src/rag_service.py` | ChromaDB collection, deduplication, semantic retrieval, prompt construction, and answer citations. |
| `src/config.py` | Central chunking, retrieval, model, and storage settings. |
| `ARCHITECTURE.md` | Trade-offs and the path from a local project to production. |
| `SECURITY.md` | Current boundaries and what must change for real confidential data. |

## Likely interview questions and strong answers

### What is RAG and why did you use it?

RAG combines retrieval with generation. Instead of expecting the LLM to already know private company data, I retrieve relevant chunks from uploaded documents and provide them as context. This gives the model current domain knowledge and reduces unsupported responses.

### Why not fine-tune the model?

Fine-tuning is expensive to repeat when documents change, and it is less transparent for factual lookup. RAG lets me add or remove documents immediately, preserve source metadata, and show users where information came from. Fine-tuning can still help for style or specialised tasks, but it is not my first choice for changing internal knowledge.

### Why did you choose ChromaDB?

ChromaDB is easy to run locally, supports metadata, and persists vectors to disk. It is a practical choice for development and portfolio work. At larger scale I would evaluate managed Qdrant, Pinecone, Weaviate, or PostgreSQL with vector search based on scale, cost, filtering, latency, and operational requirements.

### How do embeddings help retrieval?

Embeddings capture semantic meaning as vectors. Similar concepts end up closer in vector space, so a question can find relevant policy text even when it uses different words. This is stronger than pure keyword matching for natural-language questions.

### How did you choose chunk size and overlap?

I started with 900 characters and a 150-character overlap as a balanced default. The chunk needs enough context to contain a complete idea but must stay small enough for precise retrieval and prompt limits. I would tune these values using a real evaluation dataset because contracts, support articles, and code have different structures.

### How do you reduce hallucinations?

I retrieve evidence before generation, pass only that evidence in a strict system prompt, set a deterministic temperature, request missing-information responses when the evidence is insufficient, and show the retrieved source excerpts. These reduce hallucinations, but I would never claim they eliminate it completely.

### What happens when the answer is not in the documents?

The prompt directs the model to say what information is missing rather than invent an answer. A next improvement would use a calibrated relevance threshold or a separate answerability classifier before calling the LLM.

### How do you handle document updates and duplicates?

The app creates a SHA-256 hash from the file content. If that hash already exists in the workspace collection, it skips re-indexing. For a production system I would track document versions, delete old chunk IDs, and re-index only changed files.

### How is the data secured?

For this version, local storage is ignored by Git, uploads are bounded, and workspaces are separated by random collection identifiers. I clearly distinguish that from production-grade security. A production design needs SSO, ACL filtering during retrieval, encryption, managed secrets, audit logs, and an organisation-approved model provider.

### What are the project's limitations?

It does not provide OCR for scanned PDFs, authentication, role-based access, hybrid search, reranking, asynchronous ingestion, or enterprise observability. These are deliberate next steps, not features I would claim already exist.

## Demo script for a project walkthrough

1. Start the app and point out the empty workspace status.
2. Upload a short policy document and select **Index documents**.
3. Explain that the app extracts text, chunks it, creates embeddings, and stores them locally in ChromaDB.
4. Ask a direct question whose answer appears in the file.
5. Open **Retrieved sources** and show the filename, page/chunk, excerpt, and relevance.
6. Ask a follow-up question to show recent conversation context.
7. Ask something absent from the document and explain that the assistant should identify missing evidence instead of guessing.
8. Show the source files, test command, Dockerfile, CI workflow, and security limitations.

## Improvements you can implement next

Choose one or two extensions, implement them yourself, and be ready to explain the trade-offs:

- Add OCR with a separate background worker for scanned PDFs.
- Add hybrid retrieval by combining BM25 keyword matches with vector similarity.
- Add a reranker to improve the ordering of the retrieved top-k chunks.
- Add document tags and metadata filters for department or policy type.
- Build a small question-and-answer evaluation set and track retrieval recall and answer groundedness.
- Use a managed vector database and add authenticated multi-user access.
- Stream answer tokens to the UI and collect user feedback.

## Honest interview guidance

The strongest resume project discussion comes from understanding and extending the code yourself. Run it, test it with documents you know, change a parameter, and practice explaining the trade-offs above. Be clear about which capabilities are implemented today and which are future improvements.

