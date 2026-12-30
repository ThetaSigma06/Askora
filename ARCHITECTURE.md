# Architecture and Design Decisions

## System goal

The system converts internal unstructured documents into a searchable knowledge base and answers questions strictly from retrieved evidence. Its core design priorities are **groundedness**, **hybrid recall**, **measurability (Ragas)**, and **clean local modularity**.

## Components

```mermaid
flowchart TD
    UI[Streamlit UI] --> Service[EnterpriseRAGService]
    UI --> Eval[Ragas Evaluation Runner]
    Service --> Parser[document_processing.py]
    Service --> Retrieval[retrieval.py: BM25 + RRF]
    Service --> Vector[(ChromaDB cosine)]
    Service --> Gemini[Google Gemini LLM & Embeddings]
    Eval --> Service
    Eval --> CSV[(storage/eval_results/*.csv)]
```

## Key design choices

| Decision | Benefit | Trade-off |
| --- | --- | --- |
| Google Gemini (`gemini-3.5-flash-lite` / `gemini-embedding-001`) | Low-latency, cost-effective generation and strong retrieval embeddings | Data is sent to Google's API unless routed through an enterprise-approved endpoint. |
| ChromaDB with `hnsw:space: cosine` | Consistent normalized similarity scores in `[0, 1]` | Local persistence is suited to single-node deployments. |
| Hybrid Vector + BM25 + RRF | Captures both semantic meaning and exact identifiers (e.g., `HR-204`, `SEC-301`, `FIN-202`) | Maintains a lightweight in-memory BM25 index synced to Chroma. |
| Follow-up query rewriting | Resolves pronouns and multi-turn references before retrieval | Adds one fast LLM call when chat history is present (can be toggled off). |
| `<context>` delimiters in `HumanMessage` | Reduces indirect prompt injection compared to interpolating untrusted text into `SystemMessage` | Prompting still requires user verification for high-stakes decisions. |
| Per-source replacement & deletion | Prevents stale/contradictory chunks when a document is updated | Filename collisions across unrelated files replace prior content unless unchecked. |
| Ragas evaluation dashboard + CSV | Real, reproducible Vector vs Hybrid comparisons on 30 grounded questions | Live runs consume Gemini API quota and time. |
| `st.session_state`-scoped service | Releases memory when starting a fresh workspace and keeps raw API keys out of global caches | Each browser session initializes its own lightweight service wrapper. |

## Evaluation methodology

- `eval/sample_corpus/` provides 3 realistic internal policy documents (Employee Handbook, IT Security Policy, Expense & Travel Policy).
- `eval/eval_dataset.json` defines 30 questions with exact verbatim `reference_contexts` verified by automated tests.
- `src/evaluation.py` runs `EnterpriseRAGService.answer()` against both `vector` and `hybrid` configs on the exact same dataset, scores outputs with Ragas (`Faithfulness`, `Answer Relevancy`, `Context Precision`, `Context Recall`), saves CSV reports, and computes `hybrid - vector` deltas. No scores are hardcoded or fabricated.
