from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from src.config import Settings
from src.rag_service import (
    FALLBACK_NO_CONTEXT_MESSAGE,
    EnterpriseRAGService,
    RAGServiceError,
    extract_cited_indices,
    normalize_embedding_model,
)
from src.retrieval import RetrievalConfig


class FakeVectorStore:
    def __init__(self, hits: list[tuple[Document, float]] | None = None) -> None:
        self._records: dict[str, tuple[Document, float]] = {}
        self._next_idx = 0
        for doc, score in hits or []:
            self._next_idx += 1
            self._records[f"id-{self._next_idx}"] = (doc, score)

    def get(self, where=None, limit=None, include=None):
        items = list(self._records.items())
        if where:
            for key, value in where.items():
                items = [(k, v) for k, v in items if v[0].metadata.get(key) == value]
        if limit is not None:
            items = items[:limit]
        return {
            "ids": [k for k, _ in items],
            "documents": [v[0].page_content for _, v in items],
            "metadatas": [v[0].metadata for _, v in items],
        }

    def add_documents(self, docs, ids):
        for doc, doc_id in zip(docs, ids):
            self._records[doc_id] = (doc, 0.88)

    def delete(self, ids):
        for doc_id in ids:
            self._records.pop(doc_id, None)

    def delete_collection(self):
        self._records.clear()

    def similarity_search_with_relevance_scores(self, query: str, k: int = 5):
        # Simple deterministic ranking: boost docs sharing query tokens.
        q_tokens = set(query.lower().split())
        scored = []
        for doc, base_score in self._records.values():
            overlap = len(q_tokens & set(doc.page_content.lower().split()))
            scored.append((doc, min(1.0, base_score + 0.02 * overlap)))
        scored.sort(key=lambda pair: -pair[1])
        return scored[:k]


class FakeLLM:
    def __init__(self, response_text: str = "Remote work is up to 3 days per week [1].") -> None:
        self.response_text = response_text
        self.calls: list[list] = []

    def invoke(self, messages):
        self.calls.append(messages)
        if any("Rewrite the user's latest question" in str(m.content) for m in messages):
            return SimpleNamespace(content="remote work policy for contractors")
        return SimpleNamespace(content=self.response_text)

    def stream(self, messages):
        self.calls.append(messages)
        for token in self.response_text.split(" "):
            yield SimpleNamespace(content=token + " ")


def _make_service(tmp_path: Path, hits=None, llm=None) -> EnterpriseRAGService:
    settings = Settings(chroma_directory=tmp_path / "chroma", retry_attempts=1, retry_base_delay_seconds=0.0)
    return EnterpriseRAGService(
        api_key="test-key",
        workspace_id="ws_test123",
        settings_override=settings,
        store=FakeVectorStore(hits),
        llm=llm or FakeLLM(),
        embeddings=object(),
    )


def test_citation_label_includes_available_metadata():
    document = Document(
        page_content="A policy excerpt.",
        metadata={"source": "employee-handbook.pdf", "page": 4, "section": "HR-204", "chunk": 7},
    )
    assert (
        EnterpriseRAGService._citation_label(document)
        == "employee-handbook.pdf · page 4 · HR-204 · chunk 7"
    )


def test_citation_label_supports_text_only_documents():
    document = Document(page_content="A policy excerpt.", metadata={"source": "policy.txt", "chunk": 1})
    assert EnterpriseRAGService._citation_label(document) == "policy.txt · chunk 1"


def test_normalize_embedding_model_adds_models_prefix():
    assert normalize_embedding_model("gemini-embedding-001") == "models/gemini-embedding-001"
    assert normalize_embedding_model("models/gemini-embedding-001") == "models/gemini-embedding-001"


def test_extract_cited_indices_ignores_fabricated_numbers():
    assert extract_cited_indices("See [1] and [3] and [99] and [0].", max_index=3) == {1, 3}


def test_ingest_deduplicates_and_replaces_updated_filename(tmp_path: Path):
    svc = _make_service(tmp_path)
    r1 = svc.ingest_bytes([("policy.txt", b"Version 1 remote work policy.")])
    assert r1.added_files == ["policy.txt"]
    assert r1.replaced_files == []

    # Exact duplicate is skipped.
    r2 = svc.ingest_bytes([("policy.txt", b"Version 1 remote work policy.")])
    assert r2.skipped_files == ["policy.txt"]
    assert r2.added_files == []

    # Same filename with new content replaces older chunks.
    r3 = svc.ingest_bytes([("policy.txt", b"Version 2 remote work policy.")])
    assert r3.added_files == ["policy.txt"]
    assert r3.replaced_files == ["policy.txt"]
    assert svc.chunk_count() == 1


def test_delete_document_removes_only_target_source(tmp_path: Path):
    svc = _make_service(tmp_path)
    svc.ingest_bytes([("a.txt", b"Alpha doc"), ("b.txt", b"Beta doc")])
    assert svc.source_names() == ["a.txt", "b.txt"]

    deleted = svc.delete_document("a.txt")
    assert deleted == 1
    assert svc.source_names() == ["b.txt"]


def test_answer_returns_fallback_when_no_chunk_clears_threshold(tmp_path: Path):
    doc = Document(page_content="Unrelated cafeteria menu", metadata={"source": "cafe.txt", "chunk": 1})
    svc = _make_service(tmp_path, hits=[(doc, 0.05)])

    ans = svc.answer(
        "What is the encryption standard?",
        retrieval_config=RetrievalConfig(mode="vector", top_k=3, min_relevance_score=0.5),
    )
    assert ans.used_fallback is True
    assert ans.text == FALLBACK_NO_CONTEXT_MESSAGE
    assert ans.citations == []


def test_answer_rewrites_followup_and_marks_cited_sources(tmp_path: Path):
    doc = Document(
        page_content="Contractors require VP approval for remote work.",
        metadata={"source": "handbook.pdf", "page": 2, "chunk": 1, "document_id": "abc"},
    )
    llm = FakeLLM("Contractors need VP approval [1].")
    svc = _make_service(tmp_path, hits=[(doc, 0.9)], llm=llm)

    ans = svc.answer(
        "What about contractors?",
        conversation_history=[
            {"role": "user", "content": "What is the remote work policy?"},
            {"role": "assistant", "content": "Employees can work remotely 3 days a week."},
        ],
        retrieval_config=RetrievalConfig(mode="vector", top_k=3, min_relevance_score=0.2),
    )
    assert ans.search_query == "remote work policy for contractors"
    assert ans.citations[0].cited is True
    assert ans.citations[0].page == 2
    # Ensure untrusted document text is placed inside HumanMessage <context>, not SystemMessage.
    final_call = llm.calls[-1]
    assert doc.page_content not in final_call[0].content
    assert "<context>" in final_call[-1].content
    assert doc.page_content in final_call[-1].content


def test_answer_rejects_empty_question_and_empty_kb(tmp_path: Path):
    svc = _make_service(tmp_path)
    with pytest.raises(RAGServiceError, match="Enter a question"):
        svc.answer("   ")
    with pytest.raises(RAGServiceError, match="Index at least one document"):
        svc.answer("What is the policy?")
