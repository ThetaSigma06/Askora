import pytest
from langchain_core.documents import Document

from src.retrieval import (
    BM25Index,
    RetrievalConfig,
    RetrievedChunk,
    reciprocal_rank_fusion,
    tokenize_for_bm25,
)


def test_tokenize_preserves_hyphenated_policy_codes():
    tokens = tokenize_for_bm25("See policy HR-204 and SEV-1 SLA.")
    assert "hr-204" in tokens
    assert "hr" in tokens
    assert "204" in tokens
    assert "sev-1" in tokens


def test_retrieval_config_validation():
    with pytest.raises(ValueError, match="Unsupported retrieval mode"):
        RetrievalConfig(mode="invalid")  # type: ignore[arg-type]

    cfg = RetrievalConfig(mode="hybrid", top_k=5, candidate_pool_size=2)
    assert cfg.candidate_pool_size == 5


def test_reciprocal_rank_fusion_boosts_chunks_ranked_by_both_retrievers():
    doc_a = Document(page_content="Policy HR-204 remote work", metadata={"source": "a.md", "chunk": 1})
    doc_b = Document(page_content="Expense limit FIN-108", metadata={"source": "b.md", "chunk": 1})
    doc_c = Document(page_content="Security SLA SEC-301", metadata={"source": "c.md", "chunk": 1})

    vector_results = [
        RetrievedChunk(chunk_id="a", document=doc_a, score=0.90, method="vector", vector_score=0.90, vector_rank=1),
        RetrievedChunk(chunk_id="b", document=doc_b, score=0.80, method="vector", vector_score=0.80, vector_rank=2),
    ]
    bm25_results = [
        RetrievedChunk(chunk_id="b", document=doc_b, score=1.00, method="bm25", bm25_score=3.5, bm25_rank=1),
        RetrievedChunk(chunk_id="c", document=doc_c, score=0.70, method="bm25", bm25_score=2.1, bm25_rank=2),
    ]

    fused = reciprocal_rank_fusion(vector_results, bm25_results, rrf_k=60, top_k=3)

    assert [item.chunk_id for item in fused] == ["b", "a", "c"]
    assert fused[0].vector_rank == 2
    assert fused[0].bm25_rank == 1
    assert fused[0].method == "hybrid"
    assert 0.0 < fused[0].score <= 1.0


def test_bm25_index_finds_exact_policy_code():
    pytest.importorskip("rank_bm25")
    docs = [
        Document(page_content="Standard PTO accrual is 20 days under policy HR-302.", metadata={"source": "hr.md"}),
        Document(page_content="Remote work allows 3 days per week under policy HR-204.", metadata={"source": "hr.md"}),
    ]
    index = BM25Index(chunk_ids=["c1", "c2"], documents=docs)
    hits = index.search("What does HR-204 say?", top_k=2)

    assert hits
    assert hits[0].chunk_id == "c2"
    assert hits[0].bm25_rank == 1
