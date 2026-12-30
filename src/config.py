from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


def get_gemini_api_key() -> str:
    """Read Gemini API key from environment (GEMINI_API_KEY or GOOGLE_API_KEY)."""
    return (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()


@dataclass(frozen=True)
class Settings:
    chroma_directory: Path = Path("storage/chroma")
    collection_prefix: str = "askora"
    chunk_size: int = 900
    chunk_overlap: int = 150
    retrieval_count: int = 5
    retrieval_mode: str = "hybrid"
    candidate_pool_size: int = 15
    rrf_k: int = 60
    vector_weight: float = 1.0
    bm25_weight: float = 1.0
    min_relevance_score: float = 0.25
    max_file_size_bytes: int = 25 * 1024 * 1024
    max_files_per_upload: int = 15
    chat_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    answer_max_tokens: int = 1024
    max_history_messages: int = 8
    retry_attempts: int = 3
    retry_base_delay_seconds: float = 1.0
    eval_dataset_path: Path = Path("eval/eval_dataset.json")
    eval_sample_corpus_dir: Path = Path("eval/sample_corpus")
    eval_results_dir: Path = Path("storage/eval_results")

    @classmethod
    def from_env(cls) -> Settings:
        mode = os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower()
        if mode not in {"vector", "hybrid"}:
            mode = "hybrid"
        return cls(
            chroma_directory=Path(os.getenv("CHROMA_DIRECTORY", "storage/chroma")),
            collection_prefix=os.getenv("COLLECTION_PREFIX", "askora").strip() or "askora",
            chunk_size=_env_int("CHUNK_SIZE", 900),
            chunk_overlap=_env_int("CHUNK_OVERLAP", 150),
            retrieval_count=_env_int("RETRIEVAL_COUNT", 5),
            retrieval_mode=mode,
            candidate_pool_size=_env_int("CANDIDATE_POOL_SIZE", 15),
            rrf_k=_env_int("RRF_K", 60),
            vector_weight=_env_float("VECTOR_WEIGHT", 1.0),
            bm25_weight=_env_float("BM25_WEIGHT", 1.0),
            min_relevance_score=_env_float("MIN_RELEVANCE_SCORE", 0.25),
            chat_model=os.getenv("CHAT_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
            embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip() or "gemini-embedding-001",
            answer_max_tokens=_env_int("ANSWER_MAX_TOKENS", 1024),
            max_history_messages=_env_int("MAX_HISTORY_MESSAGES", 8),
            retry_attempts=_env_int("RETRY_ATTEMPTS", 3),
            retry_base_delay_seconds=_env_float("RETRY_BASE_DELAY_SECONDS", 1.0),
        )


def get_settings() -> Settings:
    """Return a fresh Settings snapshot reflecting current environment variables."""
    return Settings.from_env()


settings = Settings.from_env()
