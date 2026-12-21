"""Settings read from environment variables (see .env.example)."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./rag.db")
    # "tfidf" (default, no downloads/API key) or "sentence-transformers"
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "tfidf")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    # "memory" (default cosine search) or "faiss"
    vector_backend: str = os.getenv("VECTOR_BACKEND", "memory")
    chunk_size_words: int = int(os.getenv("CHUNK_SIZE_WORDS", "180"))
    chunk_overlap_words: int = int(os.getenv("CHUNK_OVERLAP_WORDS", "40"))
    # Optional LLM answer generation. Off by default: extractive answers need no key.
    llm_enabled: bool = os.getenv("LLM_ENABLED", "false").lower() == "true"
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")


settings = Settings()
