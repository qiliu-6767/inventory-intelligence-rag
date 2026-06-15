"""Runtime configuration for the Inventory Intelligence RAG service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    data_path: Path = Path(os.getenv("INVENTORY_DATA_PATH", "data/raw/inventory_sales.csv"))
    chroma_path: Path = Path(os.getenv("CHROMA_PATH", "data/chroma"))
    collection_name: str = os.getenv("CHROMA_COLLECTION", "inventory_records")
    embedding_provider: str = os.getenv("EMBEDDING_PROVIDER", "hash").lower()
    embedding_dimensions: int = int(os.getenv("EMBEDDING_DIMENSIONS", "384"))
    openai_embedding_model: str = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    llm_provider: str = os.getenv("LLM_PROVIDER", "extractive").lower()
    openai_chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", "6"))


def get_settings() -> Settings:
    return Settings()
