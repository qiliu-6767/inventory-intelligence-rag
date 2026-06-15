"""Embedding providers used by ingestion and query-time retrieval."""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from typing import Protocol


TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingProvider(Protocol):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""


@dataclass
class HashingEmbeddingProvider:
    """Local deterministic embedding provider.

    This is not meant to beat a hosted embedding model. Its job is to make the
    project demoable without API keys while preserving the same vector-store
    architecture used by a production RAG pipeline.
    """

    dimensions: int = 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        normalized = text.lower()
        tokens = TOKEN_RE.findall(normalized)

        for token in tokens:
            self._add_feature(vector, token, 1.0)
            if len(token) >= 4:
                for idx in range(len(token) - 3):
                    self._add_feature(vector, f"char:{token[idx:idx + 4]}", 0.35)

        for left, right in zip(tokens, tokens[1:]):
            self._add_feature(vector, f"bigram:{left}_{right}", 0.8)

        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    def _add_feature(self, vector: list[float], feature: str, weight: float) -> None:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "little") % self.dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign * weight


class OpenAIEmbeddingProvider:
    """OpenAI embedding provider selected with EMBEDDING_PROVIDER=openai."""

    def __init__(self, model: str) -> None:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")
        from openai import OpenAI

        self.client = OpenAI()
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_embedding_provider(
    provider_name: str,
    dimensions: int,
    openai_model: str,
) -> EmbeddingProvider:
    if provider_name == "openai":
        return OpenAIEmbeddingProvider(model=openai_model)
    if provider_name == "hash":
        return HashingEmbeddingProvider(dimensions=dimensions)
    raise ValueError(f"Unsupported embedding provider: {provider_name}")
