"""Retrieval and answer synthesis for inventory intelligence queries."""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from functools import cached_property
from statistics import mean
from typing import Any

import chromadb

warnings.filterwarnings(
    "ignore",
    message="Core Pydantic V1 functionality isn't compatible with Python 3.14 or greater.",
    category=UserWarning,
)
from langchain_core.prompts import PromptTemplate

from inventory_rag.config import Settings, get_settings
from inventory_rag.embeddings import EmbeddingProvider, build_embedding_provider


ANSWER_PROMPT = PromptTemplate.from_template(
    """You are an inventory intelligence analyst.
Answer the user's question using only the retrieved inventory records.
Call out stockout risk, replenishment actions, sales momentum, and data limitations when relevant.

Question:
{question}

Retrieved records:
{context}

Answer with a concise business recommendation and cite SKU/store/date evidence.
"""
)


@dataclass(frozen=True)
class RetrievedRecord:
    id: str
    document: str
    metadata: dict[str, Any]
    distance: float | None


class InventoryRAG:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = chromadb.PersistentClient(path=str(self.settings.chroma_path))
        self.collection = self.client.get_or_create_collection(name=self.settings.collection_name)

    @cached_property
    def embedding_provider(self) -> EmbeddingProvider:
        return build_embedding_provider(
            provider_name=self.settings.embedding_provider,
            dimensions=self.settings.embedding_dimensions,
            openai_model=self.settings.openai_embedding_model,
        )

    def search(self, query: str, top_k: int | None = None, filters: dict[str, Any] | None = None) -> list[RetrievedRecord]:
        query_embedding = self.embedding_provider.embed_query(query)
        where = self._chroma_where(filters)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k or self.settings.default_top_k,
            where=where or None,
            include=["documents", "metadatas", "distances"],
        )

        records: list[RetrievedRecord] = []
        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        for idx, doc_id in enumerate(ids):
            records.append(
                RetrievedRecord(
                    id=doc_id,
                    document=documents[idx],
                    metadata=metadatas[idx],
                    distance=distances[idx] if idx < len(distances) else None,
                )
            )
        return records

    def _chroma_where(self, filters: dict[str, Any] | None) -> dict[str, Any]:
        clean_filters = {key: value for key, value in (filters or {}).items() if value not in (None, "")}
        if len(clean_filters) <= 1:
            return clean_filters
        return {"$and": [{key: value} for key, value in clean_filters.items()]}

    def answer(self, question: str, top_k: int | None = None, filters: dict[str, Any] | None = None) -> dict[str, Any]:
        records = self.search(question, top_k=top_k, filters=filters)
        context = "\n\n".join(f"[{idx + 1}] {record.document}" for idx, record in enumerate(records))
        prompt = ANSWER_PROMPT.format(question=question, context=context or "No records retrieved.")

        if self.settings.llm_provider == "openai" and os.getenv("OPENAI_API_KEY"):
            answer_text = self._openai_answer(prompt)
        else:
            answer_text = self._extractive_answer(question, records)

        return {
            "question": question,
            "answer": answer_text,
            "sources": [self._source_payload(record) for record in records],
        }

    def _openai_answer(self, prompt: str) -> str:
        from openai import OpenAI

        client = OpenAI()
        response = client.chat.completions.create(
            model=self.settings.openai_chat_model,
            messages=[
                {"role": "system", "content": "You answer inventory analytics questions with grounded evidence."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content or ""

    def _extractive_answer(self, question: str, records: list[RetrievedRecord]) -> str:
        if not records:
            return (
                "I could not find matching inventory records. Re-run ingestion or broaden the query/filter, "
                "then ask again."
            )

        units_sold = [int(record.metadata.get("units_sold", 0)) for record in records]
        stockouts = [record for record in records if record.metadata.get("stockout_flag")]
        low_stock = [
            record
            for record in records
            if int(record.metadata.get("on_hand", 0)) <= int(record.metadata.get("reorder_point", 0))
        ]
        days_supply = [float(record.metadata.get("days_of_supply", 0.0)) for record in records]
        top = records[0].metadata

        recommendation = "monitor demand and keep current replenishment cadence"
        if stockouts:
            recommendation = "prioritize urgent replenishment for the stockout SKUs"
        elif low_stock:
            recommendation = "place replenishment orders for SKUs below reorder point"
        elif mean(days_supply) > 45:
            recommendation = "review excess inventory and consider markdowns or transfer"

        evidence = "; ".join(
            (
                f"{record.metadata.get('sku')} at {record.metadata.get('store_id')} on {record.metadata.get('date')} "
                f"had {record.metadata.get('on_hand')} on hand, sold {record.metadata.get('units_sold')}, "
                f"stockout={record.metadata.get('stockout_flag')}"
            )
            for record in records[:3]
        )

        return (
            f"For '{question}', the closest {len(records)} records point to {recommendation}. "
            f"Average matched units sold: {mean(units_sold):.1f}; average days of supply: {mean(days_supply):.1f}; "
            f"stockout records: {len(stockouts)}; low-stock records: {len(low_stock)}. "
            f"Top match is {top.get('sku')} in {top.get('category')} / {top.get('region')}. "
            f"Evidence: {evidence}."
        )

    def _source_payload(self, record: RetrievedRecord) -> dict[str, Any]:
        return {
            "id": record.id,
            "distance": record.distance,
            "sku": record.metadata.get("sku"),
            "date": record.metadata.get("date"),
            "store_id": record.metadata.get("store_id"),
            "category": record.metadata.get("category"),
            "region": record.metadata.get("region"),
            "stockout_flag": record.metadata.get("stockout_flag"),
            "on_hand": record.metadata.get("on_hand"),
            "reorder_point": record.metadata.get("reorder_point"),
            "document": record.document,
        }
