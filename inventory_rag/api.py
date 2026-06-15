"""FastAPI service exposing inventory RAG queries."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from inventory_rag.config import get_settings
from inventory_rag.rag import InventoryRAG


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, examples=["Which electronics SKUs are at risk of stockout?"])
    top_k: int = Field(default=6, ge=1, le=25)
    sku: str | None = None
    category: str | None = None
    region: str | None = None
    store_id: str | None = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=3)
    top_k: int = Field(default=6, ge=1, le=25)
    category: str | None = None
    region: str | None = None


class Source(BaseModel):
    id: str
    distance: float | None
    sku: str | None
    date: str | None
    store_id: str | None
    category: str | None
    region: str | None
    stockout_flag: bool | None
    on_hand: int | None
    reorder_point: int | None
    document: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[Source]


app = FastAPI(
    title="Inventory Intelligence RAG",
    version="0.1.0",
    description="Natural-language inventory analytics using LangChain prompts, ChromaDB retrieval, and FastAPI.",
)


@lru_cache
def rag_engine() -> InventoryRAG:
    return InventoryRAG(settings=get_settings())


def build_filters(payload: QueryRequest | SearchRequest) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    for key in ("sku", "category", "region", "store_id"):
        if hasattr(payload, key):
            value = getattr(payload, key)
            if value:
                filters[key] = value
    return filters


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "Inventory Intelligence RAG",
        "endpoints": ["/health", "/query", "/search", "/docs"],
    }


@app.get("/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    try:
        count = rag_engine().collection.count()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Chroma collection unavailable: {exc}") from exc

    return {
        "status": "ok",
        "collection": settings.collection_name,
        "indexed_records": count,
        "embedding_provider": settings.embedding_provider,
        "llm_provider": settings.llm_provider,
    }


@app.post("/query", response_model=QueryResponse)
def query_inventory(payload: QueryRequest) -> dict[str, Any]:
    try:
        return rag_engine().answer(
            question=payload.question,
            top_k=payload.top_k,
            filters=build_filters(payload),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/search")
def search_inventory(payload: SearchRequest) -> dict[str, Any]:
    try:
        records = rag_engine().search(
            query=payload.query,
            top_k=payload.top_k,
            filters=build_filters(payload),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "query": payload.query,
        "matches": [
            {
                "id": record.id,
                "distance": record.distance,
                "metadata": record.metadata,
                "document": record.document,
            }
            for record in records
        ],
    }
