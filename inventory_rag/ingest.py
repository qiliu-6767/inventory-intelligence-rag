"""Ingest inventory records into a persistent ChromaDB collection."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from typing import Iterable

import chromadb

from inventory_rag.config import get_settings
from inventory_rag.embeddings import build_embedding_provider


NUMERIC_FIELDS = {
    "unit_price": float,
    "units_sold": int,
    "revenue": float,
    "on_hand": int,
    "reorder_point": int,
    "lead_time_days": int,
    "inbound_qty": int,
    "sell_through_rate": float,
    "days_of_supply": float,
    "inventory_turnover": float,
    "margin_pct": float,
}

BOOLEAN_FIELDS = {"stockout_flag", "promo_flag"}


def coerce_value(key: str, value: str):
    if key in BOOLEAN_FIELDS:
        return value.lower() == "true"
    converter = NUMERIC_FIELDS.get(key)
    if converter:
        return converter(value)
    return value


def document_text(row: dict[str, str]) -> str:
    stock_phrase = "stockout occurred" if row["stockout_flag"] == "True" else "no stockout"
    promo_phrase = "during a promotion" if row["promo_flag"] == "True" else "without promotion"
    return (
        f"Date {row['date']}. SKU {row['sku']} ({row['product_name']}) is a "
        f"{row['brand']} {row['subcategory']} product in {row['category']}. "
        f"Store {row['store_id']} in {row['region']} sold {row['units_sold']} units "
        f"{promo_phrase}, generating ${row['revenue']} revenue at ${row['unit_price']} per unit. "
        f"Inventory on hand is {row['on_hand']} units, reorder point is {row['reorder_point']}, "
        f"lead time is {row['lead_time_days']} days, inbound replenishment is {row['inbound_qty']} units, "
        f"days of supply is {row['days_of_supply']}, sell-through rate is {row['sell_through_rate']}, "
        f"inventory turnover is {row['inventory_turnover']}, margin is {row['margin_pct']}. "
        f"Status: {stock_phrase}. Operational note: {row['record_note']}."
    )


def metadata(row: dict[str, str]) -> dict[str, str | int | float | bool]:
    return {key: coerce_value(key, value) for key, value in row.items() if key != "record_note"}


def batched_rows(path: Path, batch_size: int) -> Iterable[list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        batch: list[dict[str, str]] = []
        for row in reader:
            batch.append(row)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


def ingest_csv(
    csv_path: Path,
    chroma_path: Path,
    collection_name: str,
    batch_size: int,
    reset: bool,
) -> int:
    settings = get_settings()
    if reset and chroma_path.exists():
        shutil.rmtree(chroma_path)

    chroma_path.mkdir(parents=True, exist_ok=True)
    provider = build_embedding_provider(
        provider_name=settings.embedding_provider,
        dimensions=settings.embedding_dimensions,
        openai_model=settings.openai_embedding_model,
    )
    client = chromadb.PersistentClient(path=str(chroma_path))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine", "description": "SKU-level inventory and sales records"},
    )

    total = 0
    for batch in batched_rows(csv_path, batch_size=batch_size):
        documents = [document_text(row) for row in batch]
        embeddings = provider.embed_documents(documents)
        ids = [f"{row['date']}::{row['store_id']}::{row['sku']}::{total + idx}" for idx, row in enumerate(batch)]
        metadatas = [metadata(row) for row in batch]
        collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)
        total += len(batch)
        print(f"Indexed {total:,} records", end="\r")

    print(f"\nIndexed {total:,} records into collection '{collection_name}' at {chroma_path}")
    return total


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Index inventory CSV records into ChromaDB.")
    parser.add_argument("--input", default=str(settings.data_path), help="Path to generated inventory CSV.")
    parser.add_argument("--chroma-path", default=str(settings.chroma_path), help="Persistent ChromaDB directory.")
    parser.add_argument("--collection", default=settings.collection_name, help="Chroma collection name.")
    parser.add_argument("--batch-size", type=int, default=256, help="Rows per embedding/indexing batch.")
    parser.add_argument("--reset", action="store_true", help="Delete existing ChromaDB index before ingesting.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ingest_csv(
        csv_path=Path(args.input),
        chroma_path=Path(args.chroma_path),
        collection_name=args.collection,
        batch_size=args.batch_size,
        reset=args.reset,
    )


if __name__ == "__main__":
    main()
