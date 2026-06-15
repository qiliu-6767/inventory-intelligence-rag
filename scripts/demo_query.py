"""Run a local query against the Chroma index without starting FastAPI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inventory_rag.rag import InventoryRAG


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask the inventory RAG engine one question.")
    parser.add_argument("question", nargs="?", default="Which SKUs have urgent stockout risk?")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--category")
    parser.add_argument("--region")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    filters = {key: value for key, value in {"category": args.category, "region": args.region}.items() if value}
    result = InventoryRAG().answer(args.question, top_k=args.top_k, filters=filters)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
