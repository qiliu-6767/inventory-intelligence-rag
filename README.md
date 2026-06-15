# Inventory Intelligence RAG

RAG-based system for natural-language querying of SKU-level inventory and sales data using LangChain prompts, ChromaDB retrieval, and FastAPI.


## What It Does

It generates synthetic inventory records, converts each row into a retrieval-friendly document, stores embeddings in ChromaDB, and exposes query/search APIs. Users can ask natural-language questions like “Which SKUs are at risk of stockout?”, and the system returns relevant records with source evidence. The current version runs locally with hash embeddings and extractive answers, while the architecture can be switched to OpenAI embeddings and chat generation for a more production-style setup.

## Architecture

```text
Synthetic CSV data
      |
      v
data/generate_data.py
      |
      v
inventory_rag.ingest
  - row-to-document transformation
  - metadata normalization
  - embedding batch generation
      |
      v
ChromaDB persistent collection
      |
      v
inventory_rag.rag
  - semantic search
  - LangChain PromptTemplate
  - extractive or OpenAI answer synthesis
      |
      v
FastAPI service: /query, /search, /health
```

## Quickstart

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Generate demo data:

```bash
python data/generate_data.py --records 10000 --skus 500 --stores 80
```

Build the vector index:

```bash
python -m inventory_rag.ingest --reset --batch-size 256
```

Ask a local question without starting the API:

```bash
python scripts/demo_query.py "Which electronics SKUs are at risk of stockout?" --category Electronics
```

Start the API:

```bash
uvicorn inventory_rag.api:app --reload
```

Example API call:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Which SKUs need urgent replenishment in the West region?",
    "region": "West",
    "top_k": 5
  }'
```

## Configuration

Copy `.env.example` to `.env` and adjust values as needed.

For a no-key local demo:

```bash
EMBEDDING_PROVIDER=hash
LLM_PROVIDER=extractive
```

For a production-style run:

```bash
EMBEDDING_PROVIDER=openai
LLM_PROVIDER=openai
OPENAI_API_KEY=...
```


## Tests

```bash
python -m unittest discover
```
