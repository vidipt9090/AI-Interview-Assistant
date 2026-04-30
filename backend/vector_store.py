"""
vector_store.py
ChromaDB vector store for RAG (Retrieval-Augmented Generation).
Stores reference Q&A pairs and retrieves similar questions/answers
to provide context during evaluation and feedback generation.
"""

import json
import os
from pathlib import Path
from typing import Optional

from loguru import logger

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", "./data/chroma_db")

_client = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is not None:
        return _collection

    try:
        import chromadb
        from chromadb.utils import embedding_functions

        _client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
        _collection = _client.get_or_create_collection(
            name="interview_qa",
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"ChromaDB collection loaded: {_collection.count()} documents")
        return _collection
    except ImportError:
        logger.warning("chromadb not installed. Vector store disabled.")
        return None
    except Exception as e:
        logger.error(f"ChromaDB init failed: {e}")
        return None


def index_dataset(data_path: Path):
    """Index the training dataset into ChromaDB."""
    collection = _get_collection()
    if collection is None:
        return

    data = []
    with open(data_path) as f:
        for line in f:
            data.append(json.loads(line.strip()))

    documents, metadatas, ids = [], [], []
    for i, item in enumerate(data):
        doc_id = f"qa_{i}"
        documents.append(item["instruction"][:500])
        metadatas.append({
            "output": item["output"][:500],
            "type": "instruction",
        })
        ids.append(doc_id)

    # Batch upsert
    batch_size = 50
    for i in range(0, len(documents), batch_size):
        collection.upsert(
            documents=documents[i:i+batch_size],
            metadatas=metadatas[i:i+batch_size],
            ids=ids[i:i+batch_size],
        )

    logger.info(f"Indexed {len(documents)} documents into ChromaDB")


def retrieve_similar(query: str, n_results: int = 3) -> list[dict]:
    """
    Retrieve similar Q&A pairs from the vector store.
    Used to provide few-shot examples in prompts.
    """
    collection = _get_collection()
    if collection is None or collection.count() == 0:
        return []

    try:
        results = collection.query(
            query_texts=[query],
            n_results=min(n_results, collection.count()),
        )
        items = []
        for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
            items.append({
                "question": doc,
                "reference_answer": meta.get("output", ""),
            })
        return items
    except Exception as e:
        logger.warning(f"Vector retrieval failed: {e}")
        return []


def get_collection_stats() -> dict:
    collection = _get_collection()
    if collection is None:
        return {"status": "disabled", "count": 0}
    return {"status": "ok", "count": collection.count()}


if __name__ == "__main__":
    # Index dataset when run directly
    data_path = Path(__file__).parent.parent / "data" / "train.jsonl"
    if data_path.exists():
        print("Indexing dataset into ChromaDB...")
        index_dataset(data_path)
        stats = get_collection_stats()
        print(f"Done. Collection size: {stats['count']}")
    else:
        print("No train.jsonl found. Run prepare_dataset.py first.")
