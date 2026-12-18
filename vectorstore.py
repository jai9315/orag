"""
vectorstore.py — Vector store with two backends, same function signatures

Local mode (DEPLOY_MODE=local, default): ChromaDB + all-MiniLM-L6-v2 (CPU).
Cloud mode (DEPLOY_MODE=cloud): pure-Python + NumPy JSON store with Google
Gemini embeddings (gemini-embedding-001, 768 dims, L2-normalized cosine).

Heavy imports (chromadb, sentence_transformers) are lazy so cloud mode runs
without PyTorch.
"""

import json
import os
import uuid
import threading
import tempfile
from functools import wraps
from pathlib import Path

DEPLOY_MODE = os.getenv("DEPLOY_MODE", "local").lower()

# ── Local constants ───────────────────────────────────────────────────────────
PERSIST_DIR = "./vectordb"
COLLECTION_NAME = "rag_documents"
EMBED_MODEL = "all-MiniLM-L6-v2"

# ── Cloud constants ───────────────────────────────────────────────────────────
CLOUD_STORE = "./vectordb/cloud_vectors.json"
GEMINI_MODEL = "gemini-embedding-001"
GEMINI_DIM = 768
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-embedding-001:embedContent"
)


# ── Local backend (ChromaDB, lazy imports) ────────────────────────────────────

_client = None
_collection = None


def _get_collection():
    global _client, _collection
    if _collection is None:
        import chromadb
        from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

        print(f"[VectorStore] Initializing ChromaDB at {PERSIST_DIR}")
        embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL,
            device="cpu",
        )
        _client = chromadb.PersistentClient(path=PERSIST_DIR)
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        print(f"[VectorStore] Collection ready — {_collection.count()} docs indexed")
    return _collection


def _local_add(chunks, filename, file_type, overwrite=False):
    collection = _get_collection()
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [
        {"source": filename, "file_type": file_type, "chunk_index": i}
        for i, _ in enumerate(chunks)
    ]
    existing = collection.get(where={"source": filename})
    if existing["ids"]:
        if not overwrite:
            print(f"[VectorStore] {filename} already indexed ({len(existing['ids'])} chunks) — skipping")
            return 0
        print(f"[VectorStore] Overwriting {filename} ({len(existing['ids'])} existing chunks)")
        collection.delete(ids=existing["ids"])
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        collection.add(
            documents=chunks[i : i + batch_size],
            ids=ids[i : i + batch_size],
            metadatas=metadatas[i : i + batch_size],
        )
    print(f"[VectorStore] Added {len(chunks)} chunks from {filename}")
    return len(chunks)


def _local_delete(filename):
    collection = _get_collection()
    existing = collection.get(where={"source": filename})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
        print(f"[VectorStore] Deleted {len(existing['ids'])} chunks for {filename}")
        return len(existing["ids"])
    return 0


def _local_query(query_text, n_results=5, source_filter=None):
    collection = _get_collection()
    if collection.count() == 0:
        return []
    where = {"source": source_filter} if source_filter else None
    results = collection.query(
        query_texts=[query_text],
        n_results=min(n_results, collection.count()),
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    hits = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        hits.append({
            "text": doc,
            "source": meta["source"],
            "file_type": meta["file_type"],
            "chunk_index": meta["chunk_index"],
            "score": round(1 - dist, 4),
        })
    return hits


def _local_list():
    collection = _get_collection()
    if collection.count() == 0:
        return []
    all_meta = collection.get(include=["metadatas"])["metadatas"]
    seen = {}
    for m in all_meta:
        src = m["source"]
        if src not in seen:
            seen[src] = {"filename": src, "file_type": m["file_type"], "chunks": 0}
        seen[src]["chunks"] += 1
    return list(seen.values())


def _local_stats():
    collection = _get_collection()
    docs = _local_list()
    return {
        "total_chunks": collection.count(),
        "total_files": len(docs),
        "files": docs,
    }


# ── Cloud backend (JSON + Gemini embeddings + NumPy) ──────────────────────────
_cloud_lock = threading.RLock()

def _locked(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        with _cloud_lock:
            return fn(*args, **kwargs)
    return wrapper


def _cloud_load() -> list[dict]:
    p = Path(CLOUD_STORE)
    if p.exists():
        with open(p) as f:
            data = json.load(f)
            return data.get("docs", [])
    return []


def _cloud_save(docs: list[dict]):
    p = Path(CLOUD_STORE)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(dir=p.parent, prefix=".vectors-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"docs": docs}, f)
        os.replace(temp_path, p)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def _gemini_embed(text: str, task_type: str) -> list[float]:
    """Embed a single text via Gemini REST API. Returns L2-normalized vector."""
    import httpx
    import numpy as np

    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured. Set it to use cloud mode.")
    try:
        resp = httpx.post(
            GEMINI_URL,
            headers={"x-goog-api-key": key},
            json={
                "model": f"models/{GEMINI_MODEL}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
                "outputDimensionality": GEMINI_DIM,
            },
            timeout=60,
        )
    except httpx.RequestError:
        raise RuntimeError("Gemini embedding service is unreachable") from None
    if resp.is_error:
        raise RuntimeError(f"Gemini embedding request failed (HTTP {resp.status_code})")
    values = resp.json()["embedding"]["values"]
    vec = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = vec / norm
    return vec.tolist()


@_locked
def _cloud_add(chunks, filename, file_type, overwrite=False):
    docs = _cloud_load()
    existing = [d for d in docs if d["source"] == filename]
    if existing:
        if not overwrite:
            print(f"[VectorStore:cloud] {filename} already indexed ({len(existing)} chunks) — skipping")
            return 0
        print(f"[VectorStore:cloud] Overwriting {filename} ({len(existing)} existing chunks)")
        docs = [d for d in docs if d["source"] != filename]
    for i, text in enumerate(chunks):
        docs.append({
            "id": str(uuid.uuid4()),
            "text": text,
            "source": filename,
            "file_type": file_type,
            "chunk_index": i,
            "embedding": _gemini_embed(text, "RETRIEVAL_DOCUMENT"),
        })
    _cloud_save(docs)
    print(f"[VectorStore:cloud] Added {len(chunks)} chunks from {filename}")
    return len(chunks)


@_locked
def _cloud_delete(filename):
    docs = _cloud_load()
    kept = [d for d in docs if d["source"] != filename]
    removed = len(docs) - len(kept)
    if removed:
        _cloud_save(kept)
        print(f"[VectorStore:cloud] Deleted {removed} chunks for {filename}")
    return removed


@_locked
def _cloud_query(query_text, n_results=5, source_filter=None):
    import numpy as np

    docs = _cloud_load()
    if not docs:
        return []
    candidates = [d for d in docs if d["source"] == source_filter] if source_filter else docs
    if not candidates:
        return []
    qvec = np.asarray(_gemini_embed(query_text, "RETRIEVAL_QUERY"), dtype=np.float32)
    scored = []
    for d in candidates:
        emb = d.get("embedding")
        if not emb:
            continue
        vec = np.asarray(emb, dtype=np.float32)
        score = float(np.dot(qvec, vec))  # both L2-normalized: dot == cosine
        scored.append((score, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    hits = []
    for score, d in scored[:n_results]:
        hits.append({
            "text": d["text"],
            "source": d["source"],
            "file_type": d["file_type"],
            "chunk_index": d["chunk_index"],
            "score": round(score, 4),
        })
    return hits


@_locked
def _cloud_list():
    docs = _cloud_load()
    seen = {}
    for d in docs:
        src = d["source"]
        if src not in seen:
            seen[src] = {"filename": src, "file_type": d["file_type"], "chunks": 0}
        seen[src]["chunks"] += 1
    return list(seen.values())


@_locked
def _cloud_stats():
    docs = _cloud_load()
    files = _cloud_list()
    return {
        "total_chunks": len(docs),
        "total_files": len(files),
        "files": files,
    }


# ── Public API (same signatures in both modes) ────────────────────────────────

def add_document(chunks: list[str], filename: str, file_type: str, overwrite: bool = False) -> int:
    if DEPLOY_MODE == "cloud":
        return _cloud_add(chunks, filename, file_type, overwrite=overwrite)
    return _local_add(chunks, filename, file_type, overwrite=overwrite)


def delete_document(filename: str) -> int:
    if DEPLOY_MODE == "cloud":
        return _cloud_delete(filename)
    return _local_delete(filename)


def query(query_text: str, n_results: int = 5, source_filter: str | None = None) -> list[dict]:
    if DEPLOY_MODE == "cloud":
        return _cloud_query(query_text, n_results=n_results, source_filter=source_filter)
    return _local_query(query_text, n_results=n_results, source_filter=source_filter)


def list_documents() -> list[dict]:
    if DEPLOY_MODE == "cloud":
        return _cloud_list()
    return _local_list()


def get_stats() -> dict:
    if DEPLOY_MODE == "cloud":
        return _cloud_stats()
    return _local_stats()
