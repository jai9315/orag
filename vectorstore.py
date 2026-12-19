"""
vectorstore.py — Vector store with two backends, same function signatures

Local mode (DEPLOY_MODE=local, default): ChromaDB + all-MiniLM-L6-v2 (CPU).
Cloud mode (DEPLOY_MODE=cloud): pure-Python + NumPy JSON store with Google
Gemini embeddings (gemini-embedding-001, 768 dims, L2-normalized cosine).

Heavy imports (chromadb, sentence_transformers) are lazy so cloud mode runs
without PyTorch.
"""

import json
import privacy
import os
import uuid
import threading
import tempfile
from functools import wraps
from pathlib import Path
from auth import valid_user_id
from config import DATA_DIR, DEPLOY_MODE, EMBEDDING_DEVICE
from ingest import normalize_passages


# ── Local constants ───────────────────────────────────────────────────────────
PERSIST_DIR = str(DATA_DIR)
EMBED_MODEL = "all-MiniLM-L6-v2"

# ── Cloud constants ───────────────────────────────────────────────────────────
GEMINI_MODEL = "gemini-embedding-001"
GEMINI_DIM = 768
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-embedding-001:embedContent"
)


# ── Local backend (ChromaDB, lazy imports) ────────────────────────────────────

_client = None
_collections = {}
_collection_lock = threading.RLock()


def _scope(user_id, conversation_id):
    valid_user_id(user_id)
    if not isinstance(conversation_id, str) or len(conversation_id) != 32 or any(c not in "0123456789abcdef" for c in conversation_id):
        raise ValueError("Invalid conversation ID")
    return f"{user_id}/{conversation_id}"


def _local_embedding_function():
    """Load cached sentence-transformer weights only, on CPU."""
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBED_MODEL, device=EMBEDDING_DEVICE, local_files_only=True)

    class CachedEmbeddingFunction:
        def __call__(self, input):
            return model.encode(input, convert_to_numpy=True).tolist()

    return CachedEmbeddingFunction()


def _get_collection(user_id, conversation_id):
    global _client
    scope = _scope(user_id, conversation_id)
    with _collection_lock:
        if scope not in _collections:
            import chromadb
            if _client is None:
                _client = chromadb.PersistentClient(path=PERSIST_DIR)
            _collections[scope] = _client.get_or_create_collection(
                name=f"orag_{user_id}_{conversation_id}",
                embedding_function=_local_embedding_function(),
                metadata={"hnsw:space": "cosine"},
            )
        return _collections[scope]


def _local_add(chunks, filename, file_type, overwrite=False, *, user_id, conversation_id):
    collection = _get_collection(user_id, conversation_id)
    passages = normalize_passages(chunks, filename)
    ids = [str(uuid.uuid4()) for _ in passages]
    metadatas = [{k: v for k, v in {**p, "file_type": file_type}.items() if k != "text" and v is not None} for p in passages]
    chunks = [p["text"] for p in passages]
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


def _local_delete(filename, *, user_id, conversation_id):
    collection = _get_collection(user_id, conversation_id)
    existing = collection.get(where={"source": filename})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])
        print(f"[VectorStore] Deleted {len(existing['ids'])} chunks for {filename}")
        return len(existing["ids"])
    return 0


def _local_query(query_text, n_results=5, source_filter=None, *, user_id, conversation_id):
    collection = _get_collection(user_id, conversation_id)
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
            "passage_id": meta.get("passage_id") or f"{meta['source']}::{meta['chunk_index']}",
            "page_number": meta.get("page_number"),
            "score": round(1 - dist, 4),
        })
    return hits


def _local_list(*, user_id, conversation_id):
    collection = _get_collection(user_id, conversation_id)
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


def _local_stats(*, user_id, conversation_id):
    collection = _get_collection(user_id, conversation_id)
    docs = _local_list(user_id=user_id, conversation_id=conversation_id)
    return {
        "total_chunks": collection.count(),
        "total_files": len(docs),
        "files": docs,
    }


# ── Cloud backend (JSON + Gemini embeddings + NumPy) ──────────────────────────
class EmbeddingQuotaError(RuntimeError):
    pass

_cloud_lock = threading.RLock()

def _locked(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        with _cloud_lock:
            return fn(*args, **kwargs)
    return wrapper


def _cloud_load(user_id, conversation_id) -> list[dict]:
    _scope(user_id, conversation_id)
    p = DATA_DIR / user_id / conversation_id / "cloud_vectors.json"
    if p.exists():
        with open(p) as f:
            data = json.load(f)
            return data.get("docs", [])
    return []


def _cloud_save(docs: list[dict], user_id, conversation_id):
    _scope(user_id, conversation_id)
    p = DATA_DIR / user_id / conversation_id / "cloud_vectors.json"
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

    privacy.authorize(GEMINI_URL, "embeddings")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured. Set it to use cloud mode.")
    try:
        resp = privacy.guarded_request(
            "POST", GEMINI_URL, capability="embeddings",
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


def _gemini_embed_batch(texts: list[str]) -> list[list[float]]:
    """Gemini returns embeddings in request order; validate count and vectors."""
    import httpx
    import numpy as np
    privacy.authorize(GEMINI_URL, "embeddings")
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not configured")
    output = []
    for start in range(0, len(texts), 100):
        batch = texts[start:start + 100]
        requests = [{"model": f"models/{GEMINI_MODEL}", "content": {"parts": [{"text": t}]},
                     "taskType": "RETRIEVAL_DOCUMENT", "outputDimensionality": GEMINI_DIM} for t in batch]
        try:
            import re, time
            from operator import gt
            batch_url = GEMINI_URL.replace(":embedContent", ":batchEmbedContents")
            for attempt in range(4):
                resp = privacy.guarded_request("POST", batch_url, capability="embeddings",
                                  headers={"x-goog-api-key": key}, json={"requests": requests}, timeout=60)
                if getattr(resp, "status_code", None) != 429:
                    break
                body_txt = getattr(resp, "text", "") or ""
                ra = (getattr(resp, "headers", None) or {}).get("Retry-After")
                m = re.search(r'retryDelay[^0-9]+([0-9]+(?:\.[0-9]+)?)s', body_txt)
                dw = [20.0, 25.0, 25.0, 0.0][attempt]
                try: wait = float(ra) if ra else (float(m.group(1)) + 1.0 if m else dw)
                except ValueError: wait = dw
                if "per day" in body_txt.lower() or gt(wait, 65.0) or attempt == 3:
                    raise EmbeddingQuotaError("Gemini embedding quota exceeded")
                wait = max(wait, 1.0)
                print(f"[VectorStore:cloud] Gemini 429 on batch {start // 100 + 1}; retrying in {wait:.0f}s...")
                time.sleep(wait)
            resp.raise_for_status()
            embeddings = resp.json()["embeddings"]
            if len(embeddings) != len(batch):
                raise ValueError("Embedding response count mismatch")
            for item in embeddings:
                vec = np.asarray(item["values"], dtype=np.float32)
                if vec.ndim != 1 or len(vec) != GEMINI_DIM or not np.isfinite(vec).all():
                    raise ValueError("Invalid embedding")
                norm = float(np.linalg.norm(vec))
                if not norm:
                    raise ValueError("Zero embedding")
                output.append((vec / norm).tolist())
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("Gemini batch embedding failed") from exc
    return output


def _cloud_add(chunks, filename, file_type, overwrite=False, *, user_id, conversation_id):
    with _cloud_lock:
        docs = _cloud_load(user_id, conversation_id)
        existing = [d for d in docs if d["source"] == filename]
        if existing and not overwrite:
            print(f"[VectorStore:cloud] {filename} already indexed ({len(existing)} chunks) — skipping")
            return 0
    passages = normalize_passages(chunks, filename)
    embeddings = _gemini_embed_batch([p["text"] for p in passages])
    with _cloud_lock:
        docs = _cloud_load(user_id, conversation_id)
        existing = [d for d in docs if d["source"] == filename]
        if existing:
            if not overwrite:
                return 0
            print(f"[VectorStore:cloud] Overwriting {filename} ({len(existing)} existing chunks)")
            docs = [d for d in docs if d["source"] != filename]
        for passage, embedding in zip(passages, embeddings):
            docs.append({**passage, "id": str(uuid.uuid4()), "file_type": file_type, "embedding": embedding})
        _cloud_save(docs, user_id, conversation_id)
    print(f"[VectorStore:cloud] Added {len(chunks)} chunks from {filename}")
    return len(chunks)


@_locked
def _cloud_delete(filename, *, user_id, conversation_id):
    docs = _cloud_load(user_id, conversation_id)
    kept = [d for d in docs if d["source"] != filename]
    removed = len(docs) - len(kept)
    if removed:
        _cloud_save(kept, user_id, conversation_id)
        print(f"[VectorStore:cloud] Deleted {removed} chunks for {filename}")
    return removed


@_locked
def _cloud_query(query_text, n_results=5, source_filter=None, *, user_id, conversation_id):
    import numpy as np

    docs = _cloud_load(user_id, conversation_id)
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
            "passage_id": d.get("passage_id") or f"{d['source']}::{d['chunk_index']}",
            "page_number": d.get("page_number"),
            "score": round(score, 4),
        })
    return hits


@_locked
def _cloud_list(*, user_id, conversation_id):
    docs = _cloud_load(user_id, conversation_id)
    seen = {}
    for d in docs:
        src = d["source"]
        if src not in seen:
            seen[src] = {"filename": src, "file_type": d["file_type"], "chunks": 0}
        seen[src]["chunks"] += 1
    return list(seen.values())


@_locked
def _cloud_stats(*, user_id, conversation_id):
    docs = _cloud_load(user_id, conversation_id)
    files = _cloud_list(user_id=user_id, conversation_id=conversation_id)
    return {
        "total_chunks": len(docs),
        "total_files": len(files),
        "files": files,
    }


# ── Public API (same signatures in both modes) ────────────────────────────────

def add_document(chunks: list[str], filename: str, file_type: str, overwrite: bool = False, *, user_id: str, conversation_id: str) -> int:
    _scope(user_id, conversation_id)
    fn = _cloud_add if privacy.effective_mode(DEPLOY_MODE) == privacy.PrivacyMode.CLOUD else _local_add
    return fn(chunks, filename, file_type, overwrite=overwrite, user_id=user_id, conversation_id=conversation_id)


def delete_document(filename: str, *, user_id: str, conversation_id: str) -> int:
    _scope(user_id, conversation_id)
    return (_cloud_delete if privacy.effective_mode(DEPLOY_MODE) == privacy.PrivacyMode.CLOUD else _local_delete)(filename, user_id=user_id, conversation_id=conversation_id)


def query(query_text: str, n_results: int = 5, source_filter: str | None = None, *, user_id: str, conversation_id: str) -> list[dict]:
    _scope(user_id, conversation_id)
    return (_cloud_query if privacy.effective_mode(DEPLOY_MODE) == privacy.PrivacyMode.CLOUD else _local_query)(query_text, n_results=n_results, source_filter=source_filter, user_id=user_id, conversation_id=conversation_id)


def list_documents(*, user_id: str, conversation_id: str) -> list[dict]:
    _scope(user_id, conversation_id)
    return (_cloud_list if privacy.effective_mode(DEPLOY_MODE) == privacy.PrivacyMode.CLOUD else _local_list)(user_id=user_id, conversation_id=conversation_id)


def get_stats(*, user_id: str, conversation_id: str) -> dict:
    _scope(user_id, conversation_id)
    return (_cloud_stats if privacy.effective_mode(DEPLOY_MODE) == privacy.PrivacyMode.CLOUD else _local_stats)(user_id=user_id, conversation_id=conversation_id)


def remove_scope(user_id: str, conversation_id: str):
    scope = _scope(user_id, conversation_id)
    with _collection_lock:
        _collections.pop(scope, None)
        if _client is not None:
            try:
                _client.delete_collection(f"orag_{user_id}_{conversation_id}")
            except Exception:
                pass


def get_passages(passage_ids, *, user_id: str, conversation_id: str) -> list[dict]:
    """Resolve untrusted passage IDs against the caller's own stored documents.

    Scores are intentionally absent: historical client-supplied scores cannot be
    authenticated. Legacy records use the same source::chunk_index fallback.
    """
    _scope(user_id, conversation_id)
    wanted = set(passage_ids)
    if not wanted:
        return []
    if privacy.effective_mode(DEPLOY_MODE) == privacy.PrivacyMode.CLOUD:
        with _cloud_lock:
            records = _cloud_load(user_id, conversation_id)
    else:
        result = _get_collection(user_id, conversation_id).get(include=["documents", "metadatas"])
        records = [{**(meta or {}), "text": text} for text, meta in zip(result["documents"], result["metadatas"])]
    hits = []
    for doc in records:
        if not all(key in doc for key in ("source", "chunk_index", "text")):
            continue
        pid = doc.get("passage_id") or f"{doc['source']}::{doc['chunk_index']}"
        if pid in wanted:
            hits.append({"passage_id": pid, "source": doc["source"], "chunk_index": doc["chunk_index"],
                         "page_number": doc.get("page_number"), "text": doc["text"]})
    return hits


def representative_passages(*, user_id: str, conversation_id: str, max_documents: int = 12, per_document: int = 3):
    """Return evenly spaced passages by source, plus whether sampling truncated data."""
    _scope(user_id, conversation_id)
    documents = sorted(list_documents(user_id=user_id, conversation_id=conversation_id), key=lambda d: d['filename'])
    truncated = len(documents) > max_documents
    docs = documents[:max_documents]
    passages = []
    if privacy.effective_mode(DEPLOY_MODE) == privacy.PrivacyMode.CLOUD:
        with _cloud_lock:
            records = _cloud_load(user_id, conversation_id)
        by_source = {}
        for record in records:
            by_source.setdefault(record.get('source'), []).append(record)
        for doc in docs:
            rows = sorted(by_source.get(doc['filename'], []), key=lambda r: r.get('chunk_index', 0))
            truncated |= len(rows) > per_document
            positions = sorted({round(i * (len(rows) - 1) / max(1, min(per_document, len(rows)) - 1)) for i in range(min(per_document, len(rows)))})
            for pos in positions:
                row = rows[pos]
                idx = row.get('chunk_index', pos)
                passages.append({'passage_id': row.get('passage_id') or f"{doc['filename']}::{idx}",
                                 'source': doc['filename'], 'chunk_index': idx,
                                 'page_number': row.get('page_number'), 'text': row['text']})
    else:
        collection = _get_collection(user_id, conversation_id)
        for doc in docs:
            count = doc.get('chunks', 0)
            truncated |= count > per_document
            positions = sorted({round(i * (count - 1) / max(1, min(per_document, count) - 1)) for i in range(min(per_document, count))})
            for pos in positions:
                data = collection.get(where={'source': doc['filename']}, limit=1, offset=pos,
                                      include=['documents', 'metadatas'])
                if not data['documents']:
                    continue
                text, meta = data['documents'][0], data['metadatas'][0]
                idx = meta.get('chunk_index', pos)
                passages.append({'passage_id': meta.get('passage_id') or f"{doc['filename']}::{idx}",
                                 'source': doc['filename'], 'chunk_index': idx,
                                 'page_number': meta.get('page_number'), 'text': text})
    return passages, truncated
