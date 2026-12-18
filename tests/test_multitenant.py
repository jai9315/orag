"""Account and document isolation integration tests (offline provider stubs)."""
import io
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import app
import api
import auth
import bm25_index
import vectorstore


def test_account_storage_and_route_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DATA_DIR", tmp_path / "vectordb")
    monkeypatch.setattr(vectorstore, "DATA_DIR", tmp_path / "vectordb")
    monkeypatch.setattr(vectorstore, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(api, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path / "uploads")
    bm25_index._indexes.clear()
    monkeypatch.setattr(vectorstore, "_gemini_embed", lambda text, task_type: [1.0, 0.0])
    monkeypatch.setattr(api.ingest, "process_file", lambda path: {
        "chunks": ["secret alpha document text"], "filename": Path(path).name,
        "file_type": "PDF", "num_chunks": 1,
    })
    monkeypatch.setattr(api.llm_module, "generate", lambda **kw: {
        "answer": "answer", "sources": [c["source"] for c in kw["chunks"]],
        "num_sources": len(kw["chunks"]), "model": "stub", "updated_history": [],
    })
    monkeypatch.setattr(api.hl, "highlight_sources", lambda answer, chunks: chunks)
    monkeypatch.setattr(api.hl, "highlight_answer_citations", lambda answer, chunks: answer)

    anonymous = TestClient(app.app)
    assert anonymous.get("/orag-api/documents").status_code == 401
    assert anonymous.get("/health").status_code == 200

    a, b = TestClient(app.app), TestClient(app.app)
    assert a.post("/orag-api/auth/register", json={"name":"A", "email":"a@example.com", "password":"passwordA"}).status_code == 200
    uploaded = a.post("/orag-api/upload", files={"file": ("doc_a.pdf", io.BytesIO(b"test"), "application/pdf")})
    assert uploaded.status_code == 200, uploaded.text
    assert a.get("/orag-api/documents").json()[0]["filename"] == "doc_a.pdf"
    assert b.post("/orag-api/auth/register", json={"name":"B", "email":"b@example.com", "password":"passwordB"}).status_code == 200
    assert b.get("/orag-api/documents").json() == []
    query = b.post("/orag-api/query", json={"question":"alpha", "use_reranker":False})
    assert query.status_code == 200, query.text
    assert query.json()["retrieved_chunks"] == []
    assert (tmp_path / "uploads" / a.get("/orag-api/auth/me").json()["id"] / "doc_a.pdf").exists()

    ca = a.post("/orag-api/conversations", json={"title":"private", "messages":[{"text":"A only"}]})
    assert ca.status_code == 200
    assert len(a.get("/orag-api/conversations").json()) == 1
    assert b.get("/orag-api/conversations").json() == []
    assert a.post("/orag-api/auth/logout").status_code == 200
    assert a.get("/orag-api/auth/me").status_code == 401
    assert a.get("/orag-api/documents").status_code == 401
    anonymous.close(); a.close(); b.close()
