"""Per-account, per-conversation storage and endpoint integration coverage."""
import io
from pathlib import Path

from fastapi.testclient import TestClient
import app
import api
import auth
import bm25_index
import retrieval
import vectorstore


def test_conversation_scoped_upload_query_clear_delete(tmp_path, monkeypatch):
    data_dir = tmp_path / "vectordb"
    monkeypatch.setattr(auth, "DATA_DIR", data_dir)
    monkeypatch.setattr(vectorstore, "DATA_DIR", data_dir)
    monkeypatch.setattr(vectorstore, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(api, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(retrieval, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(api, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(bm25_index, "DATA_DIR", data_dir)
    bm25_index._indexes.clear()
    monkeypatch.setattr(vectorstore, "_gemini_embed", lambda text, task_type: [1.0, 0.0])
    monkeypatch.setattr(vectorstore, "_gemini_embed_batch", lambda texts: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(api.ingest, "process_file", lambda path: {
        "chunks": [f"unique content from {Path(path).name}"], "filename": Path(path).name,
        "file_type": "PDF", "num_chunks": 1,
    })
    monkeypatch.setattr(api.llm_module, "generate", lambda **kw: {
        "answer": "answer", "sources": [c["source"] for c in kw["chunks"]],
        "num_sources": len(kw["chunks"]), "model": "stub", "updated_history": [],
    })
    monkeypatch.setattr(api.hl, "highlight_sources", lambda answer, chunks: chunks)
    monkeypatch.setattr(api.hl, "highlight_answer_citations", lambda answer, chunks: answer)

    anon = TestClient(app.app)
    assert anon.get("/orag-api/documents").status_code == 401
    assert anon.get("/health").status_code == 200
    client = TestClient(app.app)
    assert client.post("/orag-api/auth/register", json={"name":"A", "email":"a@example.com", "password":"passwordA"}).status_code == 200
    conv1 = client.post("/orag-api/conversations", json={"title":"Chat one"}).json()["id"]
    conv2 = client.post("/orag-api/conversations", json={"title":"Chat two"}).json()["id"]
    for cid, filename in ((conv1, "doc1.pdf"), (conv2, "doc2.pdf")):
        res = client.post("/orag-api/upload", data={"conversation_id":cid}, files={"file": (filename, io.BytesIO(b"%PDF-1.4 fake pdf"), "application/pdf")})
        assert res.status_code == 200, res.text
    assert [d["filename"] for d in client.get("/orag-api/documents", params={"conversation_id":conv1}).json()] == ["doc1.pdf"]
    assert [d["filename"] for d in client.get("/orag-api/documents", params={"conversation_id":conv2}).json()] == ["doc2.pdf"]
    uid = client.get("/orag-api/auth/me").json()["id"]
    assert (tmp_path / "uploads" / uid / conv1 / "doc1.pdf").is_file()
    assert (tmp_path / "uploads" / uid / conv2 / "doc2.pdf").is_file()
    aggregate = client.get("/orag-api/documents").json()
    assert {(d["filename"],d["conversation_title"]) for d in aggregate} == {("doc1.pdf","Chat one"),("doc2.pdf","Chat two")}
    other = TestClient(app.app)
    assert other.post("/orag-api/auth/register", json={"name":"B", "email":"b@example.com", "password":"passwordB"}).status_code == 200
    assert other.get("/orag-api/documents", params={"conversation_id":conv1}).status_code == 404
    assert other.post("/orag-api/query", json={"question":"x", "conversation_id":conv1}).status_code == 404
    other.close()
    result = client.post("/orag-api/query", json={"question":"unique content", "conversation_id":conv2, "use_reranker":False})
    assert result.status_code == 200, result.text
    assert {c["source"] for c in result.json()["retrieved_chunks"]} == {"doc2.pdf"}
    assert client.put(f"/orag-api/conversations/{conv2}", json={"title":"Chat two", "messages":[]}).status_code == 200
    stored = client.get("/orag-api/conversations").json()
    assert next(c for c in stored if c["id"] == conv2)["messages"]["messages"] == []
    assert [d["filename"] for d in client.get("/orag-api/documents", params={"conversation_id":conv2}).json()] == ["doc2.pdf"]
    assert client.delete(f"/orag-api/conversations/{conv1}").status_code == 200
    assert client.put(f"/orag-api/conversations/{conv1}", json={"title":"gone", "messages":[]}).status_code == 404
    assert client.get("/orag-api/documents", params={"conversation_id":conv2}).json()[0]["filename"] == "doc2.pdf"
    assert not (data_dir / uid / conv1).exists()
    assert not (tmp_path / "uploads" / uid / conv1).exists()
    assert (data_dir / uid / conv2 / "cloud_vectors.json").is_file()
    assert client.post("/orag-api/auth/logout").status_code == 200
    assert client.get("/orag-api/auth/me").status_code == 401
    client.close(); anon.close()
