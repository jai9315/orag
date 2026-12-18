"""Cloud backend contracts and mandatory account gate."""
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import api
import app
import auth
import bm25_index
import vectorstore


def test_cloud_index_and_auth_contracts(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DATA_DIR", tmp_path / "vectordb")
    monkeypatch.setattr(vectorstore, "DATA_DIR", tmp_path / "vectordb")
    monkeypatch.setattr(vectorstore, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(api, "DEPLOY_MODE", "cloud")
    bm25_index._indexes.clear()
    monkeypatch.setattr(vectorstore, "_gemini_embed", lambda text, task_type: [1.0, 0.0])
    uid = "a" * 32
    assert vectorstore.add_document(["first"], "doc.txt", "TXT", user_id=uid) == 1
    assert vectorstore.add_document(["second"], "doc.txt", "TXT", user_id=uid) == 0
    assert vectorstore.add_document(["second"], "doc.txt", "TXT", overwrite=True, user_id=uid) == 1
    assert vectorstore.query("second", source_filter="doc.txt", user_id=uid)[0]["text"] == "second"
    assert vectorstore.list_documents(user_id="b" * 32) == []

    client = TestClient(app.app)
    assert client.get("/health").status_code == 200
    assert client.get("/orag-api/documents").status_code == 401
    r = client.post("/orag-api/auth/register", json={"name":"Test", "email":"test@example.com", "password":"password123"})
    assert r.status_code == 200, r.text
    assert "httponly" in r.headers["set-cookie"].lower()
    assert client.get("/orag-api/auth/me").json()["email"] == "test@example.com"
    assert client.post("/orag-api/auth/logout").status_code == 200
    assert client.get("/orag-api/auth/me").status_code == 401
    client.close()
