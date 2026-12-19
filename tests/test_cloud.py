"""Cloud vector persistence remains isolated at conversation scope."""
import pytest
import vectorstore


def test_cloud_vectors_are_conversation_scoped(tmp_path, monkeypatch):
    monkeypatch.setattr(vectorstore, "DATA_DIR", tmp_path)
    monkeypatch.setattr(vectorstore, "DEPLOY_MODE", "cloud")
    monkeypatch.setattr(vectorstore, "_gemini_embed", lambda text, task_type: [1.0, 0.0])
    monkeypatch.setattr(vectorstore, "_gemini_embed_batch", lambda texts: [[1.0, 0.0] for _ in texts])
    uid, conv1, conv2 = "a" * 32, "b" * 32, "c" * 32
    assert vectorstore.add_document(["one"], "same.pdf", "PDF", user_id=uid, conversation_id=conv1) == 1
    assert vectorstore.add_document(["two"], "same.pdf", "PDF", user_id=uid, conversation_id=conv2) == 1
    assert vectorstore.query("q", user_id=uid, conversation_id=conv1)[0]["text"] == "one"
    assert vectorstore.query("q", user_id=uid, conversation_id=conv2)[0]["text"] == "two"
    assert vectorstore.list_documents(user_id=uid, conversation_id=conv1)[0]["filename"] == "same.pdf"
    with pytest.raises(ValueError):
        vectorstore.list_documents(user_id=uid, conversation_id="../../bad")
