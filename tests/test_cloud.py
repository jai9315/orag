"""Offline cloud-mode integration tests using deterministic provider stubs."""
import io
import os
import tempfile
import unittest
from unittest.mock import patch

os.environ["DEPLOY_MODE"] = "cloud"
os.environ["GROQ_API_KEY"] = "test-key"
os.environ["GEMINI_API_KEY"] = "AQ.test-key"

import docx
from fastapi.testclient import TestClient
import app
import api
import bm25_index
import vectorstore
import llm
import ingest


class CloudTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_store = vectorstore.CLOUD_STORE
        self.old_upload = api.UPLOAD_DIR
        self.old_bm = bm25_index._bm25
        vectorstore.CLOUD_STORE = os.path.join(self.tmp.name, "vectors.json")
        from pathlib import Path
        api.UPLOAD_DIR = Path(self.tmp.name)
        bm25_index._bm25 = bm25_index.BM25Index(os.path.join(self.tmp.name, "bm25.json"))
        self.embed = patch.object(vectorstore, "_gemini_embed", return_value=[1.0, 0.0])
        self.groq = patch.object(llm, "_generate_cloud", return_value="The document describes a solar project.")
        self.embed.start()
        self.groq.start()
        self.client = TestClient(app.app)

    def tearDown(self):
        self.client.close()
        self.embed.stop()
        self.groq.stop()
        vectorstore.CLOUD_STORE = self.old_store
        api.UPLOAD_DIR = self.old_upload
        bm25_index._bm25 = self.old_bm
        self.tmp.cleanup()

    def test_api_lifecycle(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertTrue(self.client.get("/health").json()["llm_running"])
        document = docx.Document()
        document.add_paragraph("The solar project generates renewable power for the local community.")
        data = io.BytesIO()
        document.save(data)
        result = self.client.post("/orag-api/upload", files={"file": ("project.docx", data.getvalue())})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual(len(self.client.get("/orag-api/documents").json()), 1)
        response = self.client.post("/orag-api/query", json={"question": "What is the solar project?"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["retrieval_mode"], "hybrid")
        self.assertEqual(response.json()["retrieved_chunks"][0]["retrieval_method"], "vector+bm25")
        self.assertEqual(self.client.post("/orag-api/debug/search", json={"question": "solar"}).status_code, 200)
        self.assertEqual(self.client.delete("/orag-api/documents/project.docx").status_code, 200)
        self.assertEqual(self.client.get("/orag-api/documents").json(), [])
        for path in ("/", "/terms", "/privacy"):
            self.assertEqual(self.client.get(path).status_code, 200)

    def test_root_static_and_upload_contract(self):
        self.assertIn("ORAG Document Intelligence", self.client.get("/").text)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        self.assertEqual(self.client.get("/orag-api/documents").status_code, 200)
        invalid = self.client.post("/orag-api/upload", files={"files": ("sample.txt", b"hello")})
        self.assertEqual(invalid.status_code, 422)
        unsupported = self.client.post("/orag-api/upload", files={"file": ("sample.txt", b"hello")})
        self.assertEqual(unsupported.status_code, 400)
        with TestClient(api.app) as standalone:
            self.assertEqual(standalone.get("/health").status_code, 200)
            self.assertEqual(standalone.get("/documents").status_code, 200)

    def test_session_auth(self):
        with patch.dict(os.environ, {"ORAG_AUTH": "alice:secret"}):
            with TestClient(app.app, base_url="https://testserver") as client:
                self.assertEqual(client.get("/health").status_code, 200)
                self.assertEqual(client.get("/orag-api/documents").status_code, 401)
                self.assertFalse(client.get("/orag-api/auth/me").json()["authenticated"])
                self.assertEqual(client.post("/orag-api/auth/login", json={"username":"alice","password":"wrong"}).status_code, 401)
                r = client.post("/orag-api/auth/login", json={"username":"alice","password":"secret"})
                self.assertEqual(r.status_code, 200)
                self.assertIn("httponly", r.headers["set-cookie"].lower())
                self.assertIn("secure", r.headers["set-cookie"].lower())
                self.assertTrue(client.get("/orag-api/auth/me").json()["authenticated"])
                self.assertEqual(client.get("/orag-api/documents").status_code, 200)
                client.post("/orag-api/auth/logout")
                self.assertEqual(client.get("/orag-api/documents").status_code, 401)

    def test_query_top_k_contract(self):
        with patch.object(api.retrieval, "hybrid_search", return_value=[]) as search:
            r = self.client.post("/orag-api/query", json={"question": "test", "top_k": 8})
            self.assertEqual(r.status_code, 200)
            self.assertEqual(search.call_args.kwargs["n_results"], 8)
        self.assertEqual(self.client.post("/orag-api/query", json={"question":"test", "top_k":11}).status_code, 422)
        with patch.object(api.retrieval, "search_debug", return_value={}) as debug:
            r = self.client.post("/orag-api/debug/search", json={"question": "test", "top_k": 7, "use_reranker": False})
            self.assertEqual(r.status_code, 200)
            debug.assert_called_once_with("test", n=7, use_reranker=False)

    def test_overwrite_and_filter(self):
        self.assertEqual(vectorstore.add_document(["first"], "a", "txt"), 1)
        self.assertEqual(vectorstore.add_document(["second"], "a", "txt"), 0)
        self.assertEqual(vectorstore.add_document(["second"], "a", "txt", overwrite=True), 1)
        self.assertEqual(vectorstore.query("second", source_filter="a")[0]["text"], "second")
        self.assertEqual(vectorstore.query("second", source_filter="other"), [])

    def test_provider_request_contracts(self):
        import httpx
        self.embed.stop()
        try:
            response = httpx.Response(200, json={"embedding": {"values": [3.0, 4.0]}}, request=httpx.Request("POST", "https://example.com"))
            with patch("httpx.post", return_value=response) as post:
                self.assertEqual(vectorstore._gemini_embed("test", "RETRIEVAL_QUERY"), [0.6000000238418579, 0.800000011920929])
                self.assertEqual(post.call_args.kwargs["json"]["outputDimensionality"], 768)
                self.assertEqual(post.call_args.kwargs["headers"]["x-goog-api-key"], "AQ.test-key")
                self.assertNotIn("params", post.call_args.kwargs)
        finally:
            self.embed.start()
        self.groq.stop()
        try:
            response = httpx.Response(200, json={"choices": [{"message": {"content": "answer"}}]}, request=httpx.Request("POST", "https://example.com"))
            with patch("httpx.post", return_value=response) as post:
                self.assertEqual(llm._generate_cloud([], "model"), "answer")
                self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer test-key")
        finally:
            self.groq.start()
        audio = os.path.join(self.tmp.name, "sample.wav")
        with open(audio, "wb") as f:
            f.write(b"audio")
        response = httpx.Response(200, json={"text": "transcribed"}, request=httpx.Request("POST", "https://example.com"))
        with patch("httpx.post", return_value=response) as post:
            self.assertEqual(ingest.extract_audio(audio), "transcribed")
            self.assertEqual(post.call_args.kwargs["data"]["model"], "whisper-large-v3-turbo")



if __name__ == "__main__":
    unittest.main()
