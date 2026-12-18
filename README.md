# ORAG
### Offline & Hybrid Retrieval-Augmented Generation

In local mode, inference runs offline. Cloud mode uses Groq and Gemini APIs.
Supports: **PDF · DOCX · Images (OCR) · Audio/Voice (Whisper STT)**

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                        UI (Gradio)                       │
│              http://localhost:7860                       │
└──────────────────────┬──────────────────────────────────┘
                       │ HTTP
┌──────────────────────▼──────────────────────────────────┐
│                  FastAPI Backend                         │
│               http://localhost:8000                     │
│                                                         │
│  /upload → ingest.py → vectorstore.py + bm25_index.py  │
│  /query  → retrieval.py (hybrid + RRF + reranker)      │
│           → llm.py → highlight.py → response           │
│  /debug/search → retrieval.py (stage diagnostics)      │
└──────┬────────────────────────┬────────────────────────┘
       │                        │
┌──────▼──────┐     ┌───────────▼───────────────────────┐
│  ChromaDB   │     │         Ollama                    │
│ (vectordb/) │     │   localhost:11434                 │
│ + MiniLM    │     │   llama3.2:3b (4GB VRAM)         │
│  embeddings │     └───────────────────────────────────┘
│ + BM25 JSON │
└─────────────┘
```

## File Processing Pipeline

```
File Upload
    │
    ├── .pdf  → PyMuPDF (native text) → Tesseract OCR (scanned pages)
    ├── .docx → python-docx (paragraphs + tables)
    ├── .png/.jpg/.jpeg/.tiff → Tesseract OCR
    └── .mp3/.wav/.mp4/.m4a → Whisper base (offline STT)
    │
    ▼
Text Chunks (512 characters, 64 overlap)
    │
    ▼
Embeddings (all-MiniLM-L6-v2, CPU)
    │
    ▼
ChromaDB (persistent, cosine similarity)
```

## Hardware Recommendations

| Component | Min | Used Here |
|-----------|-----|-----------|
| GPU VRAM | 4GB | RTX 3050 4GB |
| RAM | 8GB | Manageable |
| Storage | 10GB free | SSD preferred |
| OS | Linux/Windows/Mac | Any |

## Setup (First Time)

```bash
# Clone or extract the project
cd multimodal-rag

# Run setup (installs deps, Tesseract, ffmpeg, pulls LLM)
bash setup.sh
```

## Running

Open **3 separate terminals**:

```bash
# Terminal 1 — Ollama LLM server
ollama serve

# Terminal 2 — API backend
python api.py
# → http://localhost:8000/docs  (Swagger UI)

# Terminal 3 — Gradio frontend
python ui.py
# → http://localhost:7860
```

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | System status |
| `POST` | `/upload` | Upload & index a file (`?overwrite=true` to re-index) |
| `POST` | `/query` | Ask a question |
| `POST` | `/debug/search` | Inspect each retrieval stage for a query |
| `GET` | `/documents` | List indexed files |
| `DELETE` | `/documents/{filename}` | Remove a file |
| `GET` | `/stats` | Vector store stats |

## Switching LLM Models

Edit `llm.py` → `DEFAULT_MODEL`:

```python
DEFAULT_MODEL = "llama3.2:3b"    # Default — 4GB VRAM
# DEFAULT_MODEL = "phi3.5"       # Smaller, faster
# DEFAULT_MODEL = "mistral:7b-q4" # Better quality, needs 6GB VRAM
```

Then pull with: `ollama pull <model-name>`

## Project Structure

```
multimodal-rag/
├── ingest.py        # File extraction (PDF/DOCX/Image/Audio)
├── vectorstore.py   # ChromaDB operations + embeddings
├── bm25_index.py    # BM25 keyword index (JSON persistence)
├── retrieval.py     # Hybrid search (vector + BM25 + RRF + reranker)
├── highlight.py     # Source sentence highlighting + answer citations
├── llm.py           # Ollama LLM wrapper + RAG prompt + history
├── api.py           # FastAPI REST API
├── ui.py            # Gradio frontend
├── requirements.txt
├── setup.sh
├── start.bat        # Windows launcher (Ollama + API + UI)
├── demo/            # Screenshots + demo video
├── uploads/         # Uploaded files (auto-created)
└── vectordb/        # ChromaDB + BM25 persistent stores (auto-created)
```

## Troubleshooting

**Ollama not connecting**  
→ Run `ollama serve` in a separate terminal

**Out of VRAM**  
→ Ollama auto-offloads to CPU. For a smaller footprint, switch `OLLAMA_MODEL` to `phi3.5` (see "Switching LLM Models") or set `OLLAMA_MODEL` via environment variable.

**Tesseract not found**  
→ Windows: install from https://github.com/UB-Mannheim/tesseract/wiki, add to PATH

**ffmpeg not found (audio/video upload fails)**  
→ ffmpeg is required for Whisper audio/video ingestion. Linux: `sudo apt-get install -y ffmpeg`. macOS: `brew install ffmpeg`. Windows: install from https://ffmpeg.org/download.html and add to PATH. `setup.sh` installs it automatically on Linux/macOS.

**Audio transcription slow**  
→ Change `whisper.load_model("base")` to `"tiny"` in `ingest.py` for 3x speed

**8GB RAM pressure**  
→ Don't upload audio and large PDFs simultaneously. Process sequentially.

## ORAG cloud deployment

The default remains `DEPLOY_MODE=local`: run the existing Ollama, API and UI
setup above. For a single-process deployment, install `requirements-cloud.txt`,
set `DEPLOY_MODE=cloud`, `GROQ_API_KEY`, and `GEMINI_API_KEY`, then run
`python app.py`. `PORT` defaults to 7860 and `GROQ_MODEL` defaults to
`openai/gpt-oss-20b`. The included Dockerfile and `render.yaml` provide a
Render blueprint; configure the two keys in Render. The single-process app
serves the custom UI; Gradio remains optional for the separate local launcher.
Cloud mode sends document chunks and
queries to Gemini, conversation context to Groq, and audio to Groq; it skips
the local reranker. Health reports key presence, not provider connectivity.

**Security and persistence:** `ORAG_AUTH=user:password` enables a shared
sign-in for the single-process UI and protects `/orag-api` routes with a signed,
HttpOnly session cookie. Set a strong `ORAG_SESSION_SECRET` for stable sessions
across restarts; otherwise sessions are invalidated on restart. Cookies are
Secure in cloud mode, so use HTTPS. `/health` stays public for Render and
includes index statistics. The standalone `api.py` server does not enforce
this app's session authentication. This basic shared-account setup is not a
replacement for a full identity service or per-user isolation.

Render Free's filesystem is ephemeral: uploads and indexes are lost on
restart/redeploy. The JSON vector store loads vectors in memory and has no
corpus or file-size limit; under-512 MB operation is not guaranteed for large
corpora or OCR/audio processing. Free API quotas, supported formats and provider
availability apply. The `/terms` and `/privacy` notices are drafts: an operator
must publish legally reviewed, deployment-specific policies.

In single-process mode the document API is mounted under `/orag-api`, for
example `/orag-api/upload` and `/orag-api/documents`. The Render health check
remains `/health`. When running `api.py` standalone, API endpoints remain at
the root. The optional Gradio frontend can still be run separately using the
local requirements; it is not installed in the cloud image.
