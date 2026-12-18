"""
api.py — FastAPI backend v3 (conversation memory + source highlighting)
"""

import os
import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query, Depends, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, AliasChoices
from threading import RLock
from functools import wraps
import auth

import ingest
import vectorstore
import bm25_index
import retrieval
import llm as llm_module
import highlight as hl

DEPLOY_MODE = os.getenv("DEPLOY_MODE", "local").lower()

app = FastAPI(title="ORAG", version="3.1.0")


UPLOAD_DIR = Path("./uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


# ── Models ────────────────────────────────────────────────────────────────────

class HistoryItem(BaseModel):
    role: str       # "user" | "assistant"
    content: str

class QueryRequest(BaseModel):
    question: str
    n_results: int = Field(default=5, ge=1, le=10, validation_alias=AliasChoices("n_results", "top_k"))
    source_filter: str | None = None
    use_reranker: bool = True
    history: list[HistoryItem] = []     # conversation history from client
    conversation_id: str | None = None


class QueryResponse(BaseModel):
    answer: str
    annotated_answer: str               # answer with inline [source] citations
    sources: list[str]
    num_sources: int
    model: str
    retrieved_chunks: list[dict]        # chunks with highlighted_html added
    retrieval_mode: str
    updated_history: list[dict]         # history to send back to client


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    llm_ok, models = llm_module.check_llm()
    return {"status": "ok", "deploy_mode": DEPLOY_MODE, "llm_running": llm_ok,
            "ollama_running": llm_ok, "available_models": models if llm_ok else []}


def require_conversation(user_id: str, conversation_id: str):
    if not auth.conversation_exists(user_id, conversation_id):
        raise HTTPException(404, "Conversation not found")
    return conversation_id


def get_current_user(request: Request):
    user = auth.user_for_session(request.cookies.get("orag_session", ""))
    if user is None:
        raise HTTPException(401, "Sign in required")
    return user


_locks = {}
_locks_guard = RLock()

def synchronized(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        user_id = kwargs["current_user"]["id"]
        with _locks_guard:
            lock = _locks.setdefault(user_id, RLock())
        with lock:
            return fn(*args, **kwargs)
    return wrapper


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str

class LoginRequest(BaseModel):
    email: str
    password: str

class ConversationRequest(BaseModel):
    title: str = Field(default="New conversation", max_length=200)
    messages: list[dict] = Field(default_factory=list)
    history: list[dict] = Field(default_factory=list)


def set_session(response: Response, request: Request, user):
    token = auth.new_session(user["id"])
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto", "").lower() == "https"
    response.set_cookie("orag_session", token, max_age=auth.SESSION_TTL, httponly=True,
                        samesite="lax", secure=secure, path="/")


@app.post("/auth/register")
def register(payload: RegisterRequest, request: Request, response: Response):
    try:
        user = auth.register(payload.name, payload.email, payload.password)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    set_session(response, request, user)
    return user


@app.post("/auth/login")
def login(payload: LoginRequest, request: Request, response: Response):
    user = auth.authenticate(payload.email, payload.password)
    if user is None:
        raise HTTPException(401, "Invalid email or password")
    set_session(response, request, user)
    return user


@app.post("/auth/logout")
def logout(request: Request, response: Response):
    auth.revoke(request.cookies.get("orag_session", ""))
    response.delete_cookie("orag_session", path="/", httponly=True, samesite="lax")
    return {"status": "signed out"}


@app.get("/auth/me")
def me(current_user: dict = Depends(get_current_user)):
    return current_user


@app.get("/conversations")
def list_conversations(current_user: dict = Depends(get_current_user)):
    return auth.conversations(current_user["id"])


@app.post("/conversations")
def create_conversation(payload: ConversationRequest, current_user: dict = Depends(get_current_user)):
    cid = auth.create_conversation(current_user["id"], payload.title, {"messages": payload.messages, "history": payload.history})
    return {"id": cid, "title": payload.title, "messages": payload.messages, "history": payload.history}


@app.put("/conversations/{conv_id}")
def update_conversation(conv_id: str, payload: ConversationRequest, current_user: dict = Depends(get_current_user)):
    if not auth.update_conversation(current_user["id"], conv_id, payload.title, {"messages": payload.messages, "history": payload.history}):
        raise HTTPException(404, "Conversation not found")
    return {"id": conv_id, "title": payload.title, "messages": payload.messages, "history": payload.history}


@app.delete("/conversations/{conv_id}")
def delete_conversation(conv_id: str, current_user: dict = Depends(get_current_user)):
    if not auth.conversation_exists(current_user["id"], conv_id):
        raise HTTPException(404, "Conversation not found")
    uid = auth.valid_user_id(current_user["id"])
    if not auth.delete_conversation(uid, conv_id):
        raise HTTPException(404, "Conversation not found")
    shutil.rmtree(UPLOAD_DIR / uid / conv_id, ignore_errors=True)
    shutil.rmtree(auth.DATA_DIR / uid / conv_id, ignore_errors=True)
    bm25_index.remove_scope(uid, conv_id)
    vectorstore.remove_scope(uid, conv_id)
    return {"status": "deleted"}


@app.get("/terms", response_class=HTMLResponse, include_in_schema=False)
def terms():
    return legal_page("Terms of Service", "This deployment has not published approved terms. The operator must provide terms before offering this service. Do not upload material unless you have permission to process it. Outputs may be incorrect and should be independently checked.")


@app.get("/privacy", response_class=HTMLResponse, include_in_schema=False)
def privacy():
    return legal_page("Privacy Policy", "This is a technical notice, not an operator-approved privacy policy. The operator must publish a complete policy and contact details. Uploaded files and indexes are stored on the server. In cloud mode document text and questions are sent to Gemini and Groq for processing; audio is sent to Groq. Do not submit sensitive information without authorization. The operator controls retention and access.")


def legal_page(title, body):
    return f"""<!doctype html><html lang="en"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title} | ORAG</title><body style="font:16px/1.7 system-ui;background:#f2f0e9;color:#222c29;max-width:44rem;margin:4rem auto;padding:0 1.5rem"><nav><a href="/">ORAG home</a> / <a href="/terms">Terms</a> / <a href="/privacy">Privacy</a></nav><main><h1>{title}</h1><p>{body}</p></main></body></html>"""


# ── Upload ────────────────────────────────────────────────────────────────────

@app.post("/upload")
@synchronized
def upload_file(file: UploadFile = File(...), conversation_id: str = Form(...), overwrite: bool = Query(False), current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    conversation_id = require_conversation(user_id, conversation_id)
    ext = Path(file.filename).suffix.lower()
    if ext not in ingest.SUPPORTED_FORMATS:
        raise HTTPException(400, f"Unsupported: {ext}")

    safe_name = Path(file.filename).name
    user_dir = UPLOAD_DIR / auth.valid_user_id(user_id) / conversation_id
    user_dir.mkdir(parents=True, exist_ok=True)
    save_path = user_dir / safe_name
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        result     = ingest.process_file(str(save_path))
        vec_added  = vectorstore.add_document(result["chunks"], result["filename"], result["file_type"], overwrite=overwrite, user_id=user_id, conversation_id=conversation_id)
        bm25_added = bm25_index.get_bm25(user_id, conversation_id).add_documents(result["chunks"], result["filename"], result["file_type"], overwrite=overwrite)
        already    = vec_added == 0 and bm25_added == 0
        return {
            "filename":    result["filename"],
            "file_type":   result["file_type"],
            "num_chunks":  result["num_chunks"],
            "chunks_added": max(vec_added, bm25_added),
            "status":      "already_indexed" if already else "indexed",
        }
    except Exception as e:
        raise HTTPException(500, str(e))


# ── Query ─────────────────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse)
@synchronized
def query_documents(req: QueryRequest, current_user: dict = Depends(get_current_user)):
    conversation_id = require_conversation(current_user["id"], req.conversation_id)
    if not vectorstore.list_documents(user_id=current_user["id"], conversation_id=conversation_id):
        raise HTTPException(400, "Upload a file to this chat before asking a question.")
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")

    # Convert Pydantic history items → plain dicts for llm.py
    history_dicts = [{"role": h.role, "content": h.content} for h in req.history]

    # ── Retrieval ─────────────────────────────────────────────────────────────
    chunks = retrieval.hybrid_search(
        query=req.question,
        n_results=req.n_results,
        source_filter=req.source_filter,
        use_reranker=req.use_reranker,
        user_id=current_user["id"],
        conversation_id=conversation_id,
    )

    # ── Generation (with history) ─────────────────────────────────────────────
    result = llm_module.generate(
        question=req.question,
        chunks=chunks,
        history=history_dicts,
    )

    # ── Highlighting ──────────────────────────────────────────────────────────
    highlighted_chunks  = hl.highlight_sources(result["answer"], chunks)
    annotated_answer    = hl.highlight_answer_citations(result["answer"], chunks)

    return QueryResponse(
        answer=result["answer"],
        annotated_answer=annotated_answer,
        sources=result["sources"],
        num_sources=result["num_sources"],
        model=result["model"],
        retrieved_chunks=highlighted_chunks,
        retrieval_mode="hybrid+reranker" if req.use_reranker and any("rerank_score" in c for c in chunks) else "hybrid",
        updated_history=result["updated_history"],
    )


# ── Debug ─────────────────────────────────────────────────────────────────────

@app.post("/debug/search")
@synchronized
def debug_search(req: QueryRequest, current_user: dict = Depends(get_current_user)):
    conversation_id = req.conversation_id or next(iter(auth.conversation_titles(current_user["id"])), None)
    if conversation_id is None:
        raise HTTPException(404, "Create a conversation before running retrieval debug")
    conversation_id = require_conversation(current_user["id"], conversation_id)
    return retrieval.search_debug(req.question, n=req.n_results, use_reranker=req.use_reranker, user_id=current_user["id"], conversation_id=conversation_id)


# ── Document management ───────────────────────────────────────────────────────

@app.get("/documents")
@synchronized
def list_documents(conversation_id: str | None = Query(None), current_user: dict = Depends(get_current_user)):
    uid = current_user["id"]
    titles = auth.conversation_titles(uid)
    if conversation_id is not None:
        conversation_id = require_conversation(uid, conversation_id)
        return [{**d, "conversation_id": conversation_id, "conversation_title": titles[conversation_id]}
                for d in vectorstore.list_documents(user_id=uid, conversation_id=conversation_id)]
    documents = []
    for cid, title in titles.items():
        documents.extend({**d, "conversation_id": cid, "conversation_title": title}
                         for d in vectorstore.list_documents(user_id=uid, conversation_id=cid))
    return documents


@app.delete("/documents/{filename}")
@synchronized
def delete_document(filename: str, conversation_id: str = Query(...), current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    conversation_id = require_conversation(user_id, conversation_id)
    v = vectorstore.delete_document(filename, user_id=user_id, conversation_id=conversation_id)
    b = bm25_index.get_bm25(user_id, conversation_id).delete_document(filename)
    if v == 0 and b == 0:
        raise HTTPException(404, f"{filename} not found")
    p = UPLOAD_DIR / auth.valid_user_id(user_id) / conversation_id / Path(filename).name
    if p.exists():
        p.unlink()
    return {"filename": filename, "vec_deleted": v, "bm25_deleted": b, "status": "deleted"}


@app.get("/stats")
@synchronized
def get_stats(conversation_id: str = Query(...), current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    conversation_id = require_conversation(user_id, conversation_id)
    return {"vectorstore": vectorstore.get_stats(user_id=user_id, conversation_id=conversation_id), "bm25": bm25_index.get_bm25(user_id, conversation_id).stats()}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=os.getenv("DEV_RELOAD", "0") == "1")
