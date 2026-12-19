"""
api.py — FastAPI backend v3 (conversation memory + source highlighting)
"""

import privacy as privacy_policy
import os
import shutil
import logging
import tempfile
import time
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from threading import Lock, BoundedSemaphore
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query, Depends, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, AliasChoices, field_validator, model_validator
from functools import wraps
import auth

import ingest
import vectorstore
import bm25_index
import retrieval
import llm as llm_module
import highlight as hl
import evidence_verification as verification
import contradiction_detection as contradictions
import investigation
import knowledge_graph
import evaluation

from config import (DEPLOY_MODE, UPLOAD_DIR, MAX_UPLOAD_MB, AUDIO_MAX_MB,
                    MAX_HISTORY_MESSAGES, MAX_HISTORY_CHARS)

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(_app):
    auth.interrupt_investigations()
    auth.interrupt_evaluations()
    yield


app = FastAPI(title="ORAG", version="3.1.0", lifespan=lifespan)

@app.exception_handler(privacy_policy.ExternalConsentRequiredError)
async def consent_error(_request, exc):
    return JSONResponse(status_code=403, content={'detail':str(exc), 'error':'consent_required',
        'provider':exc.provider, 'capability':exc.capability, 'disclosure':exc.disclosure})

@app.exception_handler(privacy_policy.IncompatibleIndexError)
async def incompatible_error(_request, exc):
    return JSONResponse(status_code=409, content={'detail':str(exc), 'error':'incompatible_index'})

@app.exception_handler(privacy_policy.PrivacyPolicyError)
async def policy_error(_request, exc):
    return JSONResponse(status_code=403, content={'detail':str(exc), 'error':'privacy_policy_blocked'})



UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ── Models ────────────────────────────────────────────────────────────────────

class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class QueryRequest(BaseModel):
    question: str
    n_results: int = Field(default=5, ge=1, le=10, validation_alias=AliasChoices("n_results", "top_k"))
    source_filter: str | None = None
    use_reranker: bool = True
    history: list[HistoryItem] = Field(default_factory=list, max_length=MAX_HISTORY_MESSAGES)

    @field_validator("history")
    @classmethod
    def limit_history_chars(cls, history):
        if sum(len(item.content) for item in history) > MAX_HISTORY_CHARS:
            raise ValueError("History exceeds character limit")
        return history
    conversation_id: str | None = None
    verify_claims: bool = False
    verification_id: str | None = None
    include_latest_verification: bool = False


class QueryResponse(BaseModel):
    answer: str
    annotated_answer: str               # answer with inline [source] citations
    sources: list[str]
    num_sources: int
    model: str
    retrieved_chunks: list[dict]        # chunks with highlighted_html added
    retrieval_mode: str
    updated_history: list[dict]         # history to send back to client
    verification: dict | None = None


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    llm_ok, models = llm_module.check_llm()
    return {"status": "ok", "deploy_mode": DEPLOY_MODE, "privacy_mode": privacy_policy.effective_mode(DEPLOY_MODE).value, "privacy_mode_scope": "server_default", "llm_running": llm_ok,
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


def synchronized(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        user_id = kwargs["current_user"]["id"]
        with auth.user_lock(user_id):
            cid = kwargs.get('conversation_id')
            req = kwargs.get('req')
            if req is not None:
                cid = getattr(req, 'conversation_id', cid)
            # Invalid conversation IDs are rejected by the route itself, so do
            # not disclose ownership through privacy context resolution.
            if cid is not None and not auth.conversation_exists(user_id, cid):
                raise HTTPException(404, 'Conversation not found')
            ctx = privacy_policy.resolve_privacy_context(user_id, cid)
            with privacy_policy.privacy_scope(ctx):
                return fn(*args, **kwargs)
    return wrapper


class PrivacyModeRequest(BaseModel):
    model_config = {'extra': 'forbid'}
    mode: Literal['PRIVATE', 'HYBRID', 'CLOUD']
    allow_cloud_llm: bool | None = Field(default=None, strict=True)
    allow_cloud_stt: bool | None = Field(default=None, strict=True)


@app.get('/privacy/status')
def get_privacy_status(current_user: dict = Depends(get_current_user)):
    return privacy_policy.status(current_user['id'])


@app.put('/privacy/mode')
def update_privacy_mode(req: PrivacyModeRequest, current_user: dict = Depends(get_current_user)):
    with auth.user_lock(current_user['id']):
        # Verify both index stores are readable before committing a mode change.
        privacy_policy.indexed_backends(current_user['id'])
        saved = auth.get_user_privacy_preferences(current_user['id']) or {}
        llm_consent = req.allow_cloud_llm if req.allow_cloud_llm is not None else bool(saved.get('allow_cloud_llm', False))
        stt_consent = req.allow_cloud_stt if req.allow_cloud_stt is not None else bool(saved.get('allow_cloud_stt', False))
        auth.update_user_privacy_preferences(current_user['id'], req.mode, llm_consent, stt_consent)
        return privacy_policy.status(current_user['id'])


_evaluation_slot = BoundedSemaphore(1)

class EvaluationRequest(BaseModel):
    model_config = {'extra':'forbid'}
    configs: list[Literal['A','B','C','D','E','vector_only','bm25_only','hybrid_rrf','hybrid_rerank','hybrid_verification']] = Field(default_factory=lambda:list(evaluation.CONFIGS), min_length=1, max_length=5)
    top_k: int = Field(default=5, ge=1, le=10, strict=True)
    max_queries: int = Field(default=5, ge=1, le=10, strict=True)
    include_generation: bool = Field(default=False, strict=True)
    include_contradictions: bool = Field(default=False, strict=True)
    use_ragas: bool = Field(default=False, strict=True)


@app.post('/evaluation/run')
@synchronized
def run_evaluation(req: EvaluationRequest, current_user: dict = Depends(get_current_user)):
    if not _evaluation_slot.acquire(blocking=False):
        raise HTTPException(503, 'Evaluation capacity is busy')
    uid=current_user['id']; record=None
    try:
        dataset,_=evaluation.load_dataset()
        config=req.model_dump()
        aliases=dict(zip(('A','B','C','D','E'),evaluation.CONFIGS))
        config['configs']=[aliases.get(name,name) for name in req.configs]
        if len(set(config['configs']))!=len(config['configs']):
            raise HTTPException(422, 'Duplicate evaluation configurations')
        record=auth.create_evaluation_run(uid,dataset['dataset_version'],config)
        result=evaluation.run(config)
        auth.update_evaluation_run(uid,record['evaluation_id'],'completed',results=result,report_markdown=evaluation.markdown_report(result))
        return auth.get_evaluation_run(uid,record['evaluation_id'])
    except privacy_policy.PrivacyError:
        if record: auth.update_evaluation_run(uid,record['evaluation_id'],'failed',error='Evaluation blocked by privacy policy')
        raise
    except HTTPException:
        raise
    except Exception:
        logger.exception('Evaluation failed')
        if record: auth.update_evaluation_run(uid,record['evaluation_id'],'failed',error='Evaluation failed; check server configuration')
        raise HTTPException(500,'Evaluation failed; check server configuration') from None
    finally:
        _evaluation_slot.release()


@app.get('/evaluation/results')
def evaluation_results(current_user: dict = Depends(get_current_user)):
    return auth.list_evaluation_runs(current_user['id'])


@app.get('/evaluation/results/{evaluation_id}')
def evaluation_result(evaluation_id: str, current_user: dict = Depends(get_current_user)):
    result=auth.get_evaluation_run(current_user['id'],evaluation_id)
    if result is None:raise HTTPException(404,'Evaluation not found')
    return result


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


# Fixed maximum key count prevents unbounded in-process state.
_rate_lock = Lock()
_rate_events = OrderedDict()
RATE_LIMIT = 10
RATE_WINDOW_SECONDS = 60
RATE_MAX_KEYS = 10000


def check_auth_rate(request):
    now = time.monotonic()
    key = request.client.host if request.client else "unknown"
    with _rate_lock:
        events = _rate_events.setdefault(key, deque())
        while events and events[0] <= now - RATE_WINDOW_SECONDS:
            events.popleft()
        if len(events) >= RATE_LIMIT:
            raise HTTPException(429, "Too many authentication attempts")
        events.append(now)
        _rate_events.move_to_end(key)
        while len(_rate_events) > RATE_MAX_KEYS:
            _rate_events.popitem(last=False)


@app.post("/auth/register")
def register(payload: RegisterRequest, request: Request, response: Response):
    check_auth_rate(request)
    try:
        user = auth.register(payload.name, payload.email, payload.password)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    set_session(response, request, user)
    return user


@app.post("/auth/login")
def login(payload: LoginRequest, request: Request, response: Response):
    check_auth_rate(request)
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
@synchronized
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

def valid_signature(ext, head):
    if ext == ".pdf": return head.startswith(b"%PDF-")
    if ext == ".docx": return head.startswith(b"PK\x03\x04")
    if ext == ".bmp": return head.startswith(b"BM")
    if ext in (".tif", ".tiff"): return head.startswith((b"II\x2a\x00", b"MM\x00\x2a"))
    if ext == ".png": return head.startswith(b"\x89PNG\r\n\x1a\n")
    if ext in (".jpg", ".jpeg"): return head.startswith(b"\xff\xd8\xff")
    if ext == ".webp": return head.startswith(b"RIFF") and head[8:12] == b"WEBP"
    if ext == ".wav": return head.startswith(b"RIFF") and head[8:12] == b"WAVE"
    if ext == ".ogg": return head.startswith(b"OggS")
    if ext == ".mp3": return head.startswith(b"ID3") or (len(head) >= 2 and head[0] == 0xff and head[1] & 0xe0 == 0xe0)
    if ext in (".mp4", ".m4a"): return len(head) >= 12 and head[4:8] == b"ftyp"
    return False


@app.post("/upload")
@synchronized
def upload_file(file: UploadFile = File(...), conversation_id: str = Form(...), overwrite: bool = Query(False), current_user: dict = Depends(get_current_user)):
    user_id = current_user["id"]
    conversation_id = require_conversation(user_id, conversation_id)
    safe_name = Path(file.filename or "").name
    ext = Path(safe_name).suffix.lower()
    if ext not in ingest.SUPPORTED_FORMATS:
        raise HTTPException(400, "Unsupported file type")
    user_dir = UPLOAD_DIR / auth.valid_user_id(user_id) / conversation_id
    user_dir.mkdir(parents=True, exist_ok=True)
    limit = min(MAX_UPLOAD_MB, AUDIO_MAX_MB) if ext in {".mp3", ".mp4", ".m4a", ".wav", ".ogg"} else MAX_UPLOAD_MB
    # Temporary directory preserves the original filename for ingestion and old uploads on failure.
    try:
        with tempfile.TemporaryDirectory(dir=user_dir, prefix=".upload-") as tmp:
            save_path = Path(tmp) / safe_name
            size = 0
            with open(save_path, "wb") as out:
                while True:
                    block = file.file.read(64 * 1024)
                    if not block:
                        break
                    size += len(block)
                    if size > limit * 1024 * 1024:
                        raise HTTPException(413, "Upload exceeds size limit")
                    out.write(block)
            with open(save_path, "rb") as f:
                if not valid_signature(ext, f.read(32)):
                    raise HTTPException(400, "File signature does not match extension")
            result = ingest.process_file(str(save_path))
            vec_added = vectorstore.add_document(result["chunks"], result["filename"], result["file_type"], overwrite=overwrite, user_id=user_id, conversation_id=conversation_id)
            bm25_added = bm25_index.get_bm25(user_id, conversation_id).add_documents(result["chunks"], result["filename"], result["file_type"], overwrite=overwrite)
            if vec_added or bm25_added:
                if overwrite:
                    try:
                        knowledge_graph.prune_document(user_id, conversation_id, safe_name)
                    except privacy_policy.PrivacyError:
                        raise
                    except Exception:
                        logger.exception('Could not prune stale graph after overwrite; removing graph')
                        knowledge_graph._path(user_id, conversation_id).unlink(missing_ok=True)
                os.replace(save_path, user_dir / safe_name)
            return {"filename": result["filename"], "file_type": result["file_type"],
                    "num_chunks": result["num_chunks"], "chunks_added": max(vec_added, bm25_added),
                    "status": "indexed" if vec_added or bm25_added else "already_indexed"}
    except HTTPException:
        raise
    except ValueError:
        logger.exception("Invalid upload")
        raise HTTPException(400, "Unable to process this file") from None
    except privacy_policy.PrivacyError:
        raise
    except vectorstore.EmbeddingQuotaError:
        logger.warning("Gemini embedding quota exceeded during upload")
        raise HTTPException(429, "Gemini embedding quota reached. Wait for reset or use an API key from a new project.") from None
    except Exception:
        logger.exception("Upload processing failed")
        raise HTTPException(500, "Upload processing failed") from None
    finally:
        file.file.close()


# ── Evidence verification ─────────────────────────────────────────────────────

class PassageHint(BaseModel):
    passage_id: str = Field(min_length=1, max_length=1000)


class EvidenceRequest(BaseModel):
    conversation_id: str
    claims: list[str] | None = Field(default=None, min_length=1, max_length=verification.MAX_CLAIMS)
    question: str | None = Field(default=None, max_length=12000)
    answer: str | None = Field(default=None, max_length=12000)
    retrieved_chunks: list[PassageHint] | None = Field(default=None, max_length=20)
    n_results: int = Field(default=5, ge=1, le=10)
    use_reranker: bool = True

    @model_validator(mode="after")
    def validate_mode(self):
        if self.claims is not None:
            if self.question is not None or self.answer is not None or self.retrieved_chunks is not None:
                raise ValueError("Provide either claims or question and answer")
            if any(not claim.strip() or len(claim) > 2000 for claim in self.claims):
                raise ValueError("Claims must be non-empty and at most 2000 characters")
        elif not self.question or not self.question.strip() or not self.answer or not self.answer.strip():
            raise ValueError("Provide claims or a question and answer")
        return self


def _persist_verification(user_id, conversation_id, question, answer, claims, passages, limitations=None, retrieval_trace=None):
    result = verification.verify_claims(claims, passages, limitations)
    try:
        return auth.save_verification(user_id, conversation_id, question, answer, result, retrieval_trace=retrieval_trace)
    except ValueError:
        raise HTTPException(404, "Conversation not found") from None


@app.post("/evidence/verify")
@synchronized
def verify_evidence(req: EvidenceRequest, current_user: dict = Depends(get_current_user)):
    uid = current_user["id"]
    cid = require_conversation(uid, req.conversation_id)
    limitations = []
    claims = req.claims
    if claims is None:
        claims, limitations = verification.extract_claims(req.question, req.answer)
    passages = []
    # Search each explicit claim so unrelated claims don't all depend on one query.
    search_queries = claims if req.claims is not None else ([req.question] if claims else [])
    groups = [retrieval.hybrid_search(query=query_text, n_results=req.n_results,
                        use_reranker=req.use_reranker, user_id=uid, conversation_id=cid)
              for query_text in search_queries]
    # Interleave results so the bounded shared pool is not monopolized by the first claim.
    for rank in range(req.n_results):
        passages.extend(group[rank] for group in groups if rank < len(group))
    if req.retrieved_chunks:
        ids = [hint.passage_id for hint in req.retrieved_chunks]
        # Never trust passage text, metadata or scores supplied by the browser.
        passages.extend(vectorstore.get_passages(ids, user_id=uid, conversation_id=cid))
    return _persist_verification(uid, cid, req.question, req.answer, claims, passages, limitations)


@app.get("/evidence/verifications")
def list_evidence_verifications(conversation_id: str = Query(...), current_user: dict = Depends(get_current_user)):
    require_conversation(current_user["id"], conversation_id)
    return auth.list_verifications(current_user["id"], conversation_id)


class ContradictionRequest(BaseModel):
    conversation_id: str
    topic: str | None = Field(default=None, max_length=500)
    n_results: int = Field(default=3, ge=1, le=8)

    @field_validator("topic")
    @classmethod
    def validate_topic(cls, value):
        if value is not None:
            value = value.strip()
            if not value:
                raise ValueError("Use null for a full scan or provide a non-empty topic")
        return value


@app.post("/evidence/contradictions")
@synchronized
def scan_contradictions(req: ContradictionRequest, current_user: dict = Depends(get_current_user)):
    uid = current_user['id']
    cid = require_conversation(uid, req.conversation_id)
    docs = sorted(vectorstore.list_documents(user_id=uid, conversation_id=cid), key=lambda d: d['filename'])
    notes = []
    passages = []
    if len({doc['filename'] for doc in docs}) < 2:
        notes.append('At least two distinct indexed documents are required for a cross-document scan.')
    elif req.topic:
        if len(docs) > contradictions.MAX_DOCUMENTS:
            notes.append('Document count was limited for bounded topic scanning.')
        groups = [retrieval.hybrid_search(query=req.topic, n_results=req.n_results, source_filter=doc['filename'],
                  user_id=uid, conversation_id=cid) for doc in docs[:contradictions.MAX_DOCUMENTS]]
        # Interleave sources so one large document cannot monopolize the pool.
        for rank in range(req.n_results):
            passages.extend(group[rank] for group in groups if rank < len(group))
        if len(passages) > contradictions.MAX_PASSAGES:
            notes.append('Topic scan passage pool was limited for bounded scanning.')
            passages = passages[:contradictions.MAX_PASSAGES]
    else:
        passages, truncated = vectorstore.representative_passages(user_id=uid, conversation_id=cid,
                                max_documents=contradictions.MAX_DOCUMENTS, per_document=3)
        if truncated:
            notes.append('Full scan sampled documents and passages; it is not exhaustive.')
    result = contradictions.detect(passages, topic=req.topic, initial_limitations=notes)
    try:
        return auth.save_contradiction_run(uid, cid, req.topic, result)
    except ValueError:
        raise HTTPException(404, 'Conversation not found') from None


@app.get("/evidence/contradictions")
def list_contradictions(conversation_id: str = Query(...), current_user: dict = Depends(get_current_user)):
    require_conversation(current_user['id'], conversation_id)
    return auth.list_contradiction_runs(current_user['id'], conversation_id)


@app.get("/evidence/passage")
@synchronized
def inspect_evidence_passage(conversation_id: str = Query(...), passage_id: str = Query(..., min_length=1, max_length=1000),
                             current_user: dict = Depends(get_current_user)):
    uid = current_user['id']
    require_conversation(uid, conversation_id)
    matches = vectorstore.get_passages([passage_id], user_id=uid, conversation_id=conversation_id)
    if len(matches) != 1:
        raise HTTPException(404, 'Passage not found')
    return matches[0]


class InvestigationOptions(BaseModel):
    model_config = {'extra': 'forbid'}
    max_sub_questions: int = Field(default=3, ge=3, le=5, strict=True)
    top_k_per_query: int = Field(default=3, ge=1, le=5, strict=True)
    include_contradictions: bool = Field(default=True, strict=True)


class InvestigationRequest(BaseModel):
    model_config = {'extra': 'forbid'}
    conversation_id: str
    question: str = Field(min_length=1, max_length=2000)
    options: InvestigationOptions = Field(default_factory=InvestigationOptions)

    @field_validator('question')
    @classmethod
    def valid_question(cls, value):
        if not value.strip(): raise ValueError('Question cannot be empty')
        return value.strip()


@app.post('/investigation/run', status_code=202)
@synchronized
def run_investigation(req: InvestigationRequest, current_user: dict = Depends(get_current_user)):
    uid = current_user['id']
    cid = require_conversation(uid, req.conversation_id)
    if not vectorstore.list_documents(user_id=uid, conversation_id=cid):
        raise HTTPException(400, 'Upload at least one document before starting an investigation')
    if not investigation.reserve():
        raise HTTPException(503, 'Investigation queue is full; try again later')
    try:
        job = auth.create_investigation(uid, cid, req.question, req.options.model_dump())
    except privacy_policy.PrivacyError:
        investigation.release()
        raise
    except Exception:
        investigation.release()
        raise
    try:
        investigation.enqueue(job['investigation_id'])
    except privacy_policy.PrivacyError:
        raise
    except Exception:
        logger.exception('Could not enqueue investigation')
        auth.update_investigation(job['investigation_id'], status='failed', progress=0,
                                  stage_label='Failed', error='Investigation could not be started.')
        raise HTTPException(503, 'Investigation could not be started') from None
    return job


@app.get('/investigation/{investigation_id}')
def get_investigation(investigation_id: str, current_user: dict = Depends(get_current_user)):
    job = auth.get_investigation(current_user['id'], investigation_id)
    if not job or not auth.conversation_exists(current_user['id'], job['conversation_id']):
        raise HTTPException(404, 'Investigation not found')
    return job


@app.get('/investigations')
def list_investigations(conversation_id: str = Query(...), current_user: dict = Depends(get_current_user)):
    require_conversation(current_user['id'], conversation_id)
    return auth.list_investigations(current_user['id'], conversation_id)


# ── Query ─────────────────────────────────────────────────────────────────────

@app.post("/query", response_model=QueryResponse, response_model_exclude_none=True)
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
    if req.verify_claims:
        with retrieval.capture_trace() as captured:
            chunks = retrieval.hybrid_search(query=req.question, n_results=req.n_results,
                source_filter=req.source_filter, use_reranker=req.use_reranker,
                user_id=current_user['id'], conversation_id=conversation_id)
        captured_trace = captured.get('trace')
    else:
        chunks = retrieval.hybrid_search(query=req.question, n_results=req.n_results,
            source_filter=req.source_filter, use_reranker=req.use_reranker,
            user_id=current_user['id'], conversation_id=conversation_id)
        captured_trace = None

    # ── Generation (with history) ─────────────────────────────────────────────
    result = llm_module.generate(
        question=req.question,
        chunks=chunks,
        history=history_dicts,
    )

    # ── Highlighting ──────────────────────────────────────────────────────────
    highlighted_chunks  = hl.highlight_sources(result["answer"], chunks)
    annotated_answer    = hl.highlight_answer_citations(result["answer"], chunks)

    verified = None
    if req.verify_claims:
        claims, limitations = verification.extract_claims(req.question, result["answer"])
        verified = _persist_verification(current_user["id"], conversation_id, req.question,
                                         result["answer"], claims, chunks, limitations, retrieval_trace=captured_trace)

    return QueryResponse(
        verification=verified,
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

def _scoped_verification(uid, cid, verification_id):
    record = auth.get_verification(uid, verification_id)
    if not record or record['conversation_id'] != cid:
        raise HTTPException(404, 'Verification not found')
    return record


@app.post("/debug/search")
@synchronized
def debug_search(req: QueryRequest, current_user: dict = Depends(get_current_user)):
    uid=current_user['id']
    cid=req.conversation_id or next(iter(auth.conversation_titles(uid)), None)
    if cid is None: raise HTTPException(404, 'Create a conversation before running retrieval debug')
    require_conversation(uid,cid)
    record=None
    if req.verification_id:
        record=_scoped_verification(uid,cid,req.verification_id)
    elif req.include_latest_verification:
        runs=auth.list_verifications(uid,cid)
        if runs: record=_scoped_verification(uid,cid,runs[0]['id'])
    trace=retrieval.search_debug(req.question,n=req.n_results,use_reranker=req.use_reranker,
                                 source_filter=req.source_filter,user_id=uid,conversation_id=cid)
    trace['claim_evidence_map']=verification.claim_evidence_map(record,trace) if record else []
    trace['verification_id']=record['id'] if record else None
    return trace


@app.get('/debug/trace/{verification_id}')
def get_debug_trace(verification_id: str, current_user: dict = Depends(get_current_user)):
    uid=current_user['id']
    record=auth.get_verification(uid,verification_id)
    if not record or not auth.conversation_exists(uid,record['conversation_id']):
        raise HTTPException(404, 'Verification not found')
    trace=record['retrieval_trace']
    return {'verification_id':verification_id,'conversation_id':record['conversation_id'],
            'trace':trace,'claim_evidence_map':verification.claim_evidence_map(record,trace),
            'limitations':[] if trace is not None else ['No retrieval trace was saved for this verification.']}


class KnowledgeGraphRequest(BaseModel):
    model_config = {'extra':'forbid'}
    conversation_id: str
    max_passages: int = Field(default=24, ge=1, le=knowledge_graph.MAX_PASSAGES, strict=True)


@app.post('/knowledge-graph/build')
@synchronized
def build_knowledge_graph(req: KnowledgeGraphRequest, current_user: dict = Depends(get_current_user)):
    uid=current_user['id']; cid=require_conversation(uid,req.conversation_id)
    if not vectorstore.list_documents(user_id=uid,conversation_id=cid):
        raise HTTPException(400,'Upload at least one document before building a graph')
    return knowledge_graph.build(uid,cid,req.max_passages)


@app.get('/knowledge-graph')
@synchronized
def get_knowledge_graph(conversation_id: str = Query(...), current_user: dict = Depends(get_current_user)):
    uid=current_user['id']; cid=require_conversation(uid,conversation_id)
    return knowledge_graph.load(uid,cid)


@app.get('/knowledge-graph/entities/{entity_id}')
@synchronized
def get_knowledge_graph_entity(entity_id: str, conversation_id: str = Query(...), current_user: dict = Depends(get_current_user)):
    uid=current_user['id']; cid=require_conversation(uid,conversation_id)
    detail=knowledge_graph.entity_detail(uid,cid,entity_id)
    if detail is None:raise HTTPException(404,'Entity not found')
    return detail


# ── Document management ───────────────────────────────────────────────────────

@app.get("/documents")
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
    try:
        knowledge_graph.prune_document(user_id, conversation_id, filename)
    except privacy_policy.PrivacyError:
        raise
    except Exception:
        logger.exception('Could not prune stale graph; removing graph')
        knowledge_graph._path(user_id, conversation_id).unlink(missing_ok=True)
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
