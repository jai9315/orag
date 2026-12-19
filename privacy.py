"""Privacy policy primitives for Phase 7A.

Application-layer URL checks are not an OS firewall or a sandbox. They cannot
restrict network access by arbitrary libraries, subprocesses, or native code.
These primitives do not protect callers that have not been wired to use them.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from urllib.parse import urlsplit

import httpx


class PrivacyMode(str, Enum):
    PRIVATE = 'PRIVATE'
    HYBRID = 'HYBRID'
    CLOUD = 'CLOUD'


class PrivacyError(Exception):
    """Base class for privacy decisions."""


class PrivacyPolicyError(PrivacyError):
    """A request is forbidden by the active privacy policy."""


class IncompatibleIndexError(PrivacyPolicyError):
    """Switching modes would select an incompatible index backend."""


class ExternalConsentRequiredError(PrivacyPolicyError):
    def __init__(self, provider: str, capability: str, disclosure: str):
        self.provider = provider
        self.capability = capability
        self.disclosure = disclosure
        super().__init__(f'Consent required for {provider} {capability}')


@dataclass(frozen=True)
class PrivacyContext:
    user_id: str
    mode: PrivacyMode
    allow_cloud_llm: bool = False
    allow_cloud_stt: bool = False
    conversation_id: str | None = None

    def __post_init__(self):
        object.__setattr__(self, 'mode', PrivacyMode(self.mode))


_current: ContextVar[PrivacyContext | None] = ContextVar('privacy_context', default=None)


@contextmanager
def privacy_scope(ctx: PrivacyContext):
    if not isinstance(ctx, PrivacyContext):
        raise TypeError('privacy_scope requires a PrivacyContext')
    token = _current.set(ctx)
    try:
        yield ctx
    finally:
        _current.reset(token)


def current_context() -> PrivacyContext:
    ctx = _current.get()
    if ctx is None:
        raise PrivacyPolicyError('No privacy context is active')
    return ctx


_DISCLOSURES = {
    'llm': ('Groq', 'Questions, conversation history and retrieved document passages may be sent to Groq.'),
    'stt': ('Groq', 'Uploaded audio may be sent to Groq for transcription.'),
    'embeddings': ('Gemini', 'Document passages or search queries may be sent to Google Gemini.'),
}


def _origin(value: str) -> tuple[str, str, int]:
    try:
        p = urlsplit(str(value))
        if p.scheme not in ('http', 'https') or not p.hostname or p.username is not None or p.password is not None:
            raise ValueError('invalid origin')
        return p.scheme, p.hostname.lower(), p.port or (443 if p.scheme == 'https' else 80)
    except (ValueError, TypeError):
        raise PrivacyPolicyError('Invalid outbound URL') from None


def _ollama_origin() -> tuple[str, str, int]:
    base = os.getenv('OLLAMA_BASE', 'http://localhost:11434')
    origin = _origin(base)
    parsed = urlsplit(base)
    if origin[1] not in ('localhost', '127.0.0.1', '::1') or parsed.query or parsed.fragment:
        raise PrivacyPolicyError('OLLAMA_BASE must be a loopback URL')
    return origin


def validate_request(url: str, capability: str, ctx: PrivacyContext | None = None):
    """Validate an initial URL before dispatch. Provider endpoints are allowlisted."""
    ctx = ctx or current_context()
    origin = _origin(url)
    if capability == 'ollama':
        if origin != _ollama_origin():
            raise PrivacyPolicyError('Only the configured loopback Ollama origin is allowed')
        return
    allowed = {'llm': ('https', 'api.groq.com', 443),
               'stt': ('https', 'api.groq.com', 443),
               'embeddings': ('https', 'generativelanguage.googleapis.com', 443)}
    if capability not in allowed or origin != allowed[capability]:
        raise PrivacyPolicyError('External provider URL is not allowlisted')
    if ctx.mode == PrivacyMode.PRIVATE or (ctx.mode == PrivacyMode.HYBRID and capability == 'embeddings'):
        raise PrivacyPolicyError('External processing is prohibited in this mode')
    if ctx.mode == PrivacyMode.HYBRID and not getattr(ctx, 'allow_cloud_' + capability):
        provider, disclosure = _DISCLOSURES[capability]
        raise ExternalConsentRequiredError(provider, capability, disclosure)




def effective_mode(fallback=None):
    ctx = _current.get()
    if ctx is not None:
        return ctx.mode
    from config import PRIVACY_MODE
    # Deployment defaults are normally identical to fallback; this also keeps
    # legacy standalone module callers using their configured deployment mode.
    if fallback is not None and not (os.getenv('PRIVACY_MODE') or os.getenv('ORAG_PRIVACY_MODE')):
        return PrivacyMode.CLOUD if fallback == 'cloud' else PrivacyMode.PRIVATE
    return PrivacyMode(PRIVACY_MODE)


def _request_context():
    ctx = _current.get()
    if ctx is None:
        return PrivacyContext('', effective_mode())
    return ctx


def audit_decision(capability, allowed, reason):
    ctx = _current.get()
    if not ctx or not ctx.user_id:
        return
    import auth
    provider = {'llm':'Groq', 'stt':'Groq', 'embeddings':'Gemini', 'ollama':'Ollama'}.get(capability)
    if provider:
        auth.record_privacy_audit(ctx.user_id, ctx.conversation_id, capability, provider,
                                  ctx.mode, allowed, reason)


def authorize(url, capability):
    try:
        validate_request(url, capability, _request_context())
    except ExternalConsentRequiredError:
        audit_decision(capability, False, 'consent_required')
        raise
    except PrivacyError:
        audit_decision(capability, False, 'policy_blocked')
        raise


@contextmanager
def guarded_client(capability: str, *, transport=None, timeout=30):
    """Client validating every dispatch. Redirects are disabled and all 3xx fail closed."""
    def request_hook(request):
        authorize(str(request.url), capability)
        audit_decision(capability, True, 'allowed')

    def response_hook(response):
        if 300 <= response.status_code < 400:
            audit_decision(capability, False, 'redirect_blocked')
            raise PrivacyPolicyError('Outbound redirects are blocked')

    with httpx.Client(transport=transport, timeout=timeout, follow_redirects=False,
                      trust_env=False, event_hooks={'request': [request_hook], 'response': [response_hook]}) as client:
        yield client


def guarded_request(method: str, url: str, *, capability: str, transport=None, timeout=30, **kwargs):
    if 'follow_redirects' in kwargs:
        raise ValueError('Redirect behavior cannot be overridden')
    with guarded_client(capability, transport=transport, timeout=timeout) as client:
        return client.request(method, url, **kwargs)


def local_dependencies_available() -> bool:
    """Check availability without importing torch or initializing local models."""
    import importlib.util
    try:
        return all(importlib.util.find_spec(name) is not None
                   for name in ('chromadb', 'sentence_transformers'))
    except (ImportError, ValueError):
        return False


def resolve_privacy_context(user_id: str, conversation_id: str | None = None) -> PrivacyContext:
    import auth
    from config import PRIVACY_MODE
    auth.valid_user_id(user_id)
    if conversation_id is not None and not auth.conversation_exists(user_id, conversation_id):
        raise PrivacyPolicyError('Conversation is not owned by this user')
    prefs = auth.get_user_privacy_preferences(user_id)
    import vectorstore
    default_mode = effective_mode(vectorstore.DEPLOY_MODE)
    return PrivacyContext(user_id, prefs['mode'] if prefs else default_mode,
                          bool(prefs['allow_cloud_llm']) if prefs else False,
                          bool(prefs['allow_cloud_stt']) if prefs else False,
                          conversation_id)


def ensure_mode_compatible(user_id: str, mode: PrivacyMode):
    """Conservatively reject transitions if the opposite backend has data.

    API index writes and preference updates share a process-local lock. This
    does not coordinate independent server processes or external writers.
    """
    import auth
    import json
    import sqlite3
    from pathlib import Path
    user_id = auth.valid_user_id(user_id)
    mode = PrivacyMode(mode)
    if mode != PrivacyMode.CLOUD and not local_dependencies_available():
        raise IncompatibleIndexError('Local index dependencies are unavailable')
    data_dir = Path(auth.DATA_DIR)
    if mode != PrivacyMode.CLOUD:
        base = data_dir / user_id
        if base.exists():
            for path in base.glob('*/cloud_vectors.json'):
                try:
                    with path.open(encoding='utf-8') as f:
                        data = json.load(f)
                    if not isinstance(data, dict) or not isinstance(data.get('docs'), list):
                        raise ValueError('invalid index')
                    if data['docs']:
                        raise IncompatibleIndexError('Cloud indexed documents must be removed before using a local index')
                except (OSError, ValueError, TypeError) as exc:
                    raise IncompatibleIndexError('Cannot verify cloud index compatibility') from exc
    else:
        db_path = data_dir / 'chroma.sqlite3'
        if db_path.exists():
            try:
                # Read only: never initialize Chroma or silently create an index.
                uri = db_path.resolve().as_uri() + '?mode=ro'
                with sqlite3.connect(uri, uri=True) as db:
                    found = db.execute('''SELECT 1 FROM collections c
                        JOIN segments s ON s.collection=c.id
                        JOIN embeddings e ON e.segment_id=s.id
                        WHERE c.name LIKE ? LIMIT 1''', ('orag_' + user_id + '_%',)).fetchone()
                if found:
                    raise IncompatibleIndexError('Local indexed documents must be removed before using a cloud index')
            except sqlite3.Error as exc:
                raise IncompatibleIndexError('Cannot verify local index compatibility') from exc


def indexed_backends(user_id):
    """Inspect persisted indexes without loading local models; errors fail closed."""
    import auth
    import json
    import sqlite3
    from pathlib import Path
    uid = auth.valid_user_id(user_id)
    root = Path(auth.DATA_DIR)
    cloud = False
    for path in (root / uid).glob('*/cloud_vectors.json'):
        try:
            with path.open(encoding='utf-8') as f:
                obj = json.load(f)
            if not isinstance(obj, dict) or not isinstance(obj.get('docs'), list):
                raise ValueError('Invalid index')
            cloud |= bool(obj['docs'])
        except (OSError, ValueError, TypeError) as exc:
            raise IncompatibleIndexError('Cannot verify cloud index compatibility') from exc
    local = False
    path = root / 'chroma.sqlite3'
    if path.exists():
        try:
            with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as con:
                local = bool(con.execute('''SELECT 1 FROM collections c
                    JOIN segments s ON s.collection=c.id JOIN embeddings e ON e.segment_id=s.id
                    WHERE c.name LIKE ? LIMIT 1''', ('orag_' + uid + '_%',)).fetchone())
        except sqlite3.Error as exc:
            raise IncompatibleIndexError('Cannot verify local index compatibility') from exc
    return {'local': local, 'cloud': cloud}


def status(user_id):
    """Return user-scoped execution metadata, without importing local models."""
    import auth
    import config
    ctx = resolve_privacy_context(user_id)
    prefs = auth.get_user_privacy_preferences(user_id)
    caps = {'local_stack_available': local_dependencies_available(),
            'cloud_llm_configured': bool(os.getenv('GROQ_API_KEY', '').strip()),
            'cloud_embeddings_configured': bool(os.getenv('GEMINI_API_KEY', '').strip()),
            'cloud_stt_configured': bool(os.getenv('GROQ_API_KEY', '').strip())}
    hybrid = ctx.mode == PrivacyMode.HYBRID
    cloud = ctx.mode == PrivacyMode.CLOUD
    def entry(location, provider): return {'location': location, 'provider': provider}
    matrix = {
        'llm': entry('external' if cloud or (hybrid and ctx.allow_cloud_llm) else 'blocked_pending_consent' if hybrid else 'local', 'Groq' if cloud or hybrid else 'Ollama'),
        'embeddings': entry('external' if cloud else 'local', 'Google Gemini' if cloud else 'MiniLM (CPU)'),
        'reranker': entry('local', 'Disabled in cloud mode' if cloud else 'CrossEncoder (CPU)'),
        'ocr': entry('local', 'Tesseract'),
        'audio_stt': entry('external' if cloud or (hybrid and ctx.allow_cloud_stt) else 'blocked_pending_consent' if hybrid else 'local', 'Groq Whisper' if cloud or hybrid else 'Whisper (CPU)'),
        'storage': entry('local', 'JSON vectors + BM25' if cloud else 'Chroma + BM25'),
    }
    return {'mode':ctx.mode.value,'server_default_mode':config.PRIVACY_MODE,'capabilities':caps,
            'indexed_documents':indexed_backends(user_id),
            'allow_cloud_llm':ctx.allow_cloud_llm,'allow_cloud_stt':ctx.allow_cloud_stt,
            'consent_updated_at':prefs['consent_updated_at'] if prefs else None,
            'execution_map':matrix,
            'external_processing_active':any(v['location']=='external' for v in matrix.values()),
            'audit_log':auth.list_privacy_audit(user_id, 50)}
