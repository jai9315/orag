"""Account, session and private conversation persistence, using the stdlib."""
import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from threading import RLock
from weakref import WeakValueDictionary
from config import DATA_DIR, SESSION_SECRET

ITERATIONS = 300_000
SESSION_TTL = 12 * 3600


def valid_user_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ValueError("Invalid user ID")
    return value


_user_locks = WeakValueDictionary()
_user_locks_guard = RLock()


def user_lock(user_id):
    """Shared process-local lock for a user's index writes and policy updates."""
    uid = valid_user_id(user_id)
    with _user_locks_guard:
        return _user_locks.setdefault(uid, RLock())


@contextmanager
def db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DATA_DIR / "users.db", timeout=30)
    try:
        con.execute("PRAGMA foreign_keys=ON")
        con.executescript("""
            CREATE TABLE IF NOT EXISTS users (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, expires_at REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, title TEXT NOT NULL, messages_json TEXT NOT NULL, updated_at REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS conversations_user ON conversations(user_id);
            CREATE TABLE IF NOT EXISTS claim_verifications (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                question TEXT, answer TEXT, result_json TEXT NOT NULL, created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS claim_verifications_scope ON claim_verifications(user_id, conversation_id, created_at);
            CREATE TABLE IF NOT EXISTS contradiction_runs (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                topic TEXT, result_json TEXT NOT NULL, created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS contradiction_runs_scope ON contradiction_runs(user_id, conversation_id, created_at);
            CREATE TABLE IF NOT EXISTS investigations (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
                question TEXT NOT NULL, status TEXT NOT NULL, progress INTEGER NOT NULL,
                stage_label TEXT NOT NULL, sub_questions_json TEXT, report_json TEXT, error TEXT,
                created_at REAL NOT NULL, updated_at REAL NOT NULL, options_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS investigations_scope ON investigations(user_id, conversation_id, created_at);
            CREATE TABLE IF NOT EXISTS evaluation_runs (
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                dataset_version TEXT NOT NULL, status TEXT NOT NULL, config_json TEXT NOT NULL,
                results_json TEXT, report_markdown TEXT, error TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS evaluation_runs_user ON evaluation_runs(user_id,created_at);
            CREATE TABLE IF NOT EXISTS privacy_preferences (
                user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
                mode TEXT NOT NULL CHECK (mode IN ('PRIVATE','HYBRID','CLOUD')),
                allow_cloud_llm INTEGER NOT NULL DEFAULT 0 CHECK (allow_cloud_llm IN (0,1)),
                allow_cloud_stt INTEGER NOT NULL DEFAULT 0 CHECK (allow_cloud_stt IN (0,1)),
                consent_updated_at REAL, updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS privacy_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                conversation_id TEXT REFERENCES conversations(id) ON DELETE CASCADE,
                action TEXT NOT NULL, provider TEXT NOT NULL, mode TEXT NOT NULL,
                allowed INTEGER NOT NULL CHECK (allowed IN (0,1)),
                reason TEXT NOT NULL, created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS privacy_audit_scope ON privacy_audit_log(user_id, created_at);

        """)
        verification_columns = {row[1] for row in con.execute("PRAGMA table_info(claim_verifications)")}
        if "retrieval_trace_json" not in verification_columns:
            con.execute("ALTER TABLE claim_verifications ADD COLUMN retrieval_trace_json TEXT")
        columns = {row[1] for row in con.execute("PRAGMA table_info(investigations)")}
        if "options_json" not in columns:
            con.execute("ALTER TABLE investigations ADD COLUMN options_json TEXT NOT NULL DEFAULT '{}' ")
        con.row_factory = sqlite3.Row
        with con:
            yield con
    finally:
        con.close()


def secret():
    configured = SESSION_SECRET
    if configured:
        return configured.encode()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / ".session_secret"
    # Atomic creation prevents workers from generating different secrets.
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        pass
    else:
        with os.fdopen(fd, "w") as f:
            f.write(secrets.token_hex(32))
    for _ in range(100):
        value = path.read_text().strip()
        if value:
            return value.encode()
        time.sleep(.01)
    raise RuntimeError("Session secret is not available")


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), ITERATIONS)
    return f"{ITERATIONS}${salt}${digest.hex()}"


def check_password(password, encoded):
    try:
        rounds, salt, expected = encoded.split("$")
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), int(rounds)).hex()
        return hmac.compare_digest(digest, expected)
    except (ValueError, TypeError):
        return False


def register(name, email, password):
    name, email = name.strip(), email.strip().lower()
    if not name or len(name) > 200 or len(email) > 254 or not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
        raise ValueError("Enter a name and a valid email address")
    if len(password) < 8 or len(password) > 1024:
        raise ValueError("Password must be between 8 and 1024 characters")
    user = {"id": secrets.token_hex(16), "name": name, "email": email}
    try:
        with db() as con:
            con.execute("INSERT INTO users VALUES (?, ?, ?, ?, ?)", (user["id"], name, email, hash_password(password), time.time()))
    except sqlite3.IntegrityError:
        raise ValueError("Email already registered") from None
    return user


def authenticate(email, password):
    with db() as con:
        row = con.execute("SELECT * FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
    if not row or not check_password(password, row["password_hash"]):
        return None
    return {k: row[k] for k in ("id", "name", "email")}


def new_session(user_id):
    valid_user_id(user_id)
    nonce = secrets.token_urlsafe(32)
    payload = base64.urlsafe_b64encode(json.dumps({"uid": user_id, "exp": int(time.time()) + SESSION_TTL, "nonce": nonce}, separators=(",", ":")).encode()).decode().rstrip("=")
    sig = hmac.new(secret(), payload.encode(), hashlib.sha256).hexdigest()
    token = payload + "." + sig
    with db() as con:
        con.execute("DELETE FROM sessions WHERE expires_at < ?", (time.time(),))
        con.execute("INSERT INTO sessions VALUES (?, ?, ?)", (hashlib.sha256(token.encode()).hexdigest(), user_id, time.time() + SESSION_TTL))
    return token


def user_for_session(token):
    try:
        payload, sig = token.split(".")
        if not hmac.compare_digest(sig, hmac.new(secret(), payload.encode(), hashlib.sha256).hexdigest()):
            return None
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        uid = valid_user_id(data["uid"])
        if data["exp"] < time.time():
            return None
        with db() as con:
            row = con.execute("SELECT users.id, users.name, users.email FROM users JOIN sessions ON users.id=sessions.user_id WHERE users.id=? AND sessions.token_hash=? AND sessions.expires_at>?", (uid, hashlib.sha256(token.encode()).hexdigest(), time.time())).fetchone()
        return dict(row) if row else None
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def revoke(token):
    if token:
        with db() as con:
            con.execute("DELETE FROM sessions WHERE token_hash=?", (hashlib.sha256(token.encode()).hexdigest(),))


def conversations(user_id):
    with db() as con:
        rows = con.execute("SELECT id,title,messages_json,updated_at FROM conversations WHERE user_id=? ORDER BY updated_at DESC", (valid_user_id(user_id),)).fetchall()
        return [{"id": r["id"], "title": r["title"], "messages": json.loads(r["messages_json"]), "updated_at": r["updated_at"]} for r in rows]


def create_conversation(user_id, title, messages):
    cid = secrets.token_hex(16)
    with db() as con:
        con.execute("INSERT INTO conversations VALUES (?,?,?,?,?)", (cid, valid_user_id(user_id), title, json.dumps(messages), time.time()))
    return cid


def update_conversation(user_id, cid, title, messages):
    with db() as con:
        return con.execute("UPDATE conversations SET title=?, messages_json=?, updated_at=? WHERE id=? AND user_id=?", (title, json.dumps(messages), time.time(), cid, valid_user_id(user_id))).rowcount > 0


def delete_conversation(user_id, cid):
    with db() as con:
        return con.execute("DELETE FROM conversations WHERE id=? AND user_id=?", (cid, valid_user_id(user_id))).rowcount > 0


def conversation_exists(user_id, cid):
    if not isinstance(cid, str) or not re.fullmatch(r"[0-9a-f]{32}", cid):
        return False
    with db() as con:
        return con.execute("SELECT 1 FROM conversations WHERE id=? AND user_id=?", (cid, valid_user_id(user_id))).fetchone() is not None


def conversation_titles(user_id):
    with db() as con:
        return {r["id"]: r["title"] for r in con.execute("SELECT id,title FROM conversations WHERE user_id=?", (valid_user_id(user_id),))}


def save_verification(user_id, conversation_id, question, answer, result, retrieval_trace=None):
    run_id = secrets.token_hex(16)
    created_at = time.time()
    with db() as con:
        # Ownership check and insert share a transaction and cannot attach a foreign conversation.
        cursor = con.execute("""INSERT INTO claim_verifications
            (id, user_id, conversation_id, question, answer, result_json, created_at, retrieval_trace_json)
            SELECT ?, user_id, id, ?, ?, ?, ?, ? FROM conversations WHERE id=? AND user_id=?""",
            (run_id, question, answer, json.dumps(result), created_at, json.dumps(retrieval_trace) if retrieval_trace is not None else None, conversation_id, valid_user_id(user_id)))
        if cursor.rowcount != 1:
            raise ValueError("Conversation not found")
    return {"id": run_id, "conversation_id": conversation_id, "question": question,
            "answer": answer, "created_at": created_at, "trace_available": retrieval_trace is not None, **result}


def list_verifications(user_id, conversation_id):
    with db() as con:
        rows = con.execute("""SELECT id, conversation_id, question, answer, result_json, created_at, retrieval_trace_json
                              FROM claim_verifications WHERE user_id=? AND conversation_id=?
                              ORDER BY created_at DESC, id DESC""", (valid_user_id(user_id), conversation_id)).fetchall()
    return [{"id": row["id"], "conversation_id": row["conversation_id"], "question": row["question"],
             "answer": row["answer"], "created_at": row["created_at"], "trace_available": row["retrieval_trace_json"] is not None, **json.loads(row["result_json"])} for row in rows]


def save_contradiction_run(user_id, conversation_id, topic, result):
    run_id, created_at = secrets.token_hex(16), time.time()
    with db() as con:
        cursor = con.execute("""INSERT INTO contradiction_runs
            (id, user_id, conversation_id, topic, result_json, created_at)
            SELECT ?, user_id, id, ?, ?, ? FROM conversations WHERE id=? AND user_id=?""",
            (run_id, topic, json.dumps(result), created_at, conversation_id, valid_user_id(user_id)))
        if cursor.rowcount != 1:
            raise ValueError("Conversation not found")
    return {"run_id": run_id, "conversation_id": conversation_id, "topic": topic,
            **result, "created_at": created_at}


def list_contradiction_runs(user_id, conversation_id):
    with db() as con:
        rows = con.execute("""SELECT id, conversation_id, topic, result_json, created_at
            FROM contradiction_runs WHERE user_id=? AND conversation_id=? ORDER BY created_at DESC, id DESC""",
            (valid_user_id(user_id), conversation_id)).fetchall()
    return [{"run_id": r["id"], "conversation_id": r["conversation_id"], "topic": r["topic"],
             **json.loads(r["result_json"]), "created_at": r["created_at"]} for r in rows]


def create_investigation(user_id, conversation_id, question, options):
    jid, now = secrets.token_hex(16), time.time()
    with db() as con:
        cur = con.execute("""INSERT INTO investigations
            (id,user_id,conversation_id,question,status,progress,stage_label,created_at,updated_at,options_json)
            SELECT ?,user_id,id,?,'queued',0,'Queued',?,?,? FROM conversations WHERE id=? AND user_id=?""",
            (jid,question,now,now,json.dumps(options),conversation_id,valid_user_id(user_id)))
        if cur.rowcount != 1:
            raise ValueError('Conversation not found')
    return {'investigation_id':jid,'status':'queued','progress':0,'created_at':now}


def _investigation_row(row):
    return {'investigation_id':row['id'], 'conversation_id':row['conversation_id'], 'question':row['question'],
            'status':row['status'], 'progress':row['progress'], 'stage_label':row['stage_label'],
            'sub_questions':json.loads(row['sub_questions_json']) if row['sub_questions_json'] else [],
            'report':json.loads(row['report_json']) if row['report_json'] else None, 'error':row['error'],
            'created_at':row['created_at'], 'updated_at':row['updated_at']}


def get_investigation(user_id, investigation_id):
    with db() as con:
        row = con.execute('SELECT * FROM investigations WHERE id=? AND user_id=?', (investigation_id,valid_user_id(user_id))).fetchone()
        return _investigation_row(row) if row else None


def list_investigations(user_id, conversation_id):
    with db() as con:
        rows = con.execute('SELECT * FROM investigations WHERE user_id=? AND conversation_id=? ORDER BY created_at DESC,id DESC',
                           (valid_user_id(user_id),conversation_id)).fetchall()
        return [_investigation_row(row) for row in rows]


def get_investigation_worker(investigation_id):
    with db() as con:
        row = con.execute('SELECT * FROM investigations WHERE id=?', (investigation_id,)).fetchone()
        return dict(row) if row else None


def update_investigation(investigation_id, *, status, progress, stage_label, sub_questions=None, report=None, error=None):
    with db() as con:
        cur = con.execute("""UPDATE investigations SET status=?, progress=?, stage_label=?,
            sub_questions_json=COALESCE(?,sub_questions_json), report_json=COALESCE(?,report_json),
            error=?, updated_at=? WHERE id=? AND status IN ('queued','running')""",
            (status,progress,stage_label,json.dumps(sub_questions) if sub_questions is not None else None,
             json.dumps(report) if report is not None else None,error,time.time(),investigation_id))
        return cur.rowcount == 1


def interrupt_investigations():
    with db() as con:
        return con.execute("""UPDATE investigations SET status='interrupted', stage_label='Interrupted',
            error='Investigation interrupted by server restart.', updated_at=?
            WHERE status IN ('queued','running')""", (time.time(),)).rowcount


def get_verification(user_id, verification_id):
    with db() as con:
        row=con.execute('SELECT * FROM claim_verifications WHERE user_id=? AND id=?', (valid_user_id(user_id),verification_id)).fetchone()
    if not row: return None
    return {'id':row['id'], 'conversation_id':row['conversation_id'], 'question':row['question'],
            'answer':row['answer'], 'created_at':row['created_at'], **json.loads(row['result_json']),
            'retrieval_trace':json.loads(row['retrieval_trace_json']) if row['retrieval_trace_json'] else None}


def get_user_privacy_preferences(user_id):
    with db() as con:
        row = con.execute('SELECT mode,allow_cloud_llm,allow_cloud_stt,consent_updated_at,updated_at FROM privacy_preferences WHERE user_id=?', (valid_user_id(user_id),)).fetchone()
        return dict(row) if row else None


def update_user_privacy_preferences(user_id, mode, allow_cloud_llm=False, allow_cloud_stt=False):
    """Update preferences after a conservative compatibility check.

    Serializes with API index writes within this process only.
    """
    import privacy
    uid = valid_user_id(user_id)
    mode = privacy.PrivacyMode(mode)
    if type(allow_cloud_llm) is not bool or type(allow_cloud_stt) is not bool:
        raise ValueError('Consent values must be booleans')
    with user_lock(uid):
        privacy.ensure_mode_compatible(uid, mode)
        now = time.time()
        with db() as con:
            old = con.execute('SELECT mode,allow_cloud_llm,allow_cloud_stt FROM privacy_preferences WHERE user_id=?', (uid,)).fetchone()
            con.execute('''INSERT INTO privacy_preferences(user_id,mode,allow_cloud_llm,allow_cloud_stt,consent_updated_at,updated_at)
                           VALUES(?,?,?,?,?,?) ON CONFLICT(user_id) DO UPDATE SET mode=excluded.mode,
                           allow_cloud_llm=excluded.allow_cloud_llm,allow_cloud_stt=excluded.allow_cloud_stt,
                           consent_updated_at=excluded.consent_updated_at,updated_at=excluded.updated_at''',
                        (uid, mode.value, int(allow_cloud_llm), int(allow_cloud_stt), now, now))
            con.execute("INSERT INTO privacy_audit_log(user_id,conversation_id,action,provider,mode,allowed,reason,created_at) VALUES (?,NULL,'preferences','System',?,1,'preferences_updated',?)", (uid, mode.value, now))
            for capability, allowed in (('llm', allow_cloud_llm), ('stt', allow_cloud_stt)):
                prior = bool(old['allow_cloud_' + capability]) if old else False
                if prior != allowed:
                    con.execute("INSERT INTO privacy_audit_log(user_id,conversation_id,action,provider,mode,allowed,reason,created_at) VALUES (?,NULL,?,'Groq',?,?,?,?)", (uid, 'consent_' + capability, mode.value, int(allowed), 'consent_granted' if allowed else 'consent_revoked', now))
        return get_user_privacy_preferences(uid)


def record_privacy_audit(user_id, conversation_id, action, provider, mode, allowed, reason):
    """Record allowlisted metadata only; arbitrary request content is rejected."""
    import privacy
    uid = valid_user_id(user_id)
    if action not in {'llm', 'stt', 'embeddings', 'ollama'} or provider not in {'Groq', 'Gemini', 'Ollama'}:
        raise ValueError('Invalid audit action/provider')
    if reason not in {'allowed', 'consent_required', 'policy_blocked', 'redirect_blocked'} or type(allowed) is not bool:
        raise ValueError('Invalid audit decision')
    mode = privacy.PrivacyMode(mode).value
    with db() as con:
        if conversation_id is not None and not con.execute('SELECT 1 FROM conversations WHERE id=? AND user_id=?', (conversation_id,uid)).fetchone():
            raise ValueError('Invalid conversation')
        con.execute('INSERT INTO privacy_audit_log(user_id,conversation_id,action,provider,mode,allowed,reason,created_at) VALUES (?,?,?,?,?,?,?,?)',
                    (uid, conversation_id, action, provider, mode, int(allowed), reason, time.time()))


def list_privacy_audit(user_id, limit=50):
    if not isinstance(limit, int) or not 1 <= limit <= 200:
        raise ValueError('Invalid audit limit')
    with db() as con:
        rows = con.execute('SELECT conversation_id,action,provider,mode,allowed,reason,created_at FROM privacy_audit_log WHERE user_id=? ORDER BY id DESC LIMIT ?', (valid_user_id(user_id),limit)).fetchall()
        return [dict(row) for row in rows]


def create_evaluation_run(user_id, dataset_version, config):
    uid=valid_user_id(user_id); run_id=secrets.token_hex(16); now=time.time()
    with db() as con:
        con.execute("INSERT INTO evaluation_runs(id,user_id,dataset_version,status,config_json,created_at,updated_at) VALUES (?,?,?,'running',?,?,?)", (run_id,uid,dataset_version,json.dumps(config),now,now))
    return get_evaluation_run(uid,run_id)


def update_evaluation_run(user_id, run_id, status, results=None, report_markdown=None, error=None):
    if status not in ('completed','failed','interrupted'): raise ValueError('Invalid evaluation status')
    with db() as con:
        return con.execute("UPDATE evaluation_runs SET status=?,results_json=?,report_markdown=?,error=?,updated_at=? WHERE user_id=? AND id=? AND status='running'", (status,json.dumps(results) if results is not None else None,report_markdown,error,time.time(),valid_user_id(user_id),run_id)).rowcount == 1


def _evaluation_row(row):
    return {'evaluation_id':row['id'],'dataset_version':row['dataset_version'],'status':row['status'],
            'config':json.loads(row['config_json']),'results':json.loads(row['results_json']) if row['results_json'] else None,
            'report_markdown':row['report_markdown'],'error':row['error'],'created_at':row['created_at'],'updated_at':row['updated_at']}


def get_evaluation_run(user_id, run_id):
    with db() as con:
        row=con.execute('SELECT * FROM evaluation_runs WHERE user_id=? AND id=?',(valid_user_id(user_id),run_id)).fetchone()
        return _evaluation_row(row) if row else None


def list_evaluation_runs(user_id, limit=50):
    with db() as con:
        rows=con.execute('SELECT * FROM evaluation_runs WHERE user_id=? ORDER BY created_at DESC, id DESC LIMIT ?', (valid_user_id(user_id),min(max(1,limit),100))).fetchall()
        return [_evaluation_row(r) for r in rows]


def interrupt_evaluations():
    with db() as con:
        return con.execute("UPDATE evaluation_runs SET status='interrupted',error='Evaluation interrupted by server restart.',updated_at=? WHERE status IN ('queued','running')",(time.time(),)).rowcount
