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
from pathlib import Path

DATA_DIR = Path(os.getenv("ORAG_DATA_DIR", "./vectordb"))
ITERATIONS = 300_000
SESSION_TTL = 12 * 3600


def valid_user_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ValueError("Invalid user ID")
    return value


def db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DATA_DIR / "users.db", timeout=30)
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript("""
        CREATE TABLE IF NOT EXISTS users (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, created_at REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions (token_hash TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, expires_at REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE, title TEXT NOT NULL, messages_json TEXT NOT NULL, updated_at REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS conversations_user ON conversations(user_id);
    """)
    con.row_factory = sqlite3.Row
    return con


def secret():
    configured = os.getenv("SESSION_SECRET")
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
