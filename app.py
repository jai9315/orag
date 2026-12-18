"""Single-process ORAG application and optional session-authenticated API."""
import hmac
import os
import secrets
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware

import api

BASE_DIR = Path(__file__).resolve().parent
root_app = FastAPI(title="ORAG")
# A random per-process secret invalidates sessions on restart unless explicitly set.
secret = os.getenv("ORAG_SESSION_SECRET") or secrets.token_urlsafe(32)



def credentials():
    value = os.getenv("ORAG_AUTH", "")
    if not value:
        return None
    user, sep, password = value.partition(":")
    if not sep or not user or not password:
        raise RuntimeError("ORAG_AUTH must be in user:password format")
    return user, password


# Validate configuration on startup/import rather than silently disabling auth.
credentials()


def session_token():
    pair = credentials()
    return hmac.digest(secret.encode(), ("\0".join(pair)).encode(), "sha256").hex() if pair else None


@root_app.middleware("http")
async def require_auth(request: Request, call_next):
    path = request.url.path
    if credentials() and path.startswith("/orag-api") and path not in {
        "/orag-api/auth/login", "/orag-api/auth/me", "/orag-api/auth/logout"
    }:
        if not hmac.compare_digest(request.session.get("auth", ""), session_token()):
            return JSONResponse({"detail": "Sign in required"}, status_code=401)
    return await call_next(request)


# Session middleware must wrap the authentication guard.
root_app.add_middleware(SessionMiddleware, secret_key=secret, same_site="strict",
                        https_only=os.getenv("DEPLOY_MODE", "local").lower() == "cloud",
                        max_age=12 * 60 * 60)

class Login(BaseModel):
    username: str
    password: str


@root_app.post("/orag-api/auth/login")
def login(payload: Login, request: Request):
    pair = credentials()
    if pair is None:
        return {"authenticated": True, "auth_required": False}
    if not (hmac.compare_digest(payload.username.encode(), pair[0].encode()) and
            hmac.compare_digest(payload.password.encode(), pair[1].encode())):
        raise HTTPException(401, "Invalid username or password")
    request.session.clear()
    request.session.update({"auth": session_token(), "user": pair[0]})
    return {"authenticated": True, "auth_required": True, "user": pair[0]}


@root_app.get("/orag-api/auth/me")
def me(request: Request):
    pair = credentials()
    authenticated = not pair or hmac.compare_digest(request.session.get("auth", ""), session_token())
    return {"auth_required": bool(pair), "authenticated": authenticated,
            "user": pair[0] if pair and authenticated else None}


@root_app.post("/orag-api/auth/logout")
def logout(request: Request):
    request.session.clear()
    return {"authenticated": False, "auth_required": bool(credentials())}


@root_app.get("/health")
def health():
    return api.health()


@root_app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


root_app.add_api_route("/terms", api.terms, response_class=HTMLResponse, include_in_schema=False)
root_app.add_api_route("/privacy", api.privacy, response_class=HTMLResponse, include_in_schema=False)
root_app.mount("/orag-api", api.app)
root_app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
app = root_app

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "7860")))
