"""Shared runtime configuration. Limits are in MiB and characters."""
import os
from pathlib import Path


def _positive(name, default):
    value = int(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


DEPLOY_MODE = os.getenv("DEPLOY_MODE", "local").lower()
DATA_DIR = Path(os.getenv("ORAG_DATA_DIR", "./vectordb"))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "./uploads"))
SESSION_SECRET = os.getenv("SESSION_SECRET") or os.getenv("ORAG_SESSION_SECRET")
MAX_UPLOAD_MB = _positive("MAX_UPLOAD_MB", 25)
AUDIO_MAX_MB = _positive("AUDIO_MAX_MB", 25)
OCR_MAX_PAGES = _positive("OCR_MAX_PAGES", 50)
MAX_HISTORY_MESSAGES = _positive("MAX_HISTORY_MESSAGES", 20)
MAX_HISTORY_CHARS = _positive("MAX_HISTORY_CHARS", 12000)
EMBEDDING_DEVICE = RERANKER_DEVICE = WHISPER_DEVICE = "cpu"
INVESTIGATION_MAX_WORKERS = _positive("INVESTIGATION_MAX_WORKERS", 1)
INVESTIGATION_MAX_PENDING = _positive("INVESTIGATION_MAX_PENDING", 8)

# Server-default privacy mode; authenticated preferences can override it.
PRIVACY_MODE = (os.getenv('PRIVACY_MODE') or os.getenv('ORAG_PRIVACY_MODE') or
                ('CLOUD' if DEPLOY_MODE == 'cloud' else 'PRIVATE')).upper()
if PRIVACY_MODE not in ('PRIVATE', 'HYBRID', 'CLOUD'):
    raise ValueError('Invalid PRIVACY_MODE')
