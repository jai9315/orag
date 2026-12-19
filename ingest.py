"""
ingest.py — Multimodal file ingestion pipeline
Handles: PDF, DOCX, Images (OCR), Audio (Whisper STT)
"""

import os
import privacy

import fitz                          # PyMuPDF
import docx
import pytesseract
from PIL import Image
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import DEPLOY_MODE, WHISPER_DEVICE, OCR_MAX_PAGES

# ── Whisper model (loaded once, reused; local mode only) ─────────────────────
# "base" = good balance of speed/accuracy on 4GB VRAM
# Switch to "tiny" if RAM is tight during multi-file ingestion
_whisper_model = None

def _get_whisper():
    global _whisper_model
    if _whisper_model is None:
        import whisper  # lazy: cloud mode must run without PyTorch/whisper
        print("[Whisper] Loading cached model (base)...")
        cache_root = Path(os.getenv("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "whisper"
        model_path = cache_root / "base.pt"
        if not model_path.is_file():
            raise RuntimeError("Whisper base model is not cached; install it before offline use")
        _whisper_model = whisper.load_model(str(model_path), device=WHISPER_DEVICE)
    return _whisper_model


# ── Per-format extractors ────────────────────────────────────────────────────

def extract_pdf_pages(filepath: str) -> list[tuple[int, str]]:
    """Extract pages independently to preserve real PDF page numbers."""
    parts = []
    ocr_pages = 0
    with fitz.open(filepath) as doc:
        for page_num, page in enumerate(doc, 1):
            text = page.get_text("text").strip()
            if len(text) <= 50:
                ocr_pages += 1
                if ocr_pages > OCR_MAX_PAGES:
                    raise ValueError("PDF exceeds the OCR page limit")
                pix = page.get_pixmap(dpi=200)
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                win_tess = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
                if os.name == "nt" and os.path.exists(win_tess):
                    pytesseract.pytesseract.tesseract_cmd = win_tess
                try:
                    text = pytesseract.image_to_string(img).strip()
                except pytesseract.TesseractNotFoundError:
                    text = ""
            if text:
                parts.append((page_num, text))
    return parts


def extract_pdf(filepath: str) -> str:
    return "\n\n".join(text for _, text in extract_pdf_pages(filepath))


def extract_docx(filepath: str) -> str:
    """Extract text from DOCX including tables."""
    document = docx.Document(filepath)
    parts = []

    for para in document.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())

    for table in document.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)

    return "\n".join(parts)


def extract_image(filepath: str) -> str:
    """OCR an image file."""
    img = Image.open(filepath).convert("RGB")
    # Upscale small images for better OCR
    w, h = img.size
    if w < 1000:
        img = img.resize((w * 2, h * 2), Image.LANCZOS)
    text = pytesseract.image_to_string(img, config="--oem 3 --psm 6")
    return text.strip()


def extract_audio(filepath: str) -> str:
    """Transcribe audio. Local: Whisper offline. Cloud: Groq Whisper API."""
    if privacy.effective_mode(DEPLOY_MODE) in (privacy.PrivacyMode.HYBRID, privacy.PrivacyMode.CLOUD):
        import httpx

        privacy.authorize("https://api.groq.com/openai/v1/audio/transcriptions", "stt")
        key = os.getenv("GROQ_API_KEY", "").strip()
        if not key:
            raise RuntimeError("GROQ_API_KEY is not configured. Set it to use cloud mode.")
        with open(filepath, "rb") as f:
            resp = privacy.guarded_request(
                "POST", "https://api.groq.com/openai/v1/audio/transcriptions", capability="stt",
                headers={"Authorization": f"Bearer {key}"},
                files={"file": (Path(filepath).name, f)},
                data={"model": "whisper-large-v3-turbo"},
                timeout=300,
            )
        resp.raise_for_status()
        return resp.json()["text"].strip()
    model = _get_whisper()
    result = model.transcribe(filepath, fp16=False)   # fp16=False → safer on mixed hardware
    return result["text"].strip()


# ── Format router ────────────────────────────────────────────────────────────

SUPPORTED_FORMATS = {
    ".pdf":  extract_pdf,
    ".docx": extract_docx,
    ".png":  extract_image,
    ".jpg":  extract_image,
    ".jpeg": extract_image,
    ".bmp":  extract_image,
    ".tiff": extract_image,
    ".tif":  extract_image,
    ".mp3":  extract_audio,
    ".mp4":  extract_audio,
    ".wav":  extract_audio,
    ".m4a":  extract_audio,
    ".ogg":  extract_audio,
}


def extract_text(filepath: str) -> str:
    """Route file to the correct extractor based on extension."""
    ext = Path(filepath).suffix.lower()
    extractor = SUPPORTED_FORMATS.get(ext)

    if extractor is None:
        raise ValueError(f"Unsupported file type: {ext}")

    print(f"[Ingest] Extracting from {Path(filepath).name} ({ext})")
    return extractor(filepath)


# ── Chunker ──────────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 512, chunk_overlap: int = 64) -> list[str]:
    """
    Split text into overlapping chunks for better retrieval.
    chunk_size=512 characters (≈ ~100–130 tokens) — good for semantic search.
    chunk_overlap=64 characters prevents context loss at boundaries.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


# ── Main pipeline entry ──────────────────────────────────────────────────────

def process_file(filepath: str) -> dict:
    """
    Full pipeline: file → text → chunks.
    Returns a dict with metadata + chunks ready for vector storage.
    """
    filename = Path(filepath).name
    ext = Path(filepath).suffix.lower()

    pages = extract_pdf_pages(filepath) if ext == ".pdf" else [(None, extract_text(filepath))]
    raw_text = "\n\n".join(text for _, text in pages)
    if not raw_text.strip():
        raise ValueError("No text could be extracted")
    chunks = []
    for page_number, text in pages:
        for text_chunk in chunk_text(text):
            index = len(chunks)
            chunks.append({"passage_id": f"{filename}::{index}", "source": filename,
                           "chunk_index": index, "page_number": page_number, "text": text_chunk})

    print(f"[Ingest] {filename} → {len(raw_text)} chars → {len(chunks)} chunks")

    return {
        "filename": filename,
        "filepath": filepath,
        "file_type": ext.lstrip("."),
        "raw_text": raw_text,
        "chunks": chunks,
        "num_chunks": len(chunks),
    }


def normalize_passages(chunks, filename):
    """Accept legacy string chunks and the page-aware ingestion contract."""
    result = []
    for i, chunk in enumerate(chunks):
        item = chunk if isinstance(chunk, dict) else {"text": chunk}
        index = item.get("chunk_index", i)
        result.append({"passage_id": item.get("passage_id") or f"{filename}::{index}",
                       "source": filename, "chunk_index": index,
                       "page_number": item.get("page_number"), "text": item["text"]})
    return result
