"""
ui.py — Gradio frontend v4 (NotebookLM-style 3-pane workspace)

- Prism Reed Glass background (100% offline, zero external URLs)
- Left: Sources (upload + filter + manage) · Center: Chat · Right: Inspector
- Conversation memory + numbered evidence cards + retrieval debug
"""

import os
import gradio as gr
import httpx
from pathlib import Path

API_BASE = os.getenv("RAG_API_BASE", "http://localhost:8000")

EVIDENCE_PLACEHOLDER = (
    '<div style="color:#475569;font-size:13px;padding:8px 2px;">'
    "Relevant passages will appear here after a query.</div>"
)


# ── API helpers ───────────────────────────────────────────────────────────────

def api_health():
    """Compact status pill: ● LLM Online · 1 file · 46 chunks"""
    try:
        r = httpx.get(f"{API_BASE}/health", timeout=5)
        d = r.json()
        online = bool(d.get("ollama_running"))
        dot_color = "#4ade80" if online else "#f87171"
        label = "Online" if online else "Offline"
        chunks = d["vectorstore"]["total_chunks"]
        files = d["vectorstore"]["total_files"]
        file_word = "file" if files == 1 else "files"
        chunk_word = "chunk" if chunks == 1 else "chunks"
        return (
            f'<span style="display:inline-flex;align-items:center;gap:6px;'
            f'font-size:12px;color:#cbd5e1;">'
            f'<span style="color:{dot_color};">●</span> LLM {label}'
            f'<span style="color:#475569;">·</span> {files} {file_word}'
            f'<span style="color:#475569;">·</span> {chunks} {chunk_word}'
            f"</span>"
        )
    except Exception as e:
        return (
            f'<span style="font-size:12px;color:#f87171;">'
            f"● Backend unreachable — {e}</span>"
        )


def _fetch_docs() -> list[dict]:
    try:
        r = httpx.get(f"{API_BASE}/documents", timeout=5)
        docs = r.json()
        return docs if isinstance(docs, list) else []
    except Exception:
        return []


def _filenames(docs: list[dict]) -> list[str]:
    return [d["filename"] for d in docs if d.get("filename")]


def _badge_html(filenames: list[str]) -> str:
    n = len(filenames)
    word = "source" if n == 1 else "sources"
    return (
        f'<span style="font-size:11px;color:#a5b4fc;'
        f'background:rgba(139,92,246,0.14);border:1px solid rgba(165,180,252,0.22);'
        f'border-radius:999px;padding:2px 9px;">{n} {word}</span>'
    )


def upload_file(file_obj, current_filter: str = "All sources"):
    if file_obj is None:
        docs = _fetch_docs()
        names = _filenames(docs)
        return (
            "No file selected.",
            gr.update(choices=["All sources"] + names),
            gr.update(choices=names),
            _badge_html(names),
        )
    filepath = file_obj if isinstance(file_obj, str) else file_obj.name
    filename = Path(filepath).name
    try:
        with open(filepath, "rb") as f:
            r = httpx.post(f"{API_BASE}/upload",
                           files={"file": (filename, f)}, timeout=300)
        if r.status_code == 200:
            d = r.json()
            msg = (f"**{filename}** is already indexed."
                   if d["status"] == "already_indexed"
                   else f"**{filename}** indexed — {d['chunks_added']} chunks added.")
        else:
            msg = f"Error: {r.json().get('detail', r.text)}"
    except Exception as e:
        msg = f"Error: {e}"
    docs = _fetch_docs()
    names = _filenames(docs)
    radio_choices = ["All sources"] + names
    value = current_filter if current_filter in radio_choices else "All sources"
    return (
        msg,
        gr.update(choices=radio_choices, value=value),
        gr.update(choices=names),
        _badge_html(names),
    )


def delete_doc(filename, current_filter: str = "All sources"):
    if not filename or not str(filename).strip():
        docs = _fetch_docs()
        names = _filenames(docs)
        return (
            "Select a file to remove.",
            gr.update(choices=["All sources"] + names),
            gr.update(choices=names),
            _badge_html(names),
        )
    target = str(filename).strip()
    try:
        r = httpx.delete(f"{API_BASE}/documents/{target}", timeout=10)
        if r.status_code == 200:
            msg = f"Removed `{target}`."
        else:
            msg = f"Error: {r.json().get('detail', 'Not found')}"
    except Exception as e:
        msg = f"Error: {e}"
    docs = _fetch_docs()
    names = _filenames(docs)
    radio_choices = ["All sources"] + names
    value = current_filter if current_filter in radio_choices else "All sources"
    return (
        msg,
        gr.update(choices=radio_choices, value=value),
        gr.update(choices=names),
        _badge_html(names),
    )


# ── Chat handler ──────────────────────────────────────────────────────────────

def chat(
    user_message: str,
    chat_history: list,
    api_history: list,
    n_results: int,
    source_filter: str,
    use_reranker: bool,
):
    if not user_message or not user_message.strip():
        yield chat_history, api_history, EVIDENCE_PLACEHOLDER, api_health()
        return

    selected = (source_filter or "").strip()
    source = None if (not selected or selected == "All sources") else selected
    chat_history = chat_history + [[user_message, None]]
    yield chat_history, api_history, EVIDENCE_PLACEHOLDER, api_health()

    try:
        r = httpx.post(
            f"{API_BASE}/query",
            json={
                "question":      user_message,
                "n_results":     int(n_results),
                "source_filter": source,
                "use_reranker":  use_reranker,
                "history":       api_history,
            },
            timeout=180,
        )

        if r.status_code == 200:
            d = r.json()
            answer = d["annotated_answer"] or d["answer"]
            chunks = d.get("retrieved_chunks", [])
            new_hist = d["updated_history"]

            chat_history[-1][1] = answer

            if chunks:
                evidence_html = "\n".join(
                    c.get("highlighted_html", f"<div>{c.get('text', '')[:300]}</div>")
                    for c in chunks
                )
            else:
                evidence_html = (
                    '<div style="color:#475569;font-size:13px;padding:8px 2px;">'
                    "No passages retrieved for this query.</div>"
                )

            yield chat_history, new_hist, evidence_html, api_health()

        else:
            err = r.json().get("detail", r.text)
            chat_history[-1][1] = f"Error: {err}"
            yield chat_history, api_history, EVIDENCE_PLACEHOLDER, api_health()

    except Exception as e:
        chat_history[-1][1] = f"Connection error: {e}"
        yield chat_history, api_history, EVIDENCE_PLACEHOLDER, api_health()


def clear_chat():
    return [], [], EVIDENCE_PLACEHOLDER, api_health()


def debug_search(question, n_results):
    if not question or not question.strip():
        return '<div style="color:#64748b;font-size:13px;">Enter a query.</div>'
    try:
        r = httpx.post(
            f"{API_BASE}/debug/search",
            json={"question": question, "n_results": int(n_results)},
            timeout=30,
        )
        d = r.json()
        stages = [
            ("Vector", "vector_top5", "score"),
            ("BM25", "bm25_top5", "bm25_score"),
            ("RRF Fusion", "rrf_top5", "rrf_score"),
            ("Reranked", "reranked_top5", "rerank_score"),
        ]
        cards = []
        for title, key, score_key in stages:
            items = d.get(key, []) or []
            if items:
                rows = []
                for item in items:
                    src = item.get("source", "unknown")
                    val = item.get(score_key, 0)
                    try:
                        val_f = float(val)
                    except Exception:
                        val_f = 0.0
                    rows.append(
                        f'<div style="display:flex;justify-content:space-between;gap:8px;'
                        f'padding:4px 0;border-bottom:1px solid rgba(255,255,255,0.05);">'
                        f'<span style="color:#cbd5e1;font-size:12px;overflow:hidden;'
                        f'text-overflow:ellipsis;white-space:nowrap;">{src}</span>'
                        f'<span style="color:#94a3b8;font-size:11px;'
                        f'font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;">'
                        f"{val_f:.4f}</span></div>"
                    )
                body = "".join(rows)
            else:
                body = '<div style="color:#475569;font-size:12px;">No results.</div>'
            cards.append(
                f'<div style="background:rgba(255,255,255,0.035);'
                f'border:1px solid rgba(255,255,255,0.08);border-radius:12px;'
                f'padding:10px 12px;margin-bottom:10px;">'
                f'<div style="font-size:11px;letter-spacing:0.06em;'
                f'text-transform:uppercase;color:#a5b4fc;margin-bottom:6px;">{title}</div>'
                f"{body}</div>"
            )
        return (
            f'<div style="font-size:12px;color:#94a3b8;margin-bottom:10px;">'
            f'Query: <span style="color:#e2e8f0;">{d.get("query", "")}</span></div>'
            + "".join(cards)
        )
    except Exception as e:
        return f'<div style="color:#f87171;font-size:13px;">Error: {e}</div>'


# ── UI layout ─────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
*, *::before, *::after { box-sizing: border-box; }

/* ── Prism Reed Glass ambient surface ─────────────────────────────────────── */
body,
.gradio-container,
.gradio-container > .main,
.gradio-container > .main > .wrap,
.contain {
    background-color: #07070c !important;
    background-image:
        radial-gradient(ellipse 55% 50% at 8% 15%, rgba(92, 146, 212, 0.34), transparent 70%),
        radial-gradient(ellipse 40% 45% at 22% 85%, rgba(164, 174, 214, 0.16), transparent 68%),
        radial-gradient(ellipse 50% 42% at 52% 18%, rgba(102, 24, 238, 0.38), transparent 68%),
        radial-gradient(ellipse 36% 36% at 50% 52%, rgba(217, 45, 224, 0.24), transparent 68%),
        radial-gradient(ellipse 45% 55% at 94% 48%, rgba(232, 82, 42, 0.32), transparent 68%),
        radial-gradient(ellipse 120% 100% at 50% 50%, transparent 55%, rgba(7, 7, 12, 0.55) 100%) !important;
    color: #cbd5e1 !important;
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif !important;
}

.gradio-container {
    max-width: 1560px !important;
    padding: 0 20px 12px !important;
}

/* Fluted / reeded glass ridges (stationary architectural glass) */
.gradio-container::before {
    content: "" !important;
    position: fixed !important;
    inset: 0 !important;
    pointer-events: none !important;
    z-index: 0 !important;
    background: repeating-linear-gradient(90deg, rgba(255,255,255,0.035) 0px, rgba(255,255,255,0.09) 1px, rgba(0,0,0,0.28) 2px, rgba(0,0,0,0.10) 14px, rgba(255,255,255,0.04) 27px, rgba(255,255,255,0.01) 28px) !important;
    opacity: 0.72 !important;
    -webkit-mask-image: linear-gradient(90deg, black 0%, transparent 22%, transparent 78%, black 100%) !important;
    mask-image: linear-gradient(90deg, black 0%, transparent 22%, transparent 78%, black 100%) !important;
}

/* Analog film grain overlay */
.gradio-container::after {
    content: "" !important;
    position: fixed !important;
    inset: 0 !important;
    pointer-events: none !important;
    z-index: 0 !important;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='240' height='240'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.82' numOctaves='3' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E") !important;
    opacity: 0.065 !important;
    mix-blend-mode: overlay !important;
}

/* Slow ambient shift — ridges stay fixed; disabled for reduced motion */
@media (prefers-reduced-motion: no-preference) {
    .gradio-container {
        animation: prism-drift 90s ease-in-out infinite alternate !important;
    }
    @keyframes prism-drift {
        from { background-position: 0% 0%, 0% 0%, 0% 0%, 0% 0%, 0% 0%, 0% 0%; }
        to { background-position: 2% 1%, -1% -1%, 1% 1%, -1% 0%, 1% -1%, 0% 0%; }
    }
}

/* ── Frosted glass panes ──────────────────────────────────────────────────── */
.glass-pane {
    position: relative !important;
    z-index: 1 !important;
    background: rgba(10, 11, 18, 0.74) !important;
    -webkit-backdrop-filter: blur(26px) saturate(135%) !important;
    backdrop-filter: blur(26px) saturate(135%) !important;
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 16px !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.07), 0 16px 40px rgba(0,0,0,0.45) !important;
    padding: 16px !important;
}

/* ── Top bar ──────────────────────────────────────────────────────────────── */
#top-bar {
    position: relative !important;
    z-index: 1 !important;
    background: rgba(10, 11, 18, 0.74) !important;
    -webkit-backdrop-filter: blur(26px) saturate(135%) !important;
    backdrop-filter: blur(26px) saturate(135%) !important;
    border: 1px solid rgba(255, 255, 255, 0.09) !important;
    border-radius: 14px !important;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.07), 0 16px 40px rgba(0,0,0,0.45) !important;
    padding: 10px 16px !important;
    margin: 14px 0 12px !important;
    min-height: 56px !important;
    align-items: center !important;
}
#top-bar .brand-title {
    font-size: 16px !important;
    font-weight: 650 !important;
    letter-spacing: -0.01em !important;
    color: #f8fafc !important;
    line-height: 1.2 !important;
}
#top-bar .brand-sub {
    font-size: 11px !important;
    color: #64748b !important;
    line-height: 1.3 !important;
}
#status-pill {
    display: inline-flex !important;
    align-items: center !important;
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.09) !important;
    border-radius: 999px !important;
    padding: 5px 12px !important;
    white-space: nowrap !important;
}
#refresh-btn {
    min-width: 34px !important;
    width: 34px !important;
    height: 34px !important;
    padding: 0 !important;
    border-radius: 10px !important;
    font-size: 16px !important;
    line-height: 1 !important;
}

/* ── 3-pane grid ──────────────────────────────────────────────────────────── */
#workspace-row {
    position: relative !important;
    z-index: 1 !important;
    height: calc(100vh - 96px) !important;
    min-height: 620px !important;
    align-items: stretch !important;
    gap: 12px !important;
}
#workspace-row > div {
    min-height: 0 !important;
    overflow-y: auto !important;
    scrollbar-width: thin !important;
    scrollbar-color: rgba(255,255,255,0.14) transparent !important;
}
#workspace-row > div::-webkit-scrollbar { width: 5px !important; height: 5px !important; }
#workspace-row > div::-webkit-scrollbar-track { background: transparent !important; }
#workspace-row > div::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.14) !important; border-radius: 999px !important; }

/* ── Pane headers ─────────────────────────────────────────────────────────── */
.pane-header {
    font-size: 13px !important;
    font-weight: 650 !important;
    letter-spacing: 0.02em !important;
    color: #f1f5f9 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    margin-bottom: 12px !important;
}

/* ── Chatbot: flat assistant prose, tinted user pill, no avatars ─────────── */
.chatbot-wrap {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.chatbot-wrap .wrap {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}
.chatbot-wrap .avatar-container,
.chatbot-wrap .avatar {
    display: none !important;
}
.chatbot-wrap .message.bot > div {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #e2e8f0 !important;
    border-radius: 0 !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
    padding: 4px 2px !important;
}
.chatbot-wrap .message.user {
    justify-content: flex-end !important;
}
.chatbot-wrap .message.user > div {
    background: rgba(124, 58, 237, 0.22) !important;
    border: 1px solid rgba(196, 181, 253, 0.25) !important;
    color: #ede9fe !important;
    border-radius: 16px !important;
    font-size: 13px !important;
    line-height: 1.55 !important;
    padding: 8px 14px !important;
    max-width: 82% !important;
}
.chatbot-wrap .message.bot .prose,
.chatbot-wrap .message.bot .gr-markdown {
    color: #e2e8f0 !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
}
.chatbot-wrap .message.bot .prose h1,
.chatbot-wrap .message.bot .prose h2,
.chatbot-wrap .message.bot .prose h3,
.chatbot-wrap .message.bot .prose h4 {
    color: #f8fafc !important;
    margin-top: 18px !important;
    margin-bottom: 8px !important;
    letter-spacing: -0.01em !important;
}
.chatbot-wrap .message.bot .prose h2 { font-size: 16px !important; font-weight: 650 !important; }
.chatbot-wrap .message.bot .prose h3 { font-size: 14px !important; font-weight: 600 !important; }
.chatbot-wrap .message.bot .prose ul,
.chatbot-wrap .message.bot .prose ol {
    margin: 8px 0 8px 20px !important;
    padding: 0 !important;
}
.chatbot-wrap .message.bot .prose li { margin: 4px 0 !important; }
.chatbot-wrap .message.bot .prose strong { color: #f8fafc !important; font-weight: 650 !important; }
.chatbot-wrap .message.bot .prose code {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    color: #c4b5fd !important;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
    font-size: 12px !important;
    border-radius: 5px !important;
    padding: 1px 5px !important;
}
.chatbot-wrap .message.bot .prose pre {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 10px !important;
    padding: 12px !important;
}
.chatbot-wrap .message.bot .prose table {
    border-collapse: collapse !important;
    width: 100% !important;
    font-size: 13px !important;
    margin: 10px 0 !important;
}
.chatbot-wrap .message.bot .prose th {
    color: #94a3b8 !important;
    border-bottom: 1px solid rgba(255,255,255,0.12) !important;
    padding: 6px 10px !important;
    text-align: left !important;
    font-size: 11px !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}
.chatbot-wrap .message.bot .prose td {
    color: #cbd5e1 !important;
    border-bottom: 1px solid rgba(255,255,255,0.06) !important;
    padding: 6px 10px !important;
}
.chatbot-wrap .message.bot .prose p { margin: 6px 0 !important; }

/* ── Starter chips ────────────────────────────────────────────────────────── */
.chip-row button {
    border-radius: 999px !important;
    font-size: 12px !important;
    padding: 6px 12px !important;
    min-height: 30px !important;
}

/* ── Floating pill composer ───────────────────────────────────────────────── */
#composer-pill {
    background: rgba(255,255,255,0.045) !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 20px !important;
    padding: 8px !important;
    align-items: center !important;
    gap: 8px !important;
}
#composer-pill textarea {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    font-size: 14px !important;
}
#composer-pill textarea:focus { box-shadow: none !important; }
#send-btn {
    background: linear-gradient(135deg, #7c3aed 0%, #d946ef 55%, #f97316 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 14px !important;
    font-weight: 650 !important;
    font-size: 13px !important;
    min-width: 76px !important;
}
#send-btn:hover { filter: brightness(1.12) !important; }
#clear-btn {
    background: transparent !important;
    color: #94a3b8 !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 14px !important;
    font-size: 13px !important;
    min-width: 64px !important;
}
#clear-btn:hover { color: #e2e8f0 !important; border-color: rgba(255,255,255,0.22) !important; }

/* ── Evidence scroll ──────────────────────────────────────────────────────── */
#evidence-panel {
    max-height: 615px !important;
    overflow-y: auto !important;
    scrollbar-width: thin !important;
    scrollbar-color: rgba(255,255,255,0.14) transparent !important;
    padding-right: 4px !important;
}
#evidence-panel::-webkit-scrollbar { width: 5px !important; }
#evidence-panel::-webkit-scrollbar-track { background: transparent !important; }
#evidence-panel::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.14) !important; border-radius: 999px !important; }

/* ── Inputs / buttons / labels ────────────────────────────────────────────── */
input[type="text"], input[type="number"], textarea, select {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif !important;
    font-size: 13px !important;
}
input[type="text"]:focus, textarea:focus, select:focus {
    border-color: rgba(167,139,250,0.55) !important;
    outline: none !important;
    box-shadow: 0 0 0 3px rgba(139,92,246,0.18) !important;
}
::placeholder { color: #475569 !important; }
button.primary {
    background: linear-gradient(135deg, #7c3aed 0%, #d946ef 55%, #f97316 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 650 !important;
    font-size: 13px !important;
}
button.primary:hover { filter: brightness(1.12) !important; }
button.secondary {
    background: rgba(255,255,255,0.04) !important;
    color: #cbd5e1 !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 10px !important;
    font-size: 13px !important;
}
button.secondary:hover { border-color: rgba(255,255,255,0.22) !important; color: #f1f5f9 !important; }
button.stop {
    background: rgba(127,29,29,0.22) !important;
    color: #fca5a5 !important;
    border: 1px solid rgba(248,113,113,0.30) !important;
    border-radius: 10px !important;
    font-size: 13px !important;
}
button.stop:hover { border-color: rgba(248,113,113,0.55) !important; }
.gr-slider input[type="range"] { accent-color: #8b5cf6 !important; }
input[type="checkbox"] { accent-color: #8b5cf6 !important; }
label span, .gr-form label {
    font-size: 11px !important;
    font-weight: 550 !important;
    letter-spacing: 0.04em !important;
    color: #94a3b8 !important;
}

/* ── Accordions / tabs ────────────────────────────────────────────────────── */
details {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 12px !important;
}
.tabs > .tab-nav {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 999px !important;
    padding: 4px !important;
    gap: 4px !important;
}
.tabs > .tab-nav > button {
    background: transparent !important;
    border: none !important;
    border-radius: 999px !important;
    color: #94a3b8 !important;
    font-size: 12px !important;
    font-weight: 550 !important;
    padding: 6px 14px !important;
}
.tabs > .tab-nav > button.selected {
    background: rgba(255,255,255,0.09) !important;
    color: #f8fafc !important;
}
.tabitem { padding: 12px 0 0 !important; background: transparent !important; }

/* ── Markdown / misc ──────────────────────────────────────────────────────── */
.prose, .gr-markdown, .gr-markdown p {
    color: #94a3b8 !important;
    font-size: 13px !important;
    line-height: 1.6 !important;
}
.gr-markdown code {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    color: #c4b5fd !important;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
    font-size: 12px !important;
    border-radius: 4px !important;
    padding: 1px 5px !important;
}
.file-preview {
    background: rgba(255,255,255,0.03) !important;
    border: 1px dashed rgba(255,255,255,0.14) !important;
    border-radius: 12px !important;
    color: #64748b !important;
}
hr { border-color: rgba(255,255,255,0.08) !important; margin: 14px 0 !important; }
::-webkit-scrollbar { width: 5px !important; height: 5px !important; }
::-webkit-scrollbar-track { background: transparent !important; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.14) !important; border-radius: 999px !important; }

/* ── Gradio footer ────────────────────────────────────────────────────────── */
footer { opacity: 0.35 !important; font-size: 11px !important; }
"""

_initial_docs = _fetch_docs()
_initial_names = _filenames(_initial_docs)

with gr.Blocks(
    theme=gr.themes.Base(
        primary_hue=gr.themes.colors.neutral,
        secondary_hue=gr.themes.colors.neutral,
        neutral_hue=gr.themes.colors.neutral,
        font=["system-ui", "sans-serif"],
        font_mono=["monospace"],
    ),
    css=CUSTOM_CSS,
    title="RAG — Document Intelligence"
) as demo:

    api_history_state = gr.State([])

    # ── Slim top bar ──────────────────────────────────────────────────────────
    with gr.Row(elem_id="top-bar", equal_height=True):
        gr.HTML(
            """
            <div style="display:flex;align-items:center;gap:12px;">
                <svg width="26" height="26" viewBox="0 0 26 26" fill="none" aria-hidden="true">
                    <rect x="2" y="2" width="6" height="22" rx="3" fill="#8b5cf6"/>
                    <rect x="10" y="2" width="6" height="22" rx="3" fill="#ec4899"/>
                    <rect x="18" y="2" width="6" height="22" rx="3" fill="#f97316"/>
                </svg>
                <div>
                    <div class="brand-title">Document Intelligence</div>
                    <div class="brand-sub">Source-grounded local assistant</div>
                </div>
            </div>
            """
        )
        with gr.Row(equal_height=True, scale=1):
            status_html = gr.HTML(value=api_health(), elem_id="status-pill")
            refresh_btn = gr.Button("↻", variant="secondary", elem_id="refresh-btn", size="sm")
        refresh_btn.click(fn=api_health, outputs=status_html)

    # ── 3-pane workspace ──────────────────────────────────────────────────────
    with gr.Row(elem_id="workspace-row", equal_height=False):

        # ── Left rail: Sources ────────────────────────────────────────────────
        with gr.Column(scale=23, elem_classes=["glass-pane"]):
            with gr.Row(equal_height=True):
                gr.HTML('<div class="pane-header" style="margin:0;">Sources</div>')
                count_badge = gr.HTML(value=_badge_html(_initial_names))

            file_input = gr.File(label="Add a source", height=90)
            upload_btn = gr.Button("+ Index source", variant="primary")
            upload_status = gr.Markdown(
                "PDF · DOCX · Images · Audio — indexed locally."
            )

            source_radio = gr.Radio(
                choices=["All sources"] + _initial_names,
                value="All sources",
                label="Filter by source",
            )

            with gr.Accordion("Manage / delete", open=False):
                manage_dropdown = gr.Dropdown(
                    choices=_initial_names,
                    label="Indexed file",
                )
                remove_btn = gr.Button("Remove", variant="stop")
                delete_status = gr.Markdown("")

        # ── Center pane: Chat ─────────────────────────────────────────────────
        with gr.Column(scale=49, elem_classes=["glass-pane"]):
            chatbot = gr.Chatbot(
                label="",
                height=540,
                bubble_full_width=False,
                show_copy_button=True,
                elem_classes=["chatbot-wrap"],
            )

            with gr.Row(elem_classes=["chip-row"]):
                chip1 = gr.Button("Summarize this document", variant="secondary", size="sm")
                chip2 = gr.Button("Explain the key results", variant="secondary", size="sm")
                chip3 = gr.Button("List limitations or next steps", variant="secondary", size="sm")

            with gr.Row(elem_id="composer-pill", equal_height=True):
                msg_box = gr.Textbox(
                    placeholder="Ask anything about your sources...",
                    show_label=False,
                    scale=5,
                    lines=1,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1, elem_id="send-btn")
                clear_btn = gr.Button("Clear", variant="secondary", scale=1, elem_id="clear-btn")

            with gr.Accordion("Search settings", open=False):
                with gr.Row():
                    n_results = gr.Slider(1, 10, value=5, step=1, label="Top chunks")
                    reranker_check = gr.Checkbox(value=True, label="Cross-encoder reranker")

        # ── Right rail: Inspector ─────────────────────────────────────────────
        with gr.Column(scale=28, elem_classes=["glass-pane"]):
            with gr.Tabs():
                with gr.Tab("Evidence"):
                    evidence_html = gr.HTML(
                        value=EVIDENCE_PLACEHOLDER,
                        elem_id="evidence-panel",
                    )
                with gr.Tab("Debug"):
                    dbg_q = gr.Textbox(label="Query", placeholder="Enter a question")
                    dbg_run = gr.Button("Run", variant="primary")
                    dbg_out = gr.HTML(
                        value='<div style="color:#475569;font-size:13px;">'
                        "Inspect each retrieval stage.</div>"
                    )
                with gr.Tab("System"):
                    gr.Markdown(
                        """
**Models (all local)**

- **LLM:** Ollama `llama3.2:3b` via `/api/chat` (conversation memory, last 6 messages)
- **Embeddings:** `all-MiniLM-L6-v2` (CPU) → ChromaDB cosine search
- **Keyword:** Hand-rolled BM25 (JSON persistence) for exact-term matching
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU, optional)
- **Audio:** Whisper `base` (offline STT, needs `ffmpeg`)
- **OCR:** Tesseract (scanned PDFs + images)

**Retrieval:** Vector + BM25 → Reciprocal Rank Fusion (k=60) → cross-encoder rerank.
Answers are grounded in retrieved chunks only, with numbered `[n]` citations
matching the Evidence cards.
                        """
                    )

    # ── Event wiring ──────────────────────────────────────────────────────────
    send_inputs = [msg_box, chatbot, api_history_state, n_results, source_radio, reranker_check]
    send_outputs = [chatbot, api_history_state, evidence_html, status_html]

    send_btn.click(fn=chat, inputs=send_inputs, outputs=send_outputs).then(
        fn=lambda: "", outputs=msg_box
    )
    msg_box.submit(fn=chat, inputs=send_inputs, outputs=send_outputs).then(
        fn=lambda: "", outputs=msg_box
    )
    clear_btn.click(
        fn=clear_chat,
        outputs=[chatbot, api_history_state, evidence_html, status_html],
    )

    chip1.click(fn=lambda: "Summarize this document", outputs=msg_box)
    chip2.click(fn=lambda: "Explain the key results", outputs=msg_box)
    chip3.click(fn=lambda: "List limitations or next steps", outputs=msg_box)

    upload_btn.click(
        fn=upload_file,
        inputs=[file_input, source_radio],
        outputs=[upload_status, source_radio, manage_dropdown, count_badge],
    )
    remove_btn.click(
        fn=delete_doc,
        inputs=[manage_dropdown, source_radio],
        outputs=[delete_status, source_radio, manage_dropdown, count_badge],
    )

    dbg_run.click(fn=debug_search, inputs=[dbg_q, n_results], outputs=dbg_out)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, show_api=False)
