"""
ui.py — Gradio frontend v4 (NotebookLM-style 3-pane workspace)

- Prism Reed Glass background (100% offline, zero external URLs)
- Left: Sources (upload + filter + manage) · Center: Chat · Right: Inspector
- Conversation memory + numbered evidence cards + retrieval debug
"""

import os
import html
import gradio as gr
import httpx
from pathlib import Path

API_BASE = os.getenv("RAG_API_BASE", "http://localhost:8000")
DEPLOY_MODE = os.getenv("DEPLOY_MODE", "local").lower()

def get_auth():
    value = os.getenv("ORAG_AUTH", "")
    if not value:
        return None
    user, sep, password = value.partition(":")
    if not sep or not user or not password:
        raise ValueError("ORAG_AUTH must be in user:password format")
    return (user, password)

SKELETON = ('<div role="status" aria-live="polite" class="loading-state">'
            'Searching documents and generating an answer'
            '<div class="skeleton"></div><div class="skeleton short"></div></div>')

EVIDENCE_PLACEHOLDER = (
    '<div style="color:#53645b;font-size:13px;padding:8px 2px;">'
    "Relevant passages will appear here after a query.</div>"
)


# ── API helpers ───────────────────────────────────────────────────────────────

def api_health():
    """Compact status pill: ● LLM Online · 1 file · 46 chunks"""
    try:
        r = httpx.get(f"{API_BASE}/health", timeout=5)
        d = r.json()
        online = bool(d.get("ollama_running"))
        dot_color = "#315b49" if online else "#9c4535"
        label = "Online" if online else "Offline"
        chunks = d["vectorstore"]["total_chunks"]
        files = d["vectorstore"]["total_files"]
        file_word = "file" if files == 1 else "files"
        chunk_word = "chunk" if chunks == 1 else "chunks"
        return (
            f'<span style="display:inline-flex;align-items:center;gap:6px;'
            f'font-size:12px;color:#34443d;">'
            f'<span style="color:{dot_color};">●</span> LLM {label}'
            f'<span style="color:#53645b;">·</span> {files} {file_word}'
            f'<span style="color:#53645b;">·</span> {chunks} {chunk_word}'
            f"</span>"
        )
    except Exception as e:
        return (
            f'<span style="font-size:12px;color:#9c4535;">'
            f"● Backend unreachable: {html.escape(str(e))}</span>"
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
        f'<span style="font-size:11px;color:#315b49;'
        f'background:#e5e9df;border:1px solid #bdc9bb;'
        f'border-radius:4px;padding:2px 9px;">{n} {word}</span>'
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
                   else f"**{filename}** indexed: {d['chunks_added']} chunks added.")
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
    yield chat_history, api_history, SKELETON, api_health()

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
                    '<div style="color:#53645b;font-size:13px;padding:8px 2px;">'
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
        return '<div style="color:#53645b;font-size:13px;">Enter a query.</div>'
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
            ("Reranker unavailable in cloud" if DEPLOY_MODE == "cloud" else "Reranked", "reranked_top5", "rerank_score"),
        ]
        cards = []
        for title, key, score_key in stages:
            items = d.get(key, []) or []
            if items:
                rows = []
                for item in items:
                    src = html.escape(str(item.get("source", "unknown")))
                    val = item.get(score_key, 0)
                    try:
                        val_f = float(val)
                    except Exception:
                        val_f = 0.0
                    rows.append(
                        f'<div style="display:flex;justify-content:space-between;gap:8px;'
                        f'padding:4px 0;border-bottom:1px solid #d2d7ce;">'
                        f'<span style="color:#34443d;font-size:12px;overflow:hidden;'
                        f'text-overflow:ellipsis;white-space:nowrap;">{src}</span>'
                        f'<span style="color:#53645b;font-size:11px;'
                        f'font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;">'
                        f"{val_f:.4f}</span></div>"
                    )
                body = "".join(rows)
            else:
                body = '<div style="color:#53645b;font-size:12px;">No results.</div>'
            cards.append(
                f'<div style="background:#f5f4ed;'
                f'border:1px solid #d2d7ce;border-radius:4px;'
                f'padding:10px 12px;margin-bottom:10px;">'
                f'<div style="font-size:11px;letter-spacing:0.06em;'
                f'text-transform:uppercase;color:#315b49;margin-bottom:6px;">{title}</div>'
                f"{body}</div>"
            )
        return (
            f'<div style="font-size:12px;color:#53645b;margin-bottom:10px;">'
            f'Query: <span style="color:#24352d;">{html.escape(str(d.get("query", "")))}</span></div>'
            + "".join(cards)
        )
    except Exception as e:
        return f'<div style="color:#9c4535;font-size:13px;">Error: {html.escape(str(e))}</div>'


# ── UI layout ─────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
.gradio-container { background: #f0efe8 !important; color: #24352d !important; font-family: system-ui, sans-serif !important; }
#top-bar { padding: 14px 20px; border-bottom: 1px solid #c8d0c6; background: #e5e9df; align-items: center; }
.brand-title { font-size: 22px; font-weight: 750; letter-spacing: .04em; }
.brand-sub { font-size: 12px; color: #53645b; }
#workspace-row { gap: 12px; padding: 16px; align-items: stretch; }
.workspace-pane { background: #f8f7f1; border: 1px solid #cbd1c6; border-radius: 4px; padding: 16px; min-width: 250px; }
.pane-header { font-size: 17px; font-weight: 700; }
#status-pill { min-width: 200px; }
button, input, textarea, .block { border-radius: 4px !important; }
button.primary { background: #315b49 !important; color: #f8f7f1 !important; }
#evidence-panel { max-height: 650px; overflow-y: auto; }
.loading-state { padding: 12px 0; color: #34443d; font-size: 13px; }
.skeleton { height: 12px; width: 90%; background: #d5ddd3; margin-top: 12px; border-radius: 2px; }
.skeleton.short { width: 60%; }
footer { display: none !important; }
@media (max-width: 800px) { #workspace-row { display: flex; flex-direction: column; padding: 8px; } .workspace-pane { width: 100% !important; min-width: 0; } }
"""

_initial_names = []

def refresh_sources():
    names = _filenames(_fetch_docs())
    return api_health(), _badge_html(names), gr.update(choices=["All sources"] + names, value="All sources"), gr.update(choices=names, value=None)


with gr.Blocks(
    theme=gr.themes.Base(
        primary_hue=gr.themes.colors.neutral,
        secondary_hue=gr.themes.colors.neutral,
        neutral_hue=gr.themes.colors.neutral,
        font=["system-ui", "sans-serif"],
        font_mono=["monospace"],
    ),
    css=CUSTOM_CSS,
    title="ORAG — Document Intelligence"
) as demo:

    api_history_state = gr.State([])

    # ── Slim top bar ──────────────────────────────────────────────────────────
    with gr.Row(elem_id="top-bar", equal_height=True):
        gr.HTML(
            """
            <div style="display:flex;align-items:center;gap:12px;">
                <div>
                    <div class="brand-title">ORAG</div>
                    <div class="brand-sub">Source-grounded document intelligence</div>
                </div>
            </div>
            """
        )
        with gr.Row(equal_height=True):
            status_html = gr.HTML(value=api_health(), elem_id="status-pill")
            refresh_btn = gr.Button("Refresh", variant="secondary", elem_id="refresh-btn", size="sm")
        refresh_btn.click(fn=api_health, outputs=status_html)

    # ── 3-pane workspace ──────────────────────────────────────────────────────
    with gr.Row(elem_id="workspace-row", equal_height=False):

        # ── Left rail: Sources ────────────────────────────────────────────────
        with gr.Column(scale=23, elem_classes=["workspace-pane"]):
            with gr.Row(equal_height=True):
                gr.HTML('<div class="pane-header" style="margin:0;">Sources</div>')
                count_badge = gr.HTML(value=_badge_html(_initial_names))

            file_input = gr.File(label="Add a source", height=90)
            upload_btn = gr.Button("+ Index source", variant="primary")
            upload_status = gr.Markdown(
                "PDF, DOCX, images and audio. Upload a file to begin."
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
        with gr.Column(scale=49, elem_classes=["workspace-pane"]):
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
                    reranker_check = gr.Checkbox(value=DEPLOY_MODE != "cloud", interactive=DEPLOY_MODE != "cloud", label="Cross-encoder reranker")

        # ── Right rail: Inspector ─────────────────────────────────────────────
        with gr.Column(scale=28, elem_classes=["workspace-pane"]):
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
                        value='<div style="color:#53645b;font-size:13px;">'
                        "Inspect each retrieval stage.</div>"
                    )
                with gr.Tab("System"):
                    gr.Markdown(
                        ("Cloud mode: Gemini embeddings and Groq generation and transcription. "
                         "Cross-encoder reranking is unavailable." if DEPLOY_MODE == "cloud" else
                         "Local mode: Ollama, ChromaDB, Whisper and optional cross-encoder reranking.")
                        + "\n\nSearch combines vector and BM25 results using reciprocal rank fusion. "
                        "Evidence contains passages retrieved for the answer."
                    )

    with gr.Accordion("Terms of Service and Privacy", open=False):
        gr.Markdown("""### Terms of Service
The operator has not published approved terms. The operator must provide terms before offering this service. Upload only material you have permission to process. Answers may be incorrect; verify them.

### Privacy Policy
This is a technical notice, not an operator-approved privacy policy. The operator must publish a complete policy and contact details. Uploaded files and indexes are stored on the server. In cloud mode, document text and questions are sent to Gemini and Groq; audio is sent to Groq. The operator controls retention and access. Do not submit sensitive information without authorization.
""")

    demo.load(fn=refresh_sources, outputs=[status_html, count_badge, source_radio, manage_dropdown])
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
    demo.launch(server_name="0.0.0.0", server_port=7860, show_api=False, auth=get_auth())
