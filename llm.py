"""
llm.py — LLM via Ollama (local) or Groq (cloud), with conversation memory

Local mode (DEPLOY_MODE=local, default): Ollama /api/chat on localhost.
Cloud mode (DEPLOY_MODE=cloud): Groq OpenAI-compatible chat completions.
History is passed as a messages list in both modes.
"""

import httpx
import json
import os

DEPLOY_MODE   = os.getenv("DEPLOY_MODE", "local").lower()
OLLAMA_BASE   = os.getenv("OLLAMA_BASE", "http://localhost:11434")
DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
GROQ_BASE     = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL    = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_HISTORY   = 6     # Keep last 6 turns (3 Q+A pairs) — safe for 4GB VRAM
MAX_CTX       = 4096  # Context window tokens (local Ollama)

# ── System prompt ─────────────────────────────────────────────────────────────
RAG_SYSTEM_PROMPT = """You are an intelligent offline assistant with memory of this conversation.

Rules:
- Answer using ONLY the provided document context. Do not use prior knowledge.
- You CAN reference previous answers in this conversation to answer follow-ups.
- If the context doesn't contain enough information, say so clearly.
- Be concise and accurate. Mention the source filename when quoting.
- For comparisons or summaries, use clear sections."""

CONTEXT_TEMPLATE = """Relevant document context:

{context}

---
Question: {question}"""


# ── Health helpers ────────────────────────────────────────────────────────────

def check_llm() -> tuple[bool, list[str]]:
    """Unified health check. Local: Ollama tags. Cloud: Groq key configured."""
    if DEPLOY_MODE == "cloud":
        key = os.getenv("GROQ_API_KEY", "").strip()
        if key:
            return True, [GROQ_MODEL]
        print("[LLM] Cloud mode: GROQ_API_KEY not configured")
        return False, []
    try:
        resp = httpx.get(f"{OLLAMA_BASE}/api/tags", timeout=5)
        models = [m["name"] for m in resp.json().get("models", [])]
        return True, models
    except Exception as e:
        print(f"[Ollama] Health check failed: {e}")
        return False, []


def check_ollama() -> tuple[bool, list[str]]:
    """Backward-compatible alias for check_llm (api.py and older callers)."""
    return check_llm()


# ── Context builder ───────────────────────────────────────────────────────────

def build_context(chunks: list[dict], max_chars: int = 3000) -> str:
    parts = []
    total = 0
    for c in chunks:
        entry = f"[Source: {c['source']} | Score: {c.get('rerank_score', c.get('score','?'))}]\n{c['text']}"
        if total + len(entry) > max_chars:
            break
        parts.append(entry)
        total += len(entry)
    return "\n\n---\n\n".join(parts)


# ── Message history utilities ─────────────────────────────────────────────────

def trim_history(history: list[dict], max_turns: int = MAX_HISTORY) -> list[dict]:
    """
    Keep only the last max_turns messages (each turn = 1 user + 1 assistant).
    Always keeps pairs intact so the conversation stays coherent.
    """
    if len(history) <= max_turns:
        return history
    trim = len(history) - max_turns
    trim = trim + (trim % 2)
    return history[trim:]


def _generate_cloud(messages: list[dict], model: str) -> str:
    """Call Groq OpenAI-compatible chat completions. Raises on failure."""
    key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        return "GROQ_API_KEY is not configured. Set it in the environment to use cloud mode."
    resp = httpx.post(
        GROQ_BASE,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 512,
            "top_p": 0.9,
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


# ── Main generation (multi-turn) ──────────────────────────────────────────────

def generate(
    question: str,
    chunks: list[dict],
    history: list[dict] | None = None,
    model: str = DEFAULT_MODEL,
) -> dict:
    """
    Generate an answer given question, retrieved chunks, and conversation history.

    Args:
        question: Current user question
        chunks:   Retrieved chunks from hybrid_search()
        history:  List of {"role": "user"/"assistant", "content": "..."} dicts
                  from previous turns. Pass None or [] for first question.
        model:    Ollama model name (local) or ignored in cloud (GROQ_MODEL used)

    Returns:
        {answer, model, sources, num_sources, updated_history}
    """
    history = history or []

    if DEPLOY_MODE == "cloud":
        model = GROQ_MODEL

    if not chunks:
        answer = (
            "No relevant documents found. Please upload files first, "
            "then ask your question."
        )
        updated = history + [
            {"role": "user",      "content": question},
            {"role": "assistant", "content": answer},
        ]
        return {
            "answer": answer, "model": model,
            "sources": [], "num_sources": 0,
            "updated_history": trim_history(updated),
        }

    context = build_context(chunks)
    user_msg = CONTEXT_TEMPLATE.format(context=context, question=question)

    messages = (
        [{"role": "system", "content": RAG_SYSTEM_PROMPT.replace("offline assistant", "assistant") if DEPLOY_MODE == "cloud" else RAG_SYSTEM_PROMPT}]
        + trim_history(history)
        + [{"role": "user", "content": user_msg}]
    )

    if DEPLOY_MODE == "cloud":
        try:
            answer = _generate_cloud(messages, model)
        except httpx.ConnectError:
            answer = "Cannot connect to Groq. Check your network and GROQ_API_KEY."
        except Exception as e:
            answer = f"LLM error: {str(e)}"
    else:
        try:
            resp = httpx.post(
                f"{OLLAMA_BASE}/api/chat",
                json={
                    "model":    model,
                    "messages": messages,
                    "stream":   False,
                    "options": {
                        "temperature": 0.1,
                        "num_predict": 512,
                        "num_ctx":     MAX_CTX,
                        "top_p":       0.9,
                    },
                },
                timeout=120,
            )
            resp.raise_for_status()
            answer = resp.json()["message"]["content"].strip()

        except httpx.ConnectError:
            answer = (
                "Cannot connect to Ollama.\n"
                f"  Run: ollama run {model}"
            )
        except Exception as e:
            answer = f"LLM error: {str(e)}"

    sources = list({c["source"] for c in chunks})

    updated_history = trim_history(
        history
        + [{"role": "user",      "content": question},
           {"role": "assistant", "content": answer}]
    )

    return {
        "answer":          answer,
        "model":           model,
        "sources":         sources,
        "num_sources":     len(sources),
        "updated_history": updated_history,
    }


# ── Streaming version ─────────────────────────────────────────────────────────

def generate_streaming(
    question: str,
    chunks: list[dict],
    history: list[dict] | None = None,
    model: str = DEFAULT_MODEL,
):
    """
    Streaming generator — yields (token, updated_history) tuples.
    updated_history is None on each token except the final one.
    In cloud mode, falls back to a single non-streaming Groq call.
    """
    history = history or []

    if DEPLOY_MODE == "cloud":
        model = GROQ_MODEL

    if not chunks:
        msg = "No relevant documents found. Please upload files first."
        yield msg, trim_history(
            history + [{"role": "user",      "content": question},
                        {"role": "assistant", "content": msg}]
        )
        return

    if DEPLOY_MODE == "cloud":
        result = generate(question, chunks, history, model)
        yield result["answer"], result["updated_history"]
        return

    context  = build_context(chunks)
    user_msg = CONTEXT_TEMPLATE.format(context=context, question=question)

    messages = (
        [{"role": "system", "content": RAG_SYSTEM_PROMPT.replace("offline assistant", "assistant") if DEPLOY_MODE == "cloud" else RAG_SYSTEM_PROMPT}]
        + trim_history(history)
        + [{"role": "user", "content": user_msg}]
    )

    full_answer = ""
    try:
        with httpx.stream(
            "POST",
            f"{OLLAMA_BASE}/api/chat",
            json={
                "model": model, "messages": messages, "stream": True,
                "options": {"temperature": 0.1, "num_predict": 512, "num_ctx": MAX_CTX},
            },
            timeout=120,
        ) as resp:
            for line in resp.iter_lines():
                if not line:
                    continue
                data  = json.loads(line)
                token = data.get("message", {}).get("content", "")
                if token:
                    full_answer += token
                    yield token, None
                if data.get("done"):
                    break

    except httpx.ConnectError:
        err = f"\n\nOllama not running. Start: ollama run {model}"
        yield err, None
        full_answer += err
    except Exception as e:
        err = f"\n\nError: {e}"
        yield err, None
        full_answer += err

    updated = trim_history(
        history + [{"role": "user",      "content": question},
                   {"role": "assistant", "content": full_answer}]
    )
    yield "", updated
