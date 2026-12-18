"""
highlight.py — Source sentence highlighting + numbered answer citations

- highlight_sources(): wraps at most the top-3 highest-overlap sentences per
  chunk in <mark>, and renders each chunk as a frosted evidence card with a
  relative match bar (no confusing negative logits in the visible UI).
- highlight_answer_citations(): preserves Markdown structure line-by-line and
  appends compact numbered markers (`[1]`, `[2]`, ...) at most once per
  bullet item or paragraph.
"""

import re
from collections import Counter


# ── Text utilities ────────────────────────────────────────────────────────────

STOPWORDS = {
    "a","an","the","is","in","it","of","to","and","or","for","on","at","by",
    "be","as","we","he","she","they","this","that","was","are","were","with",
    "has","have","had","not","but","from","its","their","which","who","will",
    "can","may","also","been","than","then","so","if","do","does","did","up",
    "i","you","your","my","our","his","her","these","those","into","about",
    "would","should","could","each","more","all","any","some","no","use",
}

def _content_words(text: str) -> Counter:
    """Extract meaningful words (lowercase, no stopwords, length ≥ 3)."""
    words = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return Counter(w for w in words if len(w) >= 3 and w not in STOPWORDS)


def _split_sentences(text: str) -> list[str]:
    """
    Split text into sentences.
    Handles abbreviations roughly — good enough for highlighting purposes.
    """
    # Split on .  !  ? followed by whitespace and a capital letter
    raw = re.split(r"(?<=[.!?])\s+(?=[A-Z\(\[])", text.strip())
    # Also split on newlines used as sentence separators
    sentences = []
    for seg in raw:
        for line in seg.split("\n"):
            line = line.strip()
            if len(line) > 15:  # skip very short fragments
                sentences.append(line)
    return sentences if sentences else [text]


def _overlap_score(answer_words: Counter, sentence: str) -> float:
    """
    Fraction of a sentence's content words that also appear in the answer.
    Score in [0, 1].  Higher = more likely the answer drew from this sentence.
    """
    sent_words = _content_words(sentence)
    if not sent_words:
        return 0.0
    matched = sum(min(sent_words[w], answer_words[w]) for w in sent_words if w in answer_words)
    return matched / sum(sent_words.values())


# ── HTML escaping ─────────────────────────────────────────────────────────────

def _escape(text: str) -> str:
    return (text
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;"))


def _method_label(method: str) -> str:
    """Map internal retrieval_method to a scannable chip label."""
    m = (method or "").lower()
    if "vector" in m and "bm25" in m:
        return "Hybrid"
    if "bm25" in m:
        return "Keyword"
    if "vector" in m:
        return "Vector"
    return "Hybrid"


def _primary_score(chunk: dict) -> float | None:
    """Best available ranking score for relative match-bar normalization."""
    for key in ("rerank_score", "rrf_score", "score", "bm25_score"):
        val = chunk.get(key)
        if isinstance(val, (int, float)):
            return float(val)
    return None


# ── Main highlighting function ────────────────────────────────────────────────

def highlight_sources(
    answer: str,
    chunks: list[dict],
    threshold: float = 0.50,
) -> list[dict]:
    """
    For each chunk, produce `highlighted_html`:
    - At most the top 3 sentences with overlap score ≥ threshold are wrapped
      in <mark> (Prism Reed ember palette), keeping passages scannable.
    - Each chunk renders as a frosted evidence card with numbered badge,
      filename pill, method chip, and a relative gradient match bar.
      Raw rerank/rrf numbers are kept in a title tooltip + muted caption.

    Args:
        answer:    The LLM-generated answer text
        chunks:    Retrieved chunks from hybrid_search() (already ranked)
        threshold: Overlap score [0–1] above which a sentence may be
                   highlighted. Default 0.50 keeps only strong matches.

    Returns:
        Same chunks list with `highlighted_html` added to each dict.
    """
    answer_words = _content_words(answer)

    # Batch min/max for relative match-bar normalization (30%–100% widths).
    primaries = [_primary_score(c) for c in chunks]
    present = [v for v in primaries if v is not None]
    batch_min = min(present) if present else 0.0
    batch_max = max(present) if present else 1.0
    span = (batch_max - batch_min) if batch_max > batch_min else 1.0

    result = []
    for idx, chunk in enumerate(chunks):
        text = chunk["text"]
        sentences = _split_sentences(text)
        scored = [(_overlap_score(answer_words, s), s) for s in sentences]

        # Top-3 sentence indices at/above threshold, by score descending.
        ranked_idx = sorted(
            (i for i, (sc, _) in enumerate(scored) if sc >= threshold),
            key=lambda i: scored[i][0],
            reverse=True,
        )[:3]
        highlight_set = set(ranked_idx)
        any_highlighted = bool(highlight_set)

        html_parts = []
        for i, (score, sent) in enumerate(scored):
            escaped = _escape(sent)
            if i in highlight_set:
                html_parts.append(
                    f'<mark style="background:rgba(238,108,56,0.20);'
                    f'border-bottom:1px solid rgba(251,146,60,0.60);'
                    f'border-radius:3px;padding:0 2px;color:#f8fafc;" '
                    f'title="overlap score: {score:.2f}">{escaped}</mark>'
                )
            else:
                html_parts.append(escaped)

        body = " ".join(html_parts)

        # ── Relative match bar (honest, scannable) ──────────────────────────
        primary = primaries[idx]
        if primary is None:
            norm = 0.0
        else:
            norm = (primary - batch_min) / span if span else 1.0
            norm = max(0.0, min(1.0, norm))
        bar_width = round(30 + 70 * norm)
        if idx == 0:
            match_label = "Top match"
        elif norm >= 0.66:
            match_label = "Strong"
        elif norm >= 0.33:
            match_label = "Related"
        else:
            match_label = "Match"

        rr_score = chunk.get("rerank_score", None)
        rrf = chunk.get("rrf_score", None)
        score_parts = []
        if rr_score is not None:
            score_parts.append(f"rerank: {rr_score:.3f}")
        if rrf is not None:
            score_parts.append(f"rrf: {rrf:.4f}")
        raw_caption = " &nbsp;·&nbsp; ".join(score_parts) if score_parts else "rrf-ranked"
        tooltip_parts = []
        if rr_score is not None:
            tooltip_parts.append(f"rerank_score: {rr_score:.4f}")
        if rrf is not None:
            tooltip_parts.append(f"rrf_score: {rrf:.6f}")
        tooltip = "; ".join(tooltip_parts) if tooltip_parts else "relative match within this result set"

        source = _escape(chunk.get("source", "unknown"))
        method_label = _method_label(chunk.get("retrieval_method", ""))
        accent = "rgba(251,146,60,0.85)" if any_highlighted else "rgba(139,92,246,0.55)"

        card = (
            f'<div title="{_escape(tooltip)}" style="'
            f'background:rgba(255,255,255,0.035);'
            f'border:1px solid rgba(255,255,255,0.08);'
            f'border-left:3px solid {accent};'
            f'border-radius:12px;padding:10px 12px;margin-bottom:10px;'
            f'font-size:13px;line-height:1.6;color:#cbd5e1;">'
            f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">'
            f'<span style="font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;'
            f'font-size:11px;font-weight:600;color:#f8fafc;'
            f'background:rgba(255,255,255,0.07);border:1px solid rgba(255,255,255,0.10);'
            f'border-radius:6px;padding:1px 6px;">[{idx + 1}]</span>'
            f'<span style="font-size:12px;color:#e2e8f0;'
            f'background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.08);'
            f'border-radius:999px;padding:1px 8px;max-width:100%;overflow:hidden;'
            f'text-overflow:ellipsis;white-space:nowrap;">{source}</span>'
            f'<span style="font-size:10px;letter-spacing:0.06em;text-transform:uppercase;'
            f'color:#a5b4fc;border:1px solid rgba(165,180,252,0.25);'
            f'border-radius:999px;padding:1px 7px;">{method_label}</span>'
            f'<span style="font-size:11px;color:#94a3b8;">{match_label}</span>'
            f'</div>'
            f'<div style="height:4px;border-radius:999px;background:rgba(255,255,255,0.07);'
            f'overflow:hidden;margin-bottom:8px;">'
            f'<div style="width:{bar_width}%;height:100%;border-radius:999px;'
            f'background:linear-gradient(90deg,#8b5cf6,#ec4899,#f97316);"></div>'
            f'</div>'
            f'<div>{body}</div>'
            f'<div style="margin-top:6px;font-size:10px;color:#64748b;">{raw_caption}</div>'
            f'</div>'
        )

        chunk_copy = dict(chunk)
        chunk_copy["highlighted_html"] = card
        result.append(chunk_copy)

    return result


# ── Answer citations (Markdown-preserving, numbered) ──────────────────────────

_HEADING_RE = re.compile(r"^\s*#{1,6}\s")
_BULLET_RE = re.compile(r"^\s*([*\-•]|\d+[.)])\s")
_FENCE_RE = re.compile(r"^\s*```")
_TABLE_RE = re.compile(r"^\s*\|")


def _strip_md_prefix(line: str) -> str:
    """Remove Markdown bullet/heading prefixes for overlap scoring only."""
    s = line.strip()
    s = re.sub(r"^#{1,6}\s+", "", s)
    s = re.sub(r"^([*\-•]|\d+[.)])\s+", "", s)
    return s


def highlight_answer_citations(answer: str, chunks: list[dict]) -> str:
    """
    Annotate the answer with compact numbered markers (`[1]`, `[2]`, ...)
    matching the 1-based index of source cards in the right rail.

    - Preserves exact line breaks, blank lines, bullet/numbered prefixes,
      and headings (block/line-by-line processing — never flattened).
    - Appends at most one marker at the end of each bullet item or
      paragraph block whose best chunk overlap is ≥ 0.40.
    - Headings, code fences, and table rows receive no marker.
    """
    if not answer or not chunks:
        return answer

    chunk_words = [_content_words(c["text"]) for c in chunks]
    if not any(chunk_words):
        return answer

    def best_chunk_index(block_text: str) -> int | None:
        sent_words = _content_words(block_text)
        if not sent_words:
            return None
        total = max(sum(sent_words.values()), 1)
        best_score = 0.0
        best_idx = None
        for i, cw in enumerate(chunk_words):
            if not cw:
                continue
            matched = sum(min(sent_words[w], cw[w]) for w in sent_words if w in cw)
            score = matched / total
            if score > best_score:
                best_score = score
                best_idx = i
        if best_score >= 0.40 and best_idx is not None:
            return best_idx
        return None

    lines = answer.split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # Blank line — preserve exactly.
        if not stripped:
            out.append(line)
            i += 1
            continue

        # Headings / fences / tables — preserve, no citation.
        if _HEADING_RE.match(line) or _FENCE_RE.match(line) or _TABLE_RE.match(line):
            out.append(line)
            i += 1
            continue

        # Bullet / numbered item — single-line block.
        if _BULLET_RE.match(line):
            idx = best_chunk_index(_strip_md_prefix(line))
            out.append(f"{line} `[{idx + 1}]`" if idx is not None else line)
            i += 1
            continue

        # Paragraph block — consecutive plain lines form one block;
        # cite at most once at the end of the block's last line.
        block_lines = [line]
        j = i + 1
        while j < n:
            nxt = lines[j]
            if not nxt.strip():
                break
            if _HEADING_RE.match(nxt) or _BULLET_RE.match(nxt) or _FENCE_RE.match(nxt) or _TABLE_RE.match(nxt):
                break
            block_lines.append(nxt)
            j += 1
        idx = best_chunk_index(" ".join(_strip_md_prefix(b) for b in block_lines))
        if idx is not None:
            block_lines[-1] = f"{block_lines[-1]} `[{idx + 1}]`"
        out.extend(block_lines)
        i = j

    return "\n".join(out)
