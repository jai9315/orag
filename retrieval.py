"""
retrieval.py — Hybrid search pipeline

Stage 1: Parallel retrieval
  ├── Vector search (ChromaDB + MiniLM) — semantic similarity
  └── BM25 search (keyword index)        — exact term matching

Stage 2: Reciprocal Rank Fusion (RRF)
  Merges both ranked lists into a single unified ranking.
  Formula: score = Σ 1/(k + rank_i), k=60 (standard constant)
  Works without score normalization — just needs ranks.

Stage 3: Cross-encoder reranker (optional, ~80MB model)
  Takes top-N RRF results and re-scores each (query, chunk) pair
  using a fine-tuned relevance model. Much more accurate than
  bi-encoder embeddings for final selection.
  Model: cross-encoder/ms-marco-MiniLM-L-6-v2
"""

from __future__ import annotations
import privacy
import hashlib
import math
import os
from contextlib import contextmanager
from contextvars import ContextVar
import vectorstore
import bm25_index

from config import DEPLOY_MODE, RERANKER_DEVICE

# ── Reranker (loaded lazily) ─────────────────────────────────────────────────
_reranker = None

def _get_reranker():
    global _reranker
    if _reranker is None:
        # Set before importing HF libraries; keep offline for the process.
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        from sentence_transformers import CrossEncoder
        print("[Reranker] Loading cross-encoder/ms-marco-MiniLM-L-6-v2 (~80MB)...")
        _reranker = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device=RERANKER_DEVICE,       # CPU — keep VRAM for LLM
            max_length=512,
            local_files_only=True,
        )
        print("[Reranker] Ready.")
    return _reranker


# ── RRF Fusion ───────────────────────────────────────────────────────────────

def reciprocal_rank_fusion(
    vector_hits: list[dict],
    bm25_hits: list[dict],
    k: int = 60,
) -> list[dict]:
    """
    Merge two ranked lists via Reciprocal Rank Fusion.

    Each hit gets score = 1/(k + rank) from each list it appears in.
    Hits in both lists get both contributions — they naturally rank higher.
    k=60 is the standard value from the original RRF paper (Cormack 2009).

    Uses (source, md5(full chunk text)) as deduplication key — avoids
    collisions between distinct chunks that share an identical header.
    """
    scores: dict[str, float] = {}
    registry: dict[str, dict] = {}  # key → full chunk dict

    def key(hit: dict) -> str:
        if hit.get("passage_id"):
            return hit["passage_id"]
        digest = hashlib.md5(hit["text"].encode("utf-8")).hexdigest()
        return f"{hit['source']}::{digest}"

    for rank, hit in enumerate(vector_hits):
        k_ = key(hit)
        scores[k_] = scores.get(k_, 0.0) + 1.0 / (k + rank + 1)
        if k_ not in registry:
            registry[k_] = {**hit, "from_vector": True, "from_bm25": False}
        else:
            registry[k_]["from_vector"] = True

    for rank, hit in enumerate(bm25_hits):
        k_ = key(hit)
        scores[k_] = scores.get(k_, 0.0) + 1.0 / (k + rank + 1)
        if k_ not in registry:
            registry[k_] = {**hit, "from_vector": False, "from_bm25": True}
        else:
            registry[k_]["from_bm25"] = True
            registry[k_]["bm25_score"] = hit.get("bm25_score")

    # Sort by RRF score
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    results = []
    for k_, rrf_score in ranked:
        hit = registry[k_].copy()
        hit["rrf_score"] = round(rrf_score, 6)
        # Carry forward original scores where available
        if "score" not in hit:
            hit["score"] = round(rrf_score, 4)
        results.append(hit)

    return results


# ── Cross-encoder reranker ────────────────────────────────────────────────────

def rerank(query: str, hits: list[dict], top_n: int = 5) -> list[dict]:
    """
    Re-score (query, chunk) pairs with a cross-encoder.
    Much more accurate than bi-encoder + BM25 for final top-k selection.

    Input:  RRF-merged hits (can be 10-20)
    Output: top_n hits re-sorted by cross-encoder relevance score.
            Falls back to RRF order (top_n) if the reranker fails to load/run.
            In cloud mode the local CrossEncoder is skipped entirely.
    """
    if not hits:
        return hits

    if privacy.effective_mode(DEPLOY_MODE) == privacy.PrivacyMode.CLOUD:
        return hits[:top_n]

    try:
        reranker = _get_reranker()
        pairs = [(query, hit["text"]) for hit in hits]
        scores = reranker.predict(pairs, show_progress_bar=False)
    except privacy.PrivacyError:
        raise
    except Exception as e:
        print(f"[Reranker] Warning: reranking failed ({e}) — falling back to RRF order")
        return hits[:top_n]

    for hit, score in zip(hits, scores):
        hit["rerank_score"] = round(float(score), 4)

    reranked = sorted(hits, key=lambda x: x["rerank_score"], reverse=True)
    return reranked[:top_n]


# ── Main entry point ──────────────────────────────────────────────────────────

_capture = ContextVar('retrieval_trace_capture', default=None)


@contextmanager
def capture_trace():
    """Capture the exact execution in this request without global/thread leakage."""
    result = {}
    token = _capture.set(result)
    try:
        yield result
    finally:
        _capture.reset(token)


def _key(hit):
    if hit.get('passage_id'):
        return hit['passage_id']
    return f"{hit['source']}::{hashlib.md5(hit['text'].encode('utf-8')).hexdigest()}"


def _status(status, reason):
    return {'status': status, 'reason': reason}


def _run_pipeline(query, n_results, source_filter, use_reranker, vector_k, bm25_k, user_id, conversation_id, collect):
    vector = vectorstore.query(query_text=query, n_results=vector_k, source_filter=source_filter,
                               user_id=user_id, conversation_id=conversation_id)
    bm25 = bm25_index.get_bm25(user_id, conversation_id).query(query_text=query, n_results=bm25_k, source_filter=source_filter)
    fused = reciprocal_rank_fusion(vector, bm25)
    ranked = []
    if not fused:
        final=[]; rerank_status=_status('no_results','No fused candidates to rerank.')
    elif privacy.effective_mode(DEPLOY_MODE) == privacy.PrivacyMode.CLOUD:
        final=fused[:n_results]; rerank_status=_status('skipped_cloud_mode','Local reranker is unavailable in cloud mode.')
    elif not use_reranker:
        final=fused[:n_results]; rerank_status=_status('disabled_by_user','Reranking was disabled.')
    else:
        candidates = [dict(h) for h in fused[:n_results * 2]]
        for hit in candidates: hit.pop('rerank_score', None)
        try:
            output = rerank(query, candidates, top_n=len(candidates))
            expected = {_key(h) for h in candidates}
            if len(output) != len(candidates) or {_key(h) for h in output} != expected or any(not isinstance(h.get('rerank_score'), (int, float)) or not math.isfinite(h['rerank_score']) for h in output):
                raise ValueError('Reranker did not score all candidates')
            ranked = output
            final = ranked[:n_results]
            rerank_status=_status('executed','Reranker scored the candidate window.')
        except privacy.PrivacyError:
            raise
        except Exception:
            final=fused[:n_results]
            rerank_status=_status('fallback_on_error','Reranker failed or returned incomplete scores; using RRF order.')
    for hit in final:
        hit['retrieval_method']='+'.join(m for m, flag in [('vector','from_vector'),('bm25','from_bm25')] if hit.get(flag)) or 'unknown'
    if not collect:
        return final, None
    try:
        stats=vectorstore.get_stats(user_id=user_id,conversation_id=conversation_id)
        all_docs=stats.get('files', [])
        searched=[d['filename'] for d in all_docs if source_filter is None or d.get('filename')==source_filter]
        total_files=stats.get('total_files'); total_chunks=stats.get('total_chunks')
    except privacy.PrivacyError:
        raise
    except Exception:
        searched=[]; total_files=None; total_chunks=None
    terms=bm25_index.tokenize(query)
    entries={}
    full_text={}
    for stage, hits, score_key in [('vector',vector,'score'),('bm25',bm25,'bm25_score'),('rrf',fused,'rrf_score'),('rerank',ranked,'rerank_score')]:
        for rank,hit in enumerate(hits,1):
            key=_key(hit)
            if key not in entries:
                entries[key]={'passage_id':key,'source':hit.get('source'), 'chunk_index':hit.get('chunk_index'),
                    'page_number':hit.get('page_number'), 'snippet':hit.get('text','')[:350],
                    **{f'{x}_{v}':None for x in ('vector','bm25','rrf','rerank') for v in ('rank','score')}}
            row=entries[key]
            full_text.setdefault(key, hit.get('text',''))
            row[f'{stage}_rank']=rank
            row[f'{stage}_score']=hit.get(score_key)
    chosen={_key(h) for h in final}
    for key,row in entries.items():
        row['selected']=key in chosen
        for left,right in [('vector','rrf'),('bm25','rrf'),('rrf','rerank')]:
            l,r=row[f'{left}_rank'],row[f'{right}_rank']
            row[f'{left}_to_{right}_delta']=l-r if l is not None and r is not None else None
        matched=[t for t in dict.fromkeys(terms) if t in bm25_index.tokenize(full_text[key])]
        row['matched_bm25_terms']=matched
        why=[]
        if row['vector_rank'] is not None: why.append('Retrieved by semantic vector search.')
        if row['bm25_rank'] is not None: why.append('Retrieved by BM25'+(f"; matched terms: {', '.join(matched)}." if matched else '.'))
        if row['vector_rank'] is not None and row['bm25_rank'] is not None: why.append('RRF combined evidence from both retrievers.')
        delta=row['rrf_to_rerank_delta']
        if delta is not None: why.append(f"Reranker {'promoted' if delta>0 else 'demoted' if delta<0 else 'kept'} the candidate by {abs(delta)} rank(s).")
        why.append('Selected within the final cutoff.' if row['selected'] else 'Not selected within the final cutoff.')
        row['selection_explanation']=why
    ordered=sorted(entries.values(),key=lambda x:(not x['selected'], x['rerank_rank'] or x['rrf_rank'] or 10**9, x['passage_id']))
    trace={'query':query,'query_interpretation':{'raw_query':query,'normalized_query':' '.join(terms),'bm25_terms':terms,
           'source_filter':source_filter,'n_results':n_results,'use_reranker':use_reranker,'deploy_mode':DEPLOY_MODE,
           'searched_documents':searched,'total_indexed_documents':total_files,'total_indexed_chunks':total_chunks},
           'stages_executed':{'vector':_status('executed' if vector else 'no_results','Vector retrieval ran.' if vector else 'Vector retrieval returned no results.'),
            'bm25':_status('executed' if bm25 else 'no_results','BM25 retrieval ran.' if bm25 else 'BM25 retrieval returned no results.'),
            'rrf':_status('executed' if fused else 'no_results','RRF fusion ran.' if fused else 'No retrieval candidates to fuse.'), 'rerank':rerank_status},
           'passage_traces':ordered,
           'vector_top5':[{'source':h['source'],'score':h.get('score')} for h in vector[:n_results]],
           'bm25_top5':[{'source':h['source'],'bm25_score':h.get('bm25_score')} for h in bm25[:n_results]],
           'rrf_top5':[{'source':h['source'],'rrf_score':h.get('rrf_score')} for h in fused[:n_results]],
           'reranked_top5':[{'source':h['source'],'rerank_score':h.get('rerank_score')} for h in ranked[:n_results]]}
    return final,trace


def hybrid_search(query: str, n_results: int = 5, source_filter: str | None = None,
                  use_reranker: bool = True, vector_k: int = 10, bm25_k: int = 10,
                  *, user_id: str, conversation_id: str) -> list[dict]:
    captured=_capture.get()
    final,trace=_run_pipeline(query,n_results,source_filter,use_reranker,vector_k,bm25_k,user_id,conversation_id,captured is not None)
    if captured is not None: captured['trace']=trace
    return final


def trace_hybrid_search(query: str, n_results: int = 5, source_filter: str | None = None,
                        use_reranker: bool = True, vector_k: int = 10, bm25_k: int = 10,
                        *, user_id: str, conversation_id: str) -> tuple[list[dict], dict]:
    return _run_pipeline(query,n_results,source_filter,use_reranker,vector_k,bm25_k,user_id,conversation_id,True)


def search_debug(query: str, n: int = 5, use_reranker: bool = True, source_filter: str | None = None,
                 *, user_id: str, conversation_id: str) -> dict:
    return trace_hybrid_search(query,n_results=n,source_filter=source_filter,use_reranker=use_reranker,
                               user_id=user_id,conversation_id=conversation_id)[1]
