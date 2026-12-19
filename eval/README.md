# ORAG evaluation corpus, version 1.0.0

These four original synthetic documents and their annotations were created specifically for ORAG. All organizations, people, products and numbers are fictional. No third-party text is included.

Documents are split into passages using `ingest.chunk_text` (512 characters with 64-character overlap); a passage may contain part of a section or multiple short sections. Contradiction scoring separately selects the named sections. Source names are exact filenames. Query relevance is annotated at source level; anchors are exact substrings of at least one relevant source, used for inspection. Two questions are deliberately unanswerable from the corpus. Contradiction cases compare the named topic and the two sources, not the whole documents: calibration (numeric), power (factual), date (temporal), and lead (entity) conflict; thermal behavior and sample count agree. The date conflict is a planted inconsistency between two records of the actual start date.

Metrics are defined in `evaluation.py` where implemented; no score is inferred from missing data. Empty denominators produce `null` and are reported with their numerator and denominator, never as zero performance. Latency is wall-clock milliseconds and should not be treated as a hardware-independent benchmark. This synthetic set is small and is not representative of production workloads or a substitute for human review.

## Metric definitions

- Recall@k is the number of distinct relevant source filenames in the first k ranked passages divided by the number of annotated relevant source filenames. Unanswerable questions have no retrieval-recall denominator and are excluded from recall averages.
- Reciprocal rank is `1 / first relevant passage rank` (or 0 if none), averaged over answerable queries only; this is source-level MRR.
- Citation correctness is the number of citations whose passage ID exists in the retrieved set and whose non-empty quote is an exact substring of that passage, divided by all citations. This establishes quote validity, not entailment.
- Unsupported-claim rate is `(scored claims - supported claims) / scored claims`: it means not verified as supported, not necessarily false. Malformed or ungrounded verifier results are excluded and counted separately as unscored. Claim support comes from Phase 2 verification, not similarity.
- Contradiction precision is `TP / (TP + FP)`, recall is `TP / (TP + FN)`, and F1 is `2 TP / (2 TP + FP + FN)` over labeled pairs. A conflict is a positive label. Unscored cases must not be entered as negative predictions.
- Mean latency is the arithmetic mean. p95 is the nearest-rank observation at `ceil(0.95 * n)` after ascending sort. No samples yields `null`.

## Running an evaluation

Open **Retrieval Lab → Evaluation & Benchmarks**, select configurations A–E, choose top-k and the query limit, and optionally enable generation, contradiction scoring, or RAGAS. Run the evaluation and select a saved run to inspect measured metrics, denominators, unavailable stages and its Markdown report. The synchronous request may take time, especially with generation or contradiction scoring enabled. D is unavailable in CLOUD mode, and E requires generation. Optional RAGAS uses local ExactMatch on generated answers when installed; it is not a semantic or grounding judge.

Alternatively, from an authenticated same-origin browser session, use the API:

```js
const response = await fetch('/orag-api/evaluation/run', {
  method: 'POST', credentials: 'same-origin',
  headers: {'Content-Type': 'application/json'},
  body: JSON.stringify({configs: ['A', 'B', 'C', 'D', 'E'], top_k: 5,
    max_queries: 5, include_generation: false, include_contradictions: false,
    use_ragas: false})
});
const run = await response.json();
if (!response.ok) throw new Error(run.detail || 'Evaluation failed');
const runs = await (await fetch('/orag-api/evaluation/results', {credentials:'same-origin'})).json();
const detail = await (await fetch('/orag-api/evaluation/results/' + encodeURIComponent(run.evaluation_id), {credentials:'same-origin'})).json();
```

The API enforces the user's active privacy policy. HYBRID cloud operations need consent; CLOUD embeddings and LLM calls send synthetic corpus text and questions to the configured providers. PRIVATE local models must already be cached. The runner uses temporary Chroma/BM25 storage in local modes and temporary BM25 plus in-memory vectors in CLOUD, cleaned up after the run. Query latency excludes indexing and contradiction scoring. Answer relevance is a model judgment against the reference; claim faithfulness is Phase 2 verification. Neither establishes truth. RAGAS and unavailable stages are reported explicitly. Results are scoped to the authenticated user. Per-process concurrency and locks do not coordinate independent server processes. No benchmark scores are included in this document.
