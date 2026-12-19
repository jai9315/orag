# ORAG 2.0 — Document Intelligence

ORAG retrieves passages from your own documents with vector and BM25 search,
then uses an LLM to answer questions with sources. Accounts, conversations,
uploads and indexes are scoped per user and conversation.

## Workspaces and philosophy

**UNDERSTAND → INVESTIGATE → VERIFY → EXPLAIN**: chat over documents, inspect
Evidence Explorer and Contradictions, run Deep Investigation, explore retrieval
traces and evaluation in Retrieval Lab, inspect document claims in Knowledge Graph,
and control processing in Privacy. These tools assist review; they do not prove
truth. Accounts and data are isolated by user and conversation.

## Architecture and storage

`app.py` serves the static ES-module SPA and mounts the FastAPI application at
`/orag-api`. `api.py` handles sessions and authorization; `auth.py` stores users,
sessions, conversations, results and preferences in SQLite under `ORAG_DATA_DIR`.
Uploads are stored under `UPLOAD_DIR`; conversation-scoped indexes and graph files
are under `ORAG_DATA_DIR`. Local mode uses Chroma and CPU embeddings, BM25 and
CPU reranking. Cloud mode uses Gemini embeddings and Groq generation, without
local heavy-model imports. Retrieval combines rankings, and optional verification,
contradiction, investigation and graph stages call the configured model. Deleting
a conversation removes its records and files; backup both directories together.

## Local mode (Ubuntu 22.04 / WSL2)

Install Python, Tesseract and ffmpeg; run `bash setup.sh` or install
`requirements.txt` and prepare Ollama manually. Pull `llama3.2:3b`, start
`ollama serve`, then run `python app.py` and visit http://localhost:7860.
On an RTX 3050 4 GB, `llama3.2:3b` can occupy most VRAM; embeddings, reranker and Whisper run on CPU, leaving GPU memory for Ollama. Use CPU inference if GPU memory is insufficient; no hardware performance is guaranteed.
The first local model downloads require network access. Local mode needs the
full local dependencies, Tesseract for OCR and ffmpeg for audio.

## Cloud mode

Install `requirements-cloud.txt` (no PyTorch), set `DEPLOY_MODE=cloud`,
`GROQ_API_KEY` and `GEMINI_API_KEY`, then run `python app.py`. Groq receives
prompts and audio; Gemini receives document chunks and search queries. Cloud
mode does not provide local reranking. `Dockerfile` and `render.yaml` deploy
this same server. Use persistent storage in production: ephemeral disks lose
accounts, uploads and indexes when restarted.

## Configuration

- `ORAG_DATA_DIR` (default `./vectordb`) stores accounts and indexes.
- `UPLOAD_DIR` (default `./uploads`) stores uploaded files.
- `SESSION_SECRET` sets the signing secret; if unset, a secret is generated in
  the data directory. Keep it stable and private across workers/restarts.
- `MAX_UPLOAD_MB`, `AUDIO_MAX_MB` (both default 25), `OCR_MAX_PAGES` (50),
  `MAX_HISTORY_MESSAGES` (20), `MAX_HISTORY_CHARS` (12000).
- `SESSION_SECRET` (alias `ORAG_SESSION_SECRET`), `DEPLOY_MODE` (`local` or
  `cloud`), `PORT` (7860), `OLLAMA_BASE` (http://localhost:11434),
  `OLLAMA_MODEL` (llama3.2:3b), `GROQ_MODEL` (openai/gpt-oss-20b),
  `GROQ_API_KEY`, `GEMINI_API_KEY`, and `DEV_RELOAD` (standalone API only).
- `PRIVACY_MODE` (alias `ORAG_PRIVACY_MODE`): PRIVATE, HYBRID or CLOUD;
  defaults to PRIVATE locally and CLOUD in cloud deployment. Per-user settings
  may override the default subject to available dependencies and index mode.
- `INVESTIGATION_MAX_WORKERS` (1), `INVESTIGATION_MAX_PENDING` (8).
  `XDG_CACHE_HOME` can change Whisper's model cache location.

The SPA is served at `/` and the authenticated API at `/orag-api`. Authentication
uses per-account HttpOnly sessions. Login and registration use a per-process
rate limit; use a trusted reverse proxy with distributed limits in production.
The multipart server may spool uploads before the endpoint applies its streamed
size cap; configure an upstream request-body limit too. Treat uploaded files and
retrieved passages as untrusted. Prompt isolation reduces but does not eliminate
prompt injection. Ingested data stays local only in local mode; provider calls
and initial model downloads can use the network. Back up both data directories.

Tests: `python -m pytest tests/ -v` (install pytest separately).

## Evidence verification

The Evidence Explorer verifies custom claims and displays saved runs for the
selected conversation. Chat answers have a **Verify claims** button. API clients
may use `POST /orag-api/evidence/verify` with either `conversation_id` and
`claims`, or `conversation_id`, `question`, `answer` and optional retrieved
passage ID hints. `GET /orag-api/evidence/verifications?conversation_id=...`
returns saved runs. `POST /orag-api/query` accepts `verify_claims: true` to
request verification during answer generation; the default is false.

Verification extracts claims once and verifies up to eight at a time with the
configured LLM. Results distinguish factual verdicts from retrieval relevance;
they are model judgments, not proof. Passage IDs and exact quotes are checked
against server-side scoped documents, and invalid responses fail closed. Search
coverage, context limits, PDF extraction and model errors can still lead to
incorrect or incomplete results. Long passages and oversized batches are
limited to fit local model context. In cloud mode, verification sends claims,
answers and retrieved passages to Groq. Saved runs persist until conversation
deletion; deleting an individual document does not erase historical runs.

## Cross-document contradiction scans

Evidence Explorer's Contradictions tab can run a topic-focused scan or a
sampled full-conversation scan. At least two indexed documents are required.
The API provides `POST /orag-api/evidence/contradictions` with
`{conversation_id, topic: null|string, n_results?: 1..8}` and a scoped
`GET /orag-api/evidence/contradictions?conversation_id=...` for saved runs.
The source inspector resolves indexed passages via the authenticated
`GET /orag-api/evidence/passage` endpoint.

Scans use CPU lexical overlap to select at most 24 cross-document pairs from
at most 36 passages across 12 documents, then classify batches with the
configured LLM. Full scans sample up to three passages per document; topic
scans use per-document hybrid retrieval. Long excerpts are truncated. These
limits and lexical pairing can miss contradictions, and the model can still
misjudge dates, entities or context. Results are not exhaustive and do not
select a winning source. In cloud mode selected passages and topic are sent
to Groq. Saved runs are deleted with the conversation, not with individual
documents; the inspector reports a missing source if it is no longer indexed.

## Deep Investigation

The Deep Investigation workspace starts a scoped background report and polls
its saved status. `POST /orag-api/investigation/run` accepts a conversation,
question and optional `max_sub_questions` (3–5), `top_k_per_query` (1–5), and
`include_contradictions`. `GET /orag-api/investigation/{id}` and
`GET /orag-api/investigations?conversation_id=...` return job state and history.
Jobs have queued, running, completed, failed and interrupted states; restarting
the server marks unfinished jobs interrupted.

The in-process executor defaults to one worker and eight pending slots; set
`INVESTIGATION_MAX_WORKERS` and `INVESTIGATION_MAX_PENDING` to positive integers
if needed. Use a single server process with this in-process recovery mechanism;
multiple server workers can interrupt each other's jobs and each has its own
queue. The queue is not durable across restarts. Normal chat and other LLM
operations can still run concurrently with an investigation.

Reports retrieve up to six documents and twelve truncated passages, and reuse
the contradiction engine. Validated references prove that quoted text exists
in the retrieved passage, not that the model's interpretation is correct.
Incomplete retrieval, context limits, malformed model output and heuristic gap
filtering can produce insufficient-evidence sections or miss relevant results.
In cloud mode the selected passages and research question are sent to Groq.
Investigations and reports are deleted with the conversation; individual
source deletion can leave historical references that no longer resolve.

## Retrieval Lab

Retrieval Lab shows the actual vector, BM25, RRF and reranker ranks, their
native scores, rank shifts and deterministic selection explanations. Scores
across stages are not comparable confidence values. Cloud mode skips the local
reranker; failed reranking is shown as an RRF fallback. Searches and explanations
in this workspace do not call the LLM.

`POST /orag-api/debug/search` returns the trace and legacy debug fields; it can
link a same-conversation verification with `verification_id` or
`include_latest_verification`. `GET /orag-api/debug/trace/{verification_id}`
loads a persisted trace and claim mapping without repeating retrieval. Enable
**Verify claims on answers** in chat to capture the exact query execution.
Older verifications and manually verified answers may not have a saved trace;
the Lab reports that rather than reconstructing one. The Lab's independent search
can link a verification but represents a new retrieval, not the original answer.
Saved traces contain snippets and remain with the verification until its
conversation is deleted; source inspection can fail if the document is removed.

## Knowledge Graph

The Knowledge Graph workspace extracts bounded, passage-backed entities and
directed relationships. Relationships are **document claims**, not independently
verified facts. The UI uses locally vendored Cytoscape.js 3.30.4; NetworkX
computes graph statistics on CPU. Cloud builds send sampled passage text to
Groq for extraction. Names and aliases are normalized heuristically, so different
entities can be merged and equivalent entities can be missed; verify sources.

`POST /orag-api/knowledge-graph/build` accepts `conversation_id` and optional
`max_passages` (1–48). `GET /orag-api/knowledge-graph?conversation_id=...`
loads the saved graph, and `GET /orag-api/knowledge-graph/entities/{id}` with
`conversation_id` inspects a node and its server-checked passages. The graph
is stored in the conversation's data directory and pruned on document deletion
or overwrite. Conversation deletion removes it. Builds sample at most 12
documents and four passages per document; long passages are truncated, and
extraction is bounded to 150 nodes and 250 edges. Missing edges are not proof
of absence. Rebuild after adding documents. Historical aliases and graph claims
are model output and should be reviewed; extraction may fail closed or omit data.


## Privacy and security

PRIVATE blocks app-managed cloud calls and requires cached local models; its
Ollama endpoint is restricted to localhost, 127.0.0.1 or ::1. HYBRID keeps
retrieval local and requires explicit, revocable consent for Groq LLM and audio
transcription. CLOUD sends document chunks and queries to Gemini and prompts,
passages, history or audio as applicable to Groq. The dashboard reports execution
locations and a metadata-only audit; it does not log document text there. Privacy
is an application boundary, **not an OS firewall**: use network isolation for
strict offline operation. Initial model downloads need network access. Malicious
source text remains untrusted and is framed as data, but prompt injection cannot
be eliminated by prompt wording. Citation checks do not establish entailment.
Rate limits, policy locks and evaluation concurrency are process-local; use
external controls for multi-worker deployments. Vector and BM25 writes are not
one transaction. Restrict public deployment and configure TLS, body limits,
persistent volumes and backups; Render's free filesystem is ephemeral.

## API reference

Paths below are relative to `/orag-api`; see `/orag-api/docs` for request and
response schemas. Except health, auth registration/login and legal pages, routes
require an authenticated session. Ownership is enforced for scoped identifiers.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | API health (also `/health` at root) |
| POST | `/auth/register`, `/auth/login`, `/auth/logout` | Account/session |
| GET | `/auth/me` | Current account |
| GET, POST | `/conversations` | List/create |
| PUT, DELETE | `/conversations/{conv_id}` | Rename/delete |
| POST | `/upload`, `/query` | Ingest and answer |
| GET | `/documents`, `/stats` | Documents and index stats |
| DELETE | `/documents/{filename}` | Delete source and prune graph |
| POST | `/evidence/verify`, `/evidence/contradictions` | Verify or scan |
| GET | `/evidence/verifications`, `/evidence/contradictions`, `/evidence/passage` | Saved runs/source |
| POST | `/investigation/run` | Start asynchronous investigation |
| GET | `/investigations`, `/investigation/{investigation_id}` | List/status/report |
| POST | `/debug/search` | Retrieval trace |
| GET | `/debug/trace/{verification_id}` | Saved trace |
| POST | `/knowledge-graph/build` | Extract graph |
| GET | `/knowledge-graph`, `/knowledge-graph/entities/{entity_id}` | Graph and sources |
| GET, PUT | `/privacy/status`, `/privacy/mode` | Processing status/settings respectively |
| POST | `/evaluation/run` | Run isolated evaluation |
| GET | `/evaluation/results`, `/evaluation/results/{evaluation_id}` | User's saved results |
| GET | `/terms`, `/privacy` | Legal pages |

## Evaluation and verification

See [eval/README.md](eval/README.md) for the synthetic corpus, A–E configurations,
metrics, limitations and API example. The runner reports measured values and
unavailable stages, not precomputed benchmarks. RAGAS is optional and is not in
cloud requirements. Run `python -m pytest tests/ -v` after installing pytest;
provider integrations are mocked in automated tests. Real Ollama/GPU, local
models and Chroma, Groq/Gemini, optional RAGAS and interactive browser smoke tests
remain necessary for your environment. The `demo/` and `highlight.py` files are
legacy demonstration assets, not the current workspace UI.
