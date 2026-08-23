# Enterprise Knowledge Agent — Architecture, Workflow, Deployment & Limitations

This document describes how the system is built, how it behaves end to end, the exact
steps to deploy it (Docker and Kubernetes), and what it deliberately does not do.

---

## 1. Architecture

### 1.1 Overview

The system is a single FastAPI application that serves both a REST API and a static
web UI. It has no external services besides OpenAI — the vector database (ChromaDB)
is embedded in the same process and persists to a mounted volume, so the whole system
ships as one container.

```
                        ┌───────────────────────────────┐
                        │   Browser (static web UI)      │
                        │   app/static/index.html+app.js │
                        └───────────────┬─────────────────┘
                                        │ fetch() — JSON / multipart
                                        ▼
                        ┌───────────────────────────────────────────┐
                        │              FastAPI app                   │
                        │              (app/main.py)                  │
                        │                                              │
   POST /api/documents  │  routes_documents.py                        │
   GET  /api/documents  │  ─── loaders.py      (PDF/TXT/CSV/XLSX→text)│
                        │  ─── chunking.py     (RecursiveCharacterSplit)│
                        │  ─── vectorstore.py  (embed + upsert)        │
                        │                                              │
   POST /api/ask        │  routes_chat.py                             │
                        │  ─── rag_chain.py    (retrieve → grounded LLM)│
                        │                                              │
   POST /api/agent/ask  │  ─── agent.py        (tool-calling agent)    │
                        │                                              │
   GET  /health         │  guardrails.py       (validation, safety)    │
                        └───────────────┬──────────────────────────────┘
                                        │
                       ┌────────────────┼─────────────────┐
                       ▼                                  ▼
              ┌──────────────────┐              ┌───────────────────┐
              │   ChromaDB         │              │   OpenAI API       │
              │   (embedded,       │◄────────────►│   - Embeddings      │
              │    persisted to    │  embeddings   │   - Chat Completions│
              │    a volume/PVC)   │               │                    │
              └──────────────────┘              └───────────────────┘
```

### 1.2 Components

| File | Responsibility |
|---|---|
| `app/main.py` | FastAPI app factory, mounts the static UI, wires exception handlers and rate limiting, exposes `/health`. |
| `app/config.py` | All tunables (model names, chunk size, top-k, similarity threshold, upload limits) loaded from `.env` via `pydantic-settings`. |
| `app/api/routes_documents.py` | `POST /api/documents` (upload) and `GET /api/documents` (list ingested docs). |
| `app/api/routes_chat.py` | `POST /api/ask` (plain RAG) and `POST /api/agent/ask` (agent), both rate-limited. |
| `app/core/loaders.py` | Converts PDF (`pypdf`), CSV/XLSX (`pandas`/`openpyxl`), and TXT into plain text. |
| `app/core/chunking.py` | Splits text into ~1000-character chunks with ~150-character overlap. |
| `app/core/vectorstore.py` | Owns the Chroma collection: embeds and upserts chunks, lists documents, runs similarity search. |
| `app/core/rag_chain.py` | The RAG pipeline: retrieve top-k chunks, apply the groundedness threshold, prompt the LLM with only the retrieved context, return cited answer. |
| `app/core/agent.py` | A LangChain tool-calling `AgentExecutor` with two tools (`search_documents`, `list_ingested_documents`) that plans which tool to call, retrieves, and reasons before answering. |
| `app/core/guardrails.py` | Upload validation (extension/size), question validation (length, prompt-injection heuristics), shared across both routers. |
| `app/static/` | Minimal vanilla HTML/CSS/JS front-end — file upload widget and a chat box with an "agent mode" toggle. |

### 1.3 Why these choices

- **ChromaDB embedded, not a separate service** — keeps the whole system to a single
  container/pod, which matches the "Docker then Kubernetes" deployment target without
  needing a second StatefulSet or service to manage.
- **Two answer endpoints (`/api/ask` vs `/api/agent/ask`)** — the assignment separately
  calls for a RAG pipeline (step 7) and agent-based reasoning (step 8); keeping them as
  distinct endpoints makes each independently demonstrable rather than folding the RAG
  chain invisibly inside the agent.
- **A similarity-score threshold gate** — the single biggest lever against hallucination
  here: if nothing relevant was retrieved, the system says so explicitly instead of
  asking the LLM to answer anyway.

---

## 2. Workflow

### 2.1 Document ingestion (`POST /api/documents`)

1. The uploaded file is checked against `guardrails.validate_upload` — extension must be
   one of `.pdf/.txt/.csv/.xlsx/.xls`, size under `MAX_UPLOAD_MB`, and non-empty.
2. The raw bytes are saved to `UPLOAD_DIR` under a UUID-prefixed filename.
3. `loaders.load_text` converts the file to plain text (PDF pages joined; CSV/Excel
   rendered as Markdown tables so tabular structure survives into the chunks).
4. `chunking.split_text` splits that text into overlapping chunks tagged with a
   `chunk_index`.
5. `vectorstore.add_document_chunks` assigns a new `doc_id`, embeds every chunk via
   `OpenAIEmbeddings`, and upserts them into the Chroma collection with
   `{doc_id, filename, chunk_index}` metadata.
6. The response reports the new `doc_id` and how many chunks were produced.

### 2.2 Plain RAG question answering (`POST /api/ask`)

1. `guardrails.validate_question` rejects empty/oversized questions and obvious
   prompt-injection phrasing.
2. `vectorstore.similarity_search` embeds the question and returns the top-k
   (`RETRIEVAL_TOP_K`, default 4) most similar chunks with relevance scores, optionally
   restricted to one `doc_id`.
3. If the best score is below `SIMILARITY_SCORE_THRESHOLD`, the pipeline returns an
   explicit "I don't have enough information" answer and skips the LLM call entirely.
4. Otherwise the retrieved chunks are formatted into a context block and sent to
   `ChatOpenAI` with a system prompt instructing it to answer only from that context and
   cite sources.
5. The response includes the answer, the source chunks used (filename, chunk index,
   snippet, score), and a `grounded` flag.

### 2.3 Agent-based question answering (`POST /api/agent/ask`)

1. Same question validation as above.
2. A fresh `AgentExecutor` is built per request (tools are created via closures scoped
   to that request, so concurrent requests never share or leak retrieved sources).
3. The agent (a tool-calling `ChatOpenAI` model) decides, turn by turn, whether to call
   `list_ingested_documents` (to see what's available), `search_documents` (to retrieve
   relevant chunks — the same retriever the plain RAG path uses), or to answer directly.
4. Every chunk any tool call surfaces is collected; the final answer is returned along
   with all of those sources and a `grounded` flag derived from whether any retrieved
   chunk cleared the similarity threshold.

### 2.4 Reliability path on every request

Both ask endpoints and the upload endpoint wrap their core logic in `try/except`: parsing
failures become `422`s, embedding/LLM/vector-store failures become `500`s with a
descriptive (but not internals-leaking) message, and everything is logged server-side.
A global FastAPI exception handler catches anything unanticipated and returns structured
JSON instead of a raw stack trace. `slowapi` rate-limits both ask endpoints to 20
requests/minute per client IP.

---

## 3. Deployment steps

### 3.1 Prerequisites

- Docker Desktop (or another Docker engine) running.
- `kubectl` and `minikube` installed for the Kubernetes path.
- A real `OPENAI_API_KEY` to exercise anything beyond validation/error paths.

### 3.2 Local (no containers)

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows
pip install -r requirements.txt
copy .env.example .env                 # then edit .env and set OPENAI_API_KEY
uvicorn app.main:app --reload
```

Then open `http://localhost:8000` (UI), `http://localhost:8000/docs` (Swagger),
`http://localhost:8000/health` (health check).

> Note (Windows only): ChromaDB's `chroma-hnswlib` dependency ships no prebuilt wheel
> for Windows/Python 3.12, so a local install requires Microsoft C++ Build Tools. If you
> don't have those installed, skip straight to Docker (§3.3) — Linux wheels install
> cleanly there with no compiler needed.

### 3.3 Docker

```bash
docker build -t genai-rag:latest .
docker run --rm -p 8000:8000 --env-file .env \
  -v %cd%/chroma_data:/app/chroma_data \
  -v %cd%/data/uploads:/app/data/uploads \
  genai-rag:latest
```

or, equivalently:

```bash
docker compose up --build
```

Verify:

```bash
curl http://localhost:8000/health          # -> {"status":"ok"}
```

**This was verified in this session**: the image built successfully on
`python:3.12-slim`, the full pytest suite (23 tests, including the Chroma-backed API
tests that can't run natively on Windows) passed inside the container, and the running
container correctly served `/health`, the static UI, and both document-upload validation
(good file accepted through to the embedding call; bad extension rejected with `400`)
and question validation (empty question → `422`; prompt-injection phrasing → `400`).

### 3.4 Kubernetes (verified against a local `minikube` cluster)

These manifests are written for — and were tested against — a local, disposable
cluster. If your `kubeconfig` has other contexts (e.g. a real cloud cluster), make sure
you're pointed at `minikube` before applying anything:

```bash
minikube start
kubectl config use-context minikube
```

Build the image and load it into minikube's runtime (minikube's Docker daemon is
separate from your host's, so a plain `docker build` isn't visible to it on its own):

```bash
docker build -t genai-rag:latest .
minikube image load genai-rag:latest
```

Create your real secret from the template (never commit the filled-in version —
`k8s/secret.yaml` is already git-ignored):

```bash
cp k8s/secret.example.yaml k8s/secret.yaml
# edit k8s/secret.yaml and set a real OPENAI_API_KEY
```

Apply the manifests in order:

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmap.yaml
kubectl apply -f k8s/secret.yaml
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

Check status and reach the service:

```bash
kubectl -n genai-rag get pods,svc,pvc
kubectl -n genai-rag port-forward svc/genai-rag 8000:80
curl http://localhost:8000/health
```

Tear down when done:

```bash
kubectl delete -f k8s/
```

**This was verified in this session** on a local `minikube` cluster: the pod reached
`Running`/`Ready`, the `PersistentVolumeClaim` bound successfully, the `Service` was
reachable, and `curl http://localhost:8000/health` returned `{"status":"ok"}` through a
port-forward, alongside a `200` from the static UI root. The pre-existing GKE context in
the local kubeconfig was left untouched throughout — these manifests were never applied
to it.

### 3.5 What's inside each Kubernetes object

| Manifest | Purpose |
|---|---|
| `k8s/namespace.yaml` | Isolates everything under the `genai-rag` namespace. |
| `k8s/configmap.yaml` | Non-secret tunables (model names, chunk size, thresholds) as env vars. |
| `k8s/secret.example.yaml` | Template for `OPENAI_API_KEY`; copy to `secret.yaml` and fill in for real (git-ignored). |
| `k8s/pvc.yaml` | 1Gi `ReadWriteOnce` volume backing both the Chroma persist directory and the uploads directory. |
| `k8s/deployment.yaml` | Single replica, `configMapRef`/`secretRef` env injection, readiness/liveness probes on `/health`, CPU/memory requests+limits. |
| `k8s/service.yaml` | `ClusterIP` service exposing port 80 → container port 8000. |

---

## 4. Limitations

- **No authentication or multi-tenancy.** Anyone who can reach the service can upload
  documents or ask questions; there's no per-user isolation of the knowledge store.
- **Single-node embedded vector store.** Chroma runs in-process; it doesn't scale
  independently of the app and offers no high availability or replication.
- **No cross-request conversation memory.** Each call to `/api/ask` or `/api/agent/ask`
  is stateless — there's no session-scoped chat history, so multi-turn follow-up
  questions must carry their own context.
- **Heuristic safety filtering.** Prompt-injection detection is regex-based pattern
  matching, not an ML classifier or a moderation API — it will catch obvious phrasing
  and miss more subtle attempts.
- **Groundedness is a similarity-score heuristic, not a guarantee.** The threshold
  reduces obvious hallucination (answering when nothing relevant was retrieved) but does
  not verify that the generated answer is fully faithful to the retrieved context —
  always spot-check answers against the cited source chunks.
- **No streaming responses.** Clients wait for the full answer; there's no
  token-by-token streaming to the UI.
- **Single replica in the provided Kubernetes manifests.** Scaling beyond one pod would
  require moving Chroma out of the app process (e.g. onto its own service with a shared
  volume or a networked vector DB), since two app replicas can't safely share one
  embedded, file-backed Chroma instance.
- **Cost and availability depend on OpenAI.** Every embedding and chat call is a real,
  billed API request; the system has no offline/local-model fallback if OpenAI is
  unreachable or the API key is invalid (such failures surface as a `500` with a
  descriptive but user-facing message).
