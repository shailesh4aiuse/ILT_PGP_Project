# Enterprise Knowledge Agent — GenAI RAG + Agent System

A Retrieval-Augmented Generation system that lets users upload enterprise documents
(PDF, TXT, CSV, Excel) and ask natural-language questions grounded in that content, via
a REST API, a simple web UI, and a tool-using AI agent.

> For the full write-up — detailed architecture, step-by-step workflow, verified
> deployment steps (Docker and Kubernetes), and known limitations — see
> [DOCUMENTATION.md](DOCUMENTATION.md). This README is a quick-start reference.

## Architecture

```
Browser (static UI)
   │  fetch()
   ▼
FastAPI app (app/main.py)
   ├── POST /api/documents  ──► loaders.py (PDF/TXT/CSV/XLSX → text)
   │                          ──► chunking.py (RecursiveCharacterTextSplitter)
   │                          ──► vectorstore.py ──► OpenAI Embeddings ──► Chroma (persisted)
   │
   ├── POST /api/ask        ──► rag_chain.py: similarity_search(Chroma) → grounded prompt → ChatOpenAI
   │
   └── POST /api/agent/ask  ──► agent.py: LangChain tool-calling AgentExecutor
                                   tools: search_documents (wraps the same retriever),
                                          list_ingested_documents
                                 the agent plans which tool to call, retrieves, reasons,
                                 then produces a cited answer
```

Everything (API, static UI, ingestion, retrieval, RAG, agent) runs in a single FastAPI
process/container. Chroma is embedded and persists to a mounted volume/PVC rather than
running as a separate service.

## Workflow

1. **Upload** — a file is validated (extension + size), saved, parsed to plain text,
   split into ~1000-character overlapping chunks, embedded, and upserted into the Chroma
   collection with `doc_id`/`filename`/`chunk_index` metadata.
2. **Ask (plain RAG)** — `/api/ask` embeds the question, retrieves the top-k most similar
   chunks, and — only if the best match clears a similarity threshold — asks the LLM to
   answer strictly from that context, citing sources. Below the threshold it returns an
   explicit "not enough information" response instead of guessing.
3. **Ask (agent)** — `/api/agent/ask` hands the question to a tool-calling agent that
   decides whether/how to call `search_documents` or `list_ingested_documents`, and
   composes the final grounded, cited answer from the tool results.
4. **Guardrails** — shared input validation (file type/size, question length, basic
   prompt-injection phrase detection), per-IP rate limiting, and a global exception
   handler that turns failures into structured JSON errors instead of crashing.

## Project layout

See `app/` (API routes in `app/api/`, core logic in `app/core/`, static UI in
`app/static/`), `tests/`, `Dockerfile` + `docker-compose.yml`, and `k8s/` manifests.

## Running locally

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
copy .env.example .env         # then fill in OPENAI_API_KEY
uvicorn app.main:app --reload
```

Visit `http://localhost:8000` for the UI, `http://localhost:8000/docs` for the API,
`http://localhost:8000/health` for the health check.

Run tests (no API key required — OpenAI/vector-store calls are mocked):

```bash
pytest
```

## Running with Docker

```bash
docker build -t genai-rag:latest .
docker run --rm -p 8000:8000 --env-file .env -v %cd%/chroma_data:/app/chroma_data -v %cd%/data/uploads:/app/data/uploads genai-rag:latest
```

or simply `docker compose up --build`.

## Running on Kubernetes

These manifests target a **local cluster (minikube)**, not any pre-existing production
cluster:

```bash
minikube start
kubectl config use-context minikube
docker build -t genai-rag:latest .
minikube image load genai-rag:latest              # copy the image into minikube's runtime

kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/configmap.yaml
cp k8s/secret.example.yaml k8s/secret.yaml         # then fill in a real OPENAI_API_KEY
kubectl apply -f k8s/secret.yaml
kubectl apply -f k8s/pvc.yaml
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml

kubectl -n genai-rag get pods
kubectl -n genai-rag port-forward svc/genai-rag 8000:80
curl http://localhost:8000/health
```

`k8s/secret.yaml` is git-ignored — never commit a real API key.

## API reference

| Method | Path              | Description                                   |
|--------|-------------------|------------------------------------------------|
| GET    | `/health`         | Liveness/readiness check                        |
| POST   | `/api/documents`  | Upload a document (multipart `file` field)      |
| GET    | `/api/documents`  | List ingested documents + chunk counts          |
| POST   | `/api/ask`        | `{"question": "...", "doc_id": null}` → plain RAG answer |
| POST   | `/api/agent/ask`  | `{"question": "..."}` → agent (tool-using) answer |

## Limitations

- No authentication/multi-tenancy — anyone with network access can upload/query.
- Chroma runs embedded/single-node (no HA, no separate scaling from the app).
- Chat has no cross-request memory; each `/ask` call is independent.
- Prompt-injection and safety filtering is heuristic (regex-based), not an ML classifier
  or moderation API — it will miss more subtle attempts.
- No response streaming; answers return only once fully generated.
- OpenAI usage incurs cost/latency and requires network access and a valid API key.
- Similarity-threshold groundedness check is a heuristic, not a guarantee against
  hallucination — always spot-check answers against the cited sources.
# ILT_PGP_Project
