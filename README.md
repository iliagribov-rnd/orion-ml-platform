# Orion — Distributed ML Inference & Agent Platform

A small ML platform built as a portfolio project to demonstrate hands-on experience with
ML serving, MLOps and agent runtimes — modelled after the kind of internal platforms used at
Sber / Ozon / Avito.

The whole thing runs on a single Mac. Docker hosts the infra (Postgres+pgvector, Redis,
Redpanda, Prometheus, Grafana, OTel Collector); the four Orion services run natively so they
have direct access to MPS/Metal for embedding models. Ollama and MLflow also run natively.

---

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Gateway   │───▶│  Inference   │    │ Orchestrator │    │    Agent     │
│   :8001     │    │  :8002       │    │   :8003      │    │   :8004      │
│             │    │              │    │              │    │              │
│ /v1/embed   │    │ batching     │    │ kafka cons.  │    │ LangGraph    │
│ /v1/search  │    │ ST + ONNX    │    │ ingest +     │    │ planner →    │
│ /v1/chat    │    │ + reranker   │    │ benchmark    │    │ tools →      │
│ /v1/ingest  │    │              │    │              │    │ synthesizer  │
│ /v1/agent   │    │              │    │              │    │              │
└─────┬───────┘    └──────┬───────┘    └──────┬───────┘    └──────┬───────┘
      │                   │                   │                   │
      └───────────────────┴────┬──────────────┴───────────────────┘
                               │
        ┌──────────────────────┼──────────────────────────────────┐
        │                      │                                  │
   Postgres+pgvector        Redis                            Redpanda
   (corpus, chunks,    (idempotency,                        (tasks.embed,
    benchmarks)         query cache)                         tasks.benchmark)

        ┌──────────────────────┼──────────────────────────────────┐
        │                      │                                  │
     Prometheus             Grafana                       OTel Collector
     (metrics)             (dashboards)                      (traces)

        ┌──────────────────────┼──────────────────────────────────┐
        │                      │                                  │
   MCP Server :8005         Ollama :11434                  MLflow :5000
```

- **Gateway** — thin facade. OpenAI-compatible `/v1/embeddings`, `/v1/rerank`,
  `/v1/chat/completions` (proxied to Ollama), hybrid `/v1/search`, corpus ingest
  with idempotency + Kafka publish, SSE task progress.
- **Inference** — batching engine (50ms window, max batch 64). Pluggable backends:
  SentenceTransformer (MPS), ONNX (CPU + CoreML), Ollama. CrossEncoder reranker.
- **Orchestrator** — async Kafka workers. `tasks.embed` chunks docs and writes
  pgvector embeddings; `tasks.benchmark` measures latency and stores results.
  Retries with exponential backoff, DLQ, `failed`-status on exhaustion.
- **Agent** — LangGraph runtime: `planner → tool_executor (loop) → synthesizer`.
  LLM calls go through Gateway (`/v1/chat/completions`); tools are loaded over HTTP
  from the MCP server. Streams typed SSE events.
- **MCP server** — single FastMCP server (Streamable HTTP) with three tools:
  `corpus_search`, `bench_model`, `list_corpora`.
- **libs/common** — shared `pydantic-settings`, structlog JSON logger, OpenTelemetry
  setup, SQLAlchemy async session, ORM models.

---

## Requirements

- macOS (Apple Silicon recommended for CoreML + MPS), Python 3.12.
- [uv](https://docs.astral.sh/uv/), [OrbStack](https://orbstack.dev/) (or Docker
  Desktop), [Ollama](https://ollama.com/), [overmind](https://github.com/DarthSim/overmind).

---

## Run it

```bash
# Infra in Docker
make infra-up

# LLM for the agent
ollama serve &
ollama pull qwen2.5:7b

# DB migrations
uv run --package orchestrator alembic upgrade head

# Install all workspace deps
uv sync --all-groups --all-packages

# Start the four services + MCP server + MLflow natively (overmind)
make run
```

Smoke-check:
```bash
curl localhost:8001/healthz        # gateway
curl localhost:8002/healthz        # inference
curl localhost:8003/healthz        # orchestrator
curl localhost:8004/healthz        # agent
open http://localhost:3000         # Grafana (admin / admin)
open http://localhost:9090         # Prometheus
open http://localhost:5000         # MLflow UI
```

Per-component verification recipes — see [TESTING.md](./TESTING.md).

---

## API examples

Embeddings:
```bash
curl -s localhost:8002/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{"model":"bge-m3","input":["hello","world"]}'
```

Ingest a corpus:
```bash
curl -s -X POST localhost:8001/v1/corpora/ml-corpus/ingest \
  -H "Content-Type: application/json" \
  -d '{"documents":[
        {"uri":"d1.txt","text":"Quantization reduces model size and speeds up inference."},
        {"uri":"d2.txt","text":"ONNX Runtime supports CPU, CUDA, and CoreML providers."}
      ]}'

# Stream progress
curl -N localhost:8001/v1/tasks/<task_id>/events
```

Hybrid search (vector + BM25 fused via RRF, then cross-encoder rerank):
```bash
curl -s -X POST localhost:8001/v1/search \
  -H "Content-Type: application/json" \
  -d '{"corpus_id":"ml-corpus","query":"how does quantization work","top_k":5,"mode":"hybrid"}'
```

Agent (SSE):
```bash
curl -N -X POST localhost:8004/v1/agent/run \
  -H "Content-Type: application/json" \
  -d '{"query":"Find mentions of quantization in the ml-corpus and write a short summary"}'
```

---

## Tech stack

- **API** — FastAPI, Pydantic v2, Uvicorn, SSE.
- **Async runtime** — asyncio, asyncpg, aiokafka, redis-py 7.
- **ML** — sentence-transformers (bge-m3, bge-reranker-v2-m3), ONNX Runtime
  (CPU + CoreML), HuggingFace Optimum, PyTorch (MPS).
- **Data** — Postgres + pgvector (HNSW) + pg_trgm, Redis, Redpanda (Kafka-compatible).
- **Agents** — LangGraph, langchain-openai (via Gateway proxy), MCP Python SDK
  (Streamable HTTP), langchain-mcp-adapters.
- **Observability** — Prometheus + `prometheus-fastapi-instrumentator`, Grafana,
  OpenTelemetry (OTLP HTTP), structlog.
- **Tooling** — uv workspaces, Ruff, mypy, Alembic, overmind, pytest, Locust,
  MLflow, Ragas.

---

## Layout

```
libs/common/                # settings, structlog, otel, SQLAlchemy session, ORM models
services/
  gateway/                  # /v1/embed /v1/search /v1/ingest /v1/chat
  inference/                # batched embeddings + reranker
  orchestrator/             # Kafka consumers (embed + benchmark)
  agent/                    # LangGraph runtime
mcp_servers/                # FastMCP HTTP server (3 tools)
infra/                      # docker-compose + grafana/prometheus/otel configs
migrations/                 # alembic
scripts/                    # ONNX export, benchmarks, ragas eval, wiki loader
load_tests/                 # locust scenarios
tests/                      # pytest
.github/workflows/ci.yml    # ruff + mypy + pytest
```
