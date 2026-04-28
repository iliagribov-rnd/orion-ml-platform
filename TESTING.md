# Per-evening verification

## Prerequisites (once)

```bash
make infra-up
ollama serve &
ollama pull qwen2.5:7b llama3.2:3b mistral:7b nomic-embed-text   # последние две — для evals
uv sync --all-groups --all-packages
uv run --package orchestrator alembic upgrade head
```

После этого либо `make run` (поднимает все 4 сервиса + MCP + MLflow одной командой через
overmind), либо запускай нужные руками — порты ниже.

| Service       | Port |
|---------------|------|
| Gateway       | 8001 |
| Inference     | 8002 |
| Orchestrator  | 8003 |
| Agent         | 8004 |
| MCP server    | 8005 |
| MLflow UI     | 5000 |
| Grafana       | 3000 |
| Prometheus    | 9090 |

---

## E1–E2 — Inference + embeddings

```bash
curl -s localhost:8002/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"bge-m3","input":["hello","world"]}' | jq '.data | length'
# → 2
```

## E3 — ONNX export + benchmarks

```bash
uv run python scripts/export_onnx_optimum.py
uv run python scripts/export_onnx_torch.py --quantize
uv run python scripts/run_benchmarks.py --runs 20
# Output: latency table per backend, JSON in data/artifacts/, run in MLflow `orion-bench`.
```

## E4 — Kafka ingest pipeline

```bash
TASK=$(curl -s -X POST localhost:8001/v1/corpora/test-corpus/ingest \
  -H 'Content-Type: application/json' \
  -d '{"documents":[{"uri":"d1","text":"Quantization shrinks models."},
                    {"uri":"d2","text":"ONNX runs everywhere."}]}' | jq -r .task_id)

curl -N localhost:8001/v1/tasks/$TASK/events       # → processing → completed
docker exec orion-postgres psql -U orion -d orion -c \
  "SELECT chunk_index, left(text,40) FROM chunks LIMIT 5;"

# Идемпотентность: повторный запрос с теми же документами вернёт skipped=2.
```

## E5 — Hybrid search + Ragas eval

```bash
# Корпус из 20 статей Wikipedia
uv run --group eval python scripts/load_wikipedia_corpus.py

# Поиск (vector / fulltext / hybrid)
curl -s -X POST localhost:8001/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"corpus_id":"ml-corpus","query":"как работает квантизация","top_k":3,"mode":"hybrid"}' | jq

# Reranker напрямую
curl -s -X POST localhost:8002/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"query":"квантизация","documents":["Квантизация уменьшает модель","ONNX поддерживает CPU"]}'

# Ragas (нужен Ollama + загруженные модели)
uv run python evals/check_ollama.py
EVAL_CORPUS_ID=ml-corpus uv run --group eval python scripts/run_ragas_eval.py --all
# → таблица context_precision / context_recall по трём режимам, runs в MLflow
```

## E6 — Agent + MCP

```bash
# Поиск по корпусу
curl -N -X POST localhost:8004/v1/agent/run \
  -H 'Content-Type: application/json' \
  -d '{"query":"Найди в корпусе ml-corpus упоминания квантизации и сделай короткое summary"}'
# Поток SSE: plan → tool_call → tool_result → final

# Список корпусов
curl -N -X POST localhost:8004/v1/agent/run \
  -d '{"query":"Покажи доступные корпуса"}' -H 'Content-Type: application/json'

# Запуск бенчмарка через агента (публикует в Kafka)
curl -N -X POST localhost:8004/v1/agent/run \
  -d '{"query":"Запусти бенчмарк bge-m3 на батчах [1,8,32]"}' -H 'Content-Type: application/json'
sleep 30
docker exec orion-postgres psql -U orion -d orion -c \
  "SELECT model_name, batch_size, mean_ms, p95_ms FROM benchmark_results ORDER BY created_at DESC LIMIT 10;"
```

## E7 — Load testing + CI

```bash
make load-headless                            # 10 users × 2m, HTML в load_tests/reports/
open load_tests/reports/baseline.html

# Sustained 50 users × 5m
uv run --with locust locust -f load_tests/locustfile.py \
  --host http://localhost:8001 --users 50 --spawn-rate 10 \
  --run-time 5m --headless --html load_tests/reports/sustained.html

make lint && make test
```

В Grafana под нагрузкой видно: гистограмму `inference_batch_size`, p95 latency,
очередь батчера, hit-rate query-cache в Gateway.
