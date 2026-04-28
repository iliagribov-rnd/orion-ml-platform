"""Orion load tests — три класса пользователей с весами 70/20/10.

Запуск (web UI на :8089):
    uv run --with locust locust -f load_tests/locustfile.py --host http://localhost:8001

Headless (10 RPS на 2 минуты):
    uv run --with locust locust -f load_tests/locustfile.py \
        --host http://localhost:8001 --users 10 --spawn-rate 5 \
        --run-time 2m --headless --html load_tests/reports/baseline.html
"""

import random

from locust import HttpUser, between, task

EMBED_TEXTS = [
    "Машинное обучение — это подраздел искусственного интеллекта.",
    "ONNX Runtime accelerates model inference across platforms.",
    "Векторные базы данных используются для семантического поиска.",
    "FastAPI is a modern web framework for Python APIs.",
    "Квантизация снижает размер модели и ускоряет инференс.",
]

SEARCH_QUERIES = [
    "как работает квантизация",
    "что такое трансформер",
    "ONNX Runtime бэкенды",
    "векторные базы данных",
    "механизм внимания",
    "градиентный бустинг",
]

AGENT_QUERIES = [
    "Найди в корпусе ml-corpus упоминания батчинга и сделай summary",
    "Покажи доступные корпуса",
    "Объясни что такое квантизация по материалам корпуса ml-corpus",
]


class EmbeddingsUser(HttpUser):
    weight = 7
    wait_time = between(0.1, 0.5)

    @task
    def embed(self) -> None:
        n = random.randint(1, 4)
        texts = random.sample(EMBED_TEXTS, k=min(n, len(EMBED_TEXTS)))
        # Inference сервис на :8002, отдельный port — используем как абсолютный URL.
        self.client.post(
            "http://localhost:8002/v1/embeddings",
            json={"model": "bge-m3", "input": texts},
            name="POST /v1/embeddings",
        )


class SearchUser(HttpUser):
    weight = 2
    wait_time = between(0.5, 1.5)

    @task
    def search(self) -> None:
        self.client.post(
            "/v1/search",
            json={
                "corpus_id": "ml-corpus",
                "query": random.choice(SEARCH_QUERIES),
                "top_k": 5,
                "mode": "hybrid",
            },
            name="POST /v1/search",
        )


class AgentUser(HttpUser):
    weight = 1
    wait_time = between(5, 10)

    @task
    def agent_run(self) -> None:
        # Agent на :8004, отдельный сервис.
        self.client.post(
            "http://localhost:8004/v1/agent/run",
            json={"query": random.choice(AGENT_QUERIES)},
            name="POST /v1/agent/run",
            timeout=120,
        )
