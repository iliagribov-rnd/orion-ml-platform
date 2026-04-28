"""Benchmark consumer: consumes tasks.benchmark, hits Inference, writes BenchmarkResult.

Учебная реализация: гоняет N запросов через `/v1/embeddings` для разных batch_size,
считает mean/p95 latency, записывает в БД. Не запускает локально модели — просто
измеряет latency end-to-end через сервис, как видит пользователь.
"""

import json
import statistics
import time
import uuid

import httpx
import structlog
from aiokafka import AIOKafkaConsumer

from common.db import async_session_factory
from common.models import BenchmarkResult
from common.settings import settings

logger = structlog.get_logger()

BENCHMARK_TOPIC = "tasks.benchmark"
GROUP_ID = "orchestrator-benchmark"
RUNS_PER_BATCH = 10
SAMPLE_TEXT = "Машинное обучение — это подраздел искусственного интеллекта."


async def _run_one(
    client: httpx.AsyncClient, model: str, batch_size: int
) -> tuple[float, float, float]:
    url = f"{str(settings.inference_base_url).rstrip('/')}/v1/embeddings"
    texts = [SAMPLE_TEXT] * batch_size
    latencies = []
    # warmup
    await client.post(url, json={"model": model, "input": texts})
    for _ in range(RUNS_PER_BATCH):
        t0 = time.perf_counter()
        resp = await client.post(url, json={"model": model, "input": texts})
        resp.raise_for_status()
        latencies.append((time.perf_counter() - t0) * 1000)
    sorted_lat = sorted(latencies)
    mean_ms = statistics.mean(latencies)
    p95_ms = sorted_lat[int(len(sorted_lat) * 0.95)]
    throughput = batch_size / (mean_ms / 1000)
    return mean_ms, p95_ms, throughput


async def process_benchmark(message: dict) -> None:
    task_id = uuid.UUID(message["task_id"])
    model_name = message["model_name"]
    backend = message.get("backend", "sentence_transformers")
    batch_sizes = message.get("batch_sizes", [1, 8, 32])

    logger.info("benchmark start", task_id=str(task_id), model=model_name, backend=backend)

    async with httpx.AsyncClient(timeout=120.0, trust_env=False) as client:
        rows = []
        for bs in batch_sizes:
            mean_ms, p95_ms, throughput = await _run_one(client, model_name, bs)
            rows.append(
                BenchmarkResult(
                    task_id=task_id,
                    model_name=model_name,
                    backend=backend,
                    batch_size=bs,
                    mean_ms=mean_ms,
                    p95_ms=p95_ms,
                    throughput=throughput,
                )
            )

    async with async_session_factory() as session:
        session.add_all(rows)
        await session.commit()

    logger.info("benchmark done", task_id=str(task_id), batches=len(rows))


async def run_benchmark_consumer() -> None:
    consumer = AIOKafkaConsumer(
        BENCHMARK_TOPIC,
        bootstrap_servers=settings.kafka_bootstrap,
        group_id=GROUP_ID,
        value_deserializer=lambda v: json.loads(v.decode()),
        auto_offset_reset="earliest",
    )
    await consumer.start()
    logger.info("benchmark consumer started", topic=BENCHMARK_TOPIC)
    try:
        async for msg in consumer:
            try:
                await process_benchmark(msg.value)
            except Exception as e:
                logger.error("benchmark failed", error=str(e))
    finally:
        await consumer.stop()
