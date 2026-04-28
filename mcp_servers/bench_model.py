"""MCP tool: bench_model — submits a benchmark task to Kafka tasks.benchmark.

Регистрируется в едином FastMCP-сервере (см. mcp_servers/server.py).
"""

import json
import uuid

from aiokafka import AIOKafkaProducer
from mcp.server.fastmcp import FastMCP

from common.settings import settings

BENCHMARK_TOPIC = "tasks.benchmark"


def register(mcp: FastMCP) -> None:
    @mcp.tool()
    async def bench_model(
        model_name: str,
        backend: str = "sentence_transformers",
        batch_sizes: list[int] | None = None,
    ) -> str:
        """Submit a benchmark task and return its task_id. Results are stored in Postgres."""
        if batch_sizes is None:
            batch_sizes = [1, 8, 32]
        task_id = str(uuid.uuid4())
        message = {
            "task_id": task_id,
            "model_name": model_name,
            "backend": backend,
            "batch_sizes": batch_sizes,
        }
        producer = AIOKafkaProducer(bootstrap_servers=settings.kafka_bootstrap)
        await producer.start()
        try:
            await producer.send(BENCHMARK_TOPIC, json.dumps(message).encode())
            await producer.flush()
        finally:
            await producer.stop()
        return f"Benchmark task submitted. task_id={task_id}"
