import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from common import setup_logging, setup_otel
from orchestrator.benchmark import run_benchmark_consumer
from orchestrator.consumer import run_consumer

SERVICE_NAME = "orchestrator"

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    setup_logging(SERVICE_NAME)
    setup_otel(SERVICE_NAME)
    logger.info("starting")
    embed_task = asyncio.create_task(run_consumer())
    bench_task = asyncio.create_task(run_benchmark_consumer())
    yield
    embed_task.cancel()
    bench_task.cancel()
    logger.info("shutting down")


app = FastAPI(title="Orion Orchestrator", lifespan=lifespan)
Instrumentator().instrument(app).expose(app, endpoint="/metrics")


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz() -> dict[str, str]:
    return {"status": "ok"}
