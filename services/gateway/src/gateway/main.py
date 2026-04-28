from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from common import setup_logging, setup_otel
from gateway.chat import router as chat_router
from gateway.ingest import router as ingest_router
from gateway.search import router as search_router

SERVICE_NAME = "gateway"

logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    setup_logging(SERVICE_NAME)
    setup_otel(SERVICE_NAME)
    logger.info("starting")
    yield
    logger.info("shutting down")


app = FastAPI(title="Orion Gateway", lifespan=lifespan)
Instrumentator().instrument(app).expose(app, endpoint="/metrics")
app.include_router(ingest_router)
app.include_router(search_router)
app.include_router(chat_router)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz() -> dict[str, str]:
    return {"status": "ok"}
