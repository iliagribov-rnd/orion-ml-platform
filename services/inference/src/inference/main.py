import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI, HTTPException
from prometheus_fastapi_instrumentator import Instrumentator
from pydantic import BaseModel

from common import settings, setup_logging, setup_otel
from inference.batcher import EmbeddingBatcher
from inference.embeddings import OllamaBackend, SentenceTransformerBackend
from inference.reranker import CrossEncoderReranker

SERVICE_NAME = "inference"

logger = structlog.get_logger()
batcher: EmbeddingBatcher | None = None
reranker: CrossEncoderReranker | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    global batcher, reranker
    setup_logging(SERVICE_NAME)
    setup_otel(SERVICE_NAME)

    backend: SentenceTransformerBackend | OllamaBackend = (
        OllamaBackend() if settings.environment == "ollama" else SentenceTransformerBackend()
    )
    batcher = EmbeddingBatcher(backend)
    batcher.start()

    reranker = CrossEncoderReranker()

    logger.info("starting", backend=type(backend).__name__)

    yield

    batcher.stop()
    logger.info("shutting down")


app = FastAPI(title="Orion Inference", lifespan=lifespan)
Instrumentator().instrument(app).expose(app, endpoint="/metrics")


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz() -> dict[str, str]:
    return {"status": "ok"}


class EmbeddingRequest(BaseModel):
    model: str
    input: list[str] | str


class EmbeddingData(BaseModel):
    object: str = "embedding"
    index: int
    embedding: list[float]


class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: list[EmbeddingData]
    model: str


@app.post("/v1/embeddings", response_model=EmbeddingResponse)
async def create_embeddings(req: EmbeddingRequest) -> EmbeddingResponse:
    if batcher is None:
        raise HTTPException(status_code=503, detail="batcher not ready")

    texts = [req.input] if isinstance(req.input, str) else req.input
    vectors = await batcher.embed(texts)

    return EmbeddingResponse(
        model=req.model,
        data=[EmbeddingData(index=i, embedding=list(v)) for i, v in enumerate(vectors)],
    )


class RerankRequest(BaseModel):
    query: str
    documents: list[str]


class RerankResponse(BaseModel):
    scores: list[float]


@app.post("/v1/rerank", response_model=RerankResponse)
async def rerank(req: RerankRequest) -> RerankResponse:
    if reranker is None:
        raise HTTPException(status_code=503, detail="reranker not ready")

    scores = await asyncio.to_thread(reranker.score, req.query, req.documents)
    return RerankResponse(scores=scores)
