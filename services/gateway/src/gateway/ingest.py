import hashlib
import json
import uuid
from collections.abc import AsyncIterator

import structlog
from aiokafka import AIOKafkaProducer
from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from common.db import async_session_factory, get_session
from common.models import Corpus, Document, Task, TaskStatus

logger = structlog.get_logger()
router = APIRouter()

KAFKA_TOPIC = "tasks.embed"
IDEMPOTENCY_TTL = 86400  # 24 часа


class IngestDocument(BaseModel):
    uri: str
    text: str


class IngestRequest(BaseModel):
    documents: list[IngestDocument]


class IngestResponse(BaseModel):
    task_id: str
    accepted: int
    skipped: int


async def get_redis() -> AsyncIterator[Redis]:  # type: ignore[type-arg]
    from common.settings import settings

    r = Redis.from_url(str(settings.redis_url))
    try:
        yield r
    finally:
        await r.aclose()


async def get_producer() -> AsyncIterator[AIOKafkaProducer]:
    from common.settings import settings

    producer = AIOKafkaProducer(bootstrap_servers=settings.kafka_bootstrap)
    await producer.start()
    try:
        yield producer
    finally:
        await producer.stop()


@router.post("/v1/corpora/{corpus_id}/ingest", response_model=IngestResponse)
async def ingest(
    corpus_id: str,
    req: IngestRequest,
    session: AsyncSession = Depends(get_session),
    redis: Redis = Depends(get_redis),  # type: ignore[type-arg]
    producer: AIOKafkaProducer = Depends(get_producer),
) -> IngestResponse:
    # Ищем корпус по UUID или по имени, иначе создаём
    corpus: Corpus | None = None
    try:
        corpus_uuid = uuid.UUID(corpus_id)
    except ValueError:
        corpus_uuid = None
    if corpus_uuid is not None:
        corpus = await session.get(Corpus, corpus_uuid)
    if corpus is None:
        result = await session.execute(select(Corpus).where(Corpus.name == corpus_id))
        corpus = result.scalar_one_or_none()
    if corpus is None:
        corpus = Corpus(id=uuid.uuid4(), name=corpus_id)
        session.add(corpus)
        await session.flush()

    task = Task(type="embed", payload={"corpus_id": str(corpus.id)})
    session.add(task)
    await session.flush()

    accepted = 0
    skipped = 0

    for doc in req.documents:
        content_hash = hashlib.sha256(doc.text.encode()).hexdigest()
        redis_key = f"doc:{corpus_id}:{content_hash}"

        # idempotency check — SETNX возвращает True если ключ был создан
        is_new = await redis.set(redis_key, "1", nx=True, ex=IDEMPOTENCY_TTL)
        if not is_new:
            skipped += 1
            continue

        document = Document(
            corpus_id=corpus.id,
            source_uri=doc.uri,
            content_hash=content_hash,
            status=TaskStatus.queued,
        )
        session.add(document)
        await session.flush()

        message = {
            "task_id": str(task.id),
            "document_id": str(document.id),
            "text": doc.text,
        }
        await producer.send(KAFKA_TOPIC, json.dumps(message).encode())
        accepted += 1

    await session.commit()
    logger.info("ingest", corpus_id=corpus_id, accepted=accepted, skipped=skipped)
    return IngestResponse(task_id=str(task.id), accepted=accepted, skipped=skipped)


@router.get("/v1/tasks/{task_id}/events")
async def task_events(task_id: str) -> StreamingResponse:
    async def event_stream() -> AsyncIterator[str]:
        import asyncio

        task_uuid = uuid.UUID(task_id)
        while True:
            # Короткая сессия на каждую итерацию: не держим коннект из пула в SSE.
            async with async_session_factory() as session:
                result = await session.execute(select(Task).where(Task.id == task_uuid))
                task = result.scalar_one_or_none()

            if task is None:
                yield 'data: {"error": "task not found"}\n\n'
                return

            yield f'data: {{"status": "{task.status.value}"}}\n\n'

            if task.status in (TaskStatus.completed, TaskStatus.failed):
                return

            await asyncio.sleep(0.5)

    return StreamingResponse(event_stream(), media_type="text/event-stream")
