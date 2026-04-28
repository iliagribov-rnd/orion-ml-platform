import asyncio
import json
import uuid

import httpx
import structlog
from aiokafka import AIOKafkaConsumer
from aiokafka.errors import KafkaError
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from common.db import async_session_factory
from common.models import Chunk, Document, Task, TaskStatus
from common.settings import settings

logger = structlog.get_logger()

TOPIC = "tasks.embed"
DLQ_TOPIC = "tasks.embed.dlq"
GROUP_ID = "orchestrator-embed"
MAX_RETRIES = 3
CHUNK_SIZE = 800
CHUNK_OVERLAP = 80


def split_text(s: str) -> list[str]:
    chunks = []
    start = 0
    while start < len(s):
        end = start + CHUNK_SIZE
        chunks.append(s[start:end])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


async def embed_texts(texts: list[str]) -> list[list[float]]:
    async with httpx.AsyncClient(timeout=60.0, trust_env=False) as client:
        resp = await client.post(
            f"{str(settings.inference_base_url).rstrip('/')}/v1/embeddings",
            json={"model": "bge-m3", "input": texts},
        )
        resp.raise_for_status()
        data = resp.json()
        return [item["embedding"] for item in data["data"]]


async def process_message(message: dict) -> None:
    task_id = uuid.UUID(message["task_id"])
    document_id = uuid.UUID(message["document_id"])
    doc_text = message["text"]

    async with async_session_factory() as session:
        await _update_task_status(session, task_id, TaskStatus.processing)

        chunks = split_text(doc_text)
        vectors = await embed_texts(chunks)

        for idx, (chunk_text, vector) in enumerate(zip(chunks, vectors, strict=True)):
            chunk = Chunk(
                document_id=document_id,
                chunk_index=idx,
                text=chunk_text,
            )
            session.add(chunk)
            await session.flush()

            # Записываем вектор через сырой SQL — pgvector не поддерживается ORM напрямую
            vector_str = "[" + ",".join(str(v) for v in vector) + "]"
            await session.execute(
                text("UPDATE chunks SET embedding = :vec WHERE id = :id"),
                {"vec": vector_str, "id": str(chunk.id)},
            )

        await _update_document_status(session, document_id, TaskStatus.completed)
        await _update_task_status(session, task_id, TaskStatus.completed)
        await session.commit()

    logger.info("processed", document_id=str(document_id), chunks=len(chunks))


async def _update_task_status(
    session: AsyncSession, task_id: uuid.UUID, status: TaskStatus
) -> None:
    result = await session.execute(select(Task).where(Task.id == task_id))
    task = result.scalar_one_or_none()
    if task:
        task.status = status


async def _update_document_status(
    session: AsyncSession, document_id: uuid.UUID, status: TaskStatus
) -> None:
    result = await session.execute(select(Document).where(Document.id == document_id))
    doc = result.scalar_one_or_none()
    if doc:
        doc.status = status


async def mark_failed(message: dict, error: str) -> None:
    try:
        task_id = uuid.UUID(message["task_id"])
        document_id = uuid.UUID(message["document_id"])
    except (KeyError, ValueError):
        return
    async with async_session_factory() as session:
        await _update_document_status(session, document_id, TaskStatus.failed)
        result = await session.execute(select(Task).where(Task.id == task_id))
        task = result.scalar_one_or_none()
        if task:
            task.status = TaskStatus.failed
            task.error = error[:500]
        await session.commit()


async def run_consumer() -> None:
    consumer = AIOKafkaConsumer(
        TOPIC,
        bootstrap_servers=settings.kafka_bootstrap,
        group_id=GROUP_ID,
        value_deserializer=lambda v: json.loads(v.decode()),
        auto_offset_reset="earliest",
    )
    producer_for_dlq = None

    from aiokafka import AIOKafkaProducer

    producer_for_dlq = AIOKafkaProducer(bootstrap_servers=settings.kafka_bootstrap)

    await consumer.start()
    await producer_for_dlq.start()
    logger.info("consumer started", topic=TOPIC)

    try:
        async for msg in consumer:
            message = msg.value
            last_error = ""
            retries = 0
            while retries < MAX_RETRIES:
                try:
                    await process_message(message)
                    break
                except Exception as e:
                    retries += 1
                    last_error = str(e)
                    logger.warning(
                        "processing failed",
                        attempt=retries,
                        error=last_error,
                        document_id=message.get("document_id"),
                    )
                    if retries < MAX_RETRIES:
                        await asyncio.sleep(2**retries)
            else:
                logger.error("sending to DLQ", document_id=message.get("document_id"))
                await mark_failed(message, last_error)
                await producer_for_dlq.send(
                    DLQ_TOPIC, json.dumps(message).encode()
                )
    except KafkaError as e:
        logger.error("kafka error", error=str(e))
    finally:
        await consumer.stop()
        await producer_for_dlq.stop()
