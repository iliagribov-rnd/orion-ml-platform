import asyncio
import hashlib
import json
import uuid

import httpx
import structlog
from fastapi import APIRouter, Depends
from prometheus_client import Counter
from pydantic import BaseModel
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from common.db import get_session
from common.settings import settings
from gateway.ingest import get_redis

logger = structlog.get_logger()
router = APIRouter()

EMBEDDING_CACHE_TTL = 3600  # 1 час

embedding_cache_hits = Counter(
    "embedding_cache_hits_total", "Query embedding cache hits"
)
embedding_cache_misses = Counter(
    "embedding_cache_misses_total", "Query embedding cache misses"
)

RRF_K = 60
CANDIDATE_LIMIT = 50
RERANK_LIMIT = 20


class SearchMode:
    hybrid = "hybrid"
    vector = "vector"
    fulltext = "fulltext"


class SearchRequest(BaseModel):
    corpus_id: str
    query: str
    top_k: int = 10
    mode: str = SearchMode.hybrid


class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    score: float


class SearchResponse(BaseModel):
    results: list[SearchResult]


async def _get_corpus_uuid(session: AsyncSession, corpus_id: str) -> uuid.UUID | None:
    if len(corpus_id) == 36:
        try:
            return uuid.UUID(corpus_id)
        except ValueError:
            pass
    result = await session.execute(
        text("SELECT id FROM corpora WHERE name = :name"),
        {"name": corpus_id},
    )
    row = result.fetchone()
    return row[0] if row else None


async def _get_query_embedding(query: str, redis: Redis) -> list[float]:  # type: ignore[type-arg]
    cache_key = "emb:" + hashlib.sha256(f"bge-m3:{query}".encode()).hexdigest()

    cached = await redis.get(cache_key)
    if cached:
        embedding_cache_hits.inc()
        return json.loads(cached)

    embedding_cache_misses.inc()
    async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
        resp = await client.post(
            f"{str(settings.inference_base_url).rstrip('/')}/v1/embeddings",
            json={"model": "bge-m3", "input": [query]},
        )
        resp.raise_for_status()
        vector = resp.json()["data"][0]["embedding"]

    await redis.set(cache_key, json.dumps(vector), ex=EMBEDDING_CACHE_TTL)
    return vector


async def _rerank(query: str, documents: list[str]) -> list[float]:
    async with httpx.AsyncClient(timeout=60.0, trust_env=False) as client:
        resp = await client.post(
            f"{str(settings.inference_base_url).rstrip('/')}/v1/rerank",
            json={"query": query, "documents": documents},
        )
        resp.raise_for_status()
        return resp.json()["scores"]


async def _vector_search(
    session: AsyncSession, corpus_uuid: uuid.UUID, vector: list[float]
) -> list[tuple[str, str, str]]:
    vec_str = "[" + ",".join(str(v) for v in vector) + "]"
    rows = await session.execute(
        text("""
            SELECT c.id::text, c.document_id::text, c.text
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE d.corpus_id = :corpus_id
            ORDER BY c.embedding <=> :vec
            LIMIT :lim
        """),
        {"corpus_id": str(corpus_uuid), "vec": vec_str, "lim": CANDIDATE_LIMIT},
    )
    return rows.fetchall()


async def _fulltext_search(
    session: AsyncSession, corpus_uuid: uuid.UUID, query: str
) -> list[tuple[str, str, str]]:
    rows = await session.execute(
        text("""
            SELECT c.id::text, c.document_id::text, c.text
            FROM chunks c
            JOIN documents d ON c.document_id = d.id
            WHERE d.corpus_id = :corpus_id
              AND c.tsv @@ plainto_tsquery('russian', :query)
            ORDER BY ts_rank(c.tsv, plainto_tsquery('russian', :query)) DESC
            LIMIT :lim
        """),
        {"corpus_id": str(corpus_uuid), "query": query, "lim": CANDIDATE_LIMIT},
    )
    return rows.fetchall()


def _rrf(
    vec_rows: list[tuple[str, str, str]],
    ft_rows: list[tuple[str, str, str]],
) -> list[tuple[str, str, str, float]]:
    scores: dict[str, float] = {}
    texts: dict[str, str] = {}
    doc_ids: dict[str, str] = {}

    for rank, (chunk_id, doc_id, chunk_text) in enumerate(vec_rows, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        texts[chunk_id] = chunk_text
        doc_ids[chunk_id] = doc_id

    for rank, (chunk_id, doc_id, chunk_text) in enumerate(ft_rows, start=1):
        scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        texts[chunk_id] = chunk_text
        doc_ids[chunk_id] = doc_id

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(cid, doc_ids[cid], texts[cid], sc) for cid, sc in ranked]


@router.post("/v1/search", response_model=SearchResponse)
async def search(
    req: SearchRequest,
    session: AsyncSession = Depends(get_session),
    redis: Redis = Depends(get_redis),  # type: ignore[type-arg]
) -> SearchResponse:
    corpus_uuid = await _get_corpus_uuid(session, req.corpus_id)
    if corpus_uuid is None:
        return SearchResponse(results=[])

    vector = await _get_query_embedding(req.query, redis)

    if req.mode == SearchMode.vector:
        vec_rows = await _vector_search(session, corpus_uuid, vector)
        candidates = [(r[0], r[1], r[2], 0.0) for r in vec_rows][:RERANK_LIMIT]
    elif req.mode == SearchMode.fulltext:
        ft_rows = await _fulltext_search(session, corpus_uuid, req.query)
        candidates = [(r[0], r[1], r[2], 0.0) for r in ft_rows][:RERANK_LIMIT]
    else:
        vec_rows, ft_rows = await asyncio.gather(
            _vector_search(session, corpus_uuid, vector),
            _fulltext_search(session, corpus_uuid, req.query),
        )
        candidates = _rrf(vec_rows, ft_rows)[:RERANK_LIMIT]

    if not candidates:
        return SearchResponse(results=[])

    chunk_ids = [c[0] for c in candidates]
    doc_ids = [c[1] for c in candidates]
    texts = [c[2] for c in candidates]

    scores = await _rerank(req.query, texts)

    reranked = sorted(
        zip(chunk_ids, doc_ids, texts, scores, strict=True),
        key=lambda x: x[3],
        reverse=True,
    )

    return SearchResponse(
        results=[
            SearchResult(chunk_id=cid, document_id=did, text=t, score=s)
            for cid, did, t, s in reranked[: req.top_k]
        ]
    )
