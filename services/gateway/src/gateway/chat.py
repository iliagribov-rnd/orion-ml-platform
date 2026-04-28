"""OpenAI-compatible /v1/chat/completions proxy to Ollama.

Ollama сам предоставляет OpenAI-совместимый эндпоинт `/v1/chat/completions`,
поэтому здесь — тонкий прокси с поддержкой стриминга. Это позволяет агентам
ходить через Gateway (учёт, метрики, единая точка входа), а не напрямую в Ollama.
"""

from collections.abc import AsyncIterator

import httpx
import structlog
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from prometheus_client import Counter

from common.settings import settings

logger = structlog.get_logger()
router = APIRouter()

chat_requests = Counter(
    "gateway_chat_requests_total", "Chat completions requests", ["model", "stream"]
)


def _ollama_base() -> str:
    return str(settings.ollama_base_url).rstrip("/")


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: Request) -> StreamingResponse | dict:
    body = await request.json()
    model = body.get("model", "qwen2.5:7b")
    stream = bool(body.get("stream", False))
    chat_requests.labels(model=model, stream=str(stream)).inc()

    target = f"{_ollama_base()}/v1/chat/completions"

    if not stream:
        async with httpx.AsyncClient(timeout=300.0, trust_env=False) as client:
            resp = await client.post(target, json=body)
            return resp.json()

    async def proxy_stream() -> AsyncIterator[bytes]:
        async with (
            httpx.AsyncClient(timeout=None, trust_env=False) as client,
            client.stream("POST", target, json=body) as resp,
        ):
            async for chunk in resp.aiter_raw():
                yield chunk

    return StreamingResponse(proxy_stream(), media_type="text/event-stream")
