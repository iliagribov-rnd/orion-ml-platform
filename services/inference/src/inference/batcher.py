import asyncio
from collections.abc import Sequence

import structlog

from inference.embeddings import EmbeddingBackend

logger = structlog.get_logger()


class BatchRequest:
    def __init__(self, texts: list[str]) -> None:
        self.texts: list[str] = texts
        self.future: asyncio.Future[list[Sequence[float]]] = (
            asyncio.get_event_loop().create_future()
        )


class EmbeddingBatcher:
    def __init__(self, backend: EmbeddingBackend, window_ms: int = 50, max_batch: int = 64) -> None:
        self._backend: EmbeddingBackend = backend
        self._window: float = window_ms / 1000
        self._max_batch: int = max_batch
        self._queue: asyncio.Queue[BatchRequest] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    def stop(self) -> None:
        if self._task:
            self._task.cancel()

    async def embed(self, texts: list[str]) -> list[Sequence[float]]:
        req = BatchRequest(texts)
        await self._queue.put(req)
        return await req.future

    async def _loop(self) -> None:
        while True:
            # Wait for at least one request.
            first = await self._queue.get()
            batch = [first]

            # Collect more requests during the window.
            deadline = asyncio.get_event_loop().time() + self._window
            while len(batch) < self._max_batch:
                timeout = deadline - asyncio.get_event_loop().time()
                if timeout <= 0:
                    break
                try:
                    req = await asyncio.wait_for(self._queue.get(), timeout=timeout)
                    batch.append(req)
                except TimeoutError:
                    break

            # Flatten all texts, run backend once, split results back.
            all_texts = [t for req in batch for t in req.texts]
            counts = [len(req.texts) for req in batch]

            logger.debug("running batch", size=len(batch), total_texts=len(all_texts))

            try:
                all_vectors = await asyncio.to_thread(self._backend.encode, all_texts)
                idx = 0
                for req, count in zip(batch, counts, strict=True):
                    req.future.set_result(all_vectors[idx : idx + count])
                    idx += count
            except Exception as e:
                for req in batch:
                    req.future.set_exception(e)
