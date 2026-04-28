from __future__ import annotations

import structlog

logger = structlog.get_logger()


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3") -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name, device="mps")
        logger.info("cross-encoder loaded", model=model_name)

    def score(self, query: str, documents: list[str]) -> list[float]:
        pairs = [(query, doc) for doc in documents]
        scores = self._model.predict(pairs)
        return scores.tolist()
