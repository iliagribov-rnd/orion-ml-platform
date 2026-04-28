from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import structlog

from common import settings

logger = structlog.get_logger()


class EmbeddingBackend(ABC):
    @abstractmethod
    def encode(self, texts: list[str]) -> list[Sequence[float]]:
        pass


class SentenceTransformerBackend(EmbeddingBackend):
    model: object

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="mps")
        logger.info("sentence-transformers loaded", model=model_name)

    def encode(self, texts: list[str]) -> list[Sequence[float]]:
        from sentence_transformers import SentenceTransformer

        assert isinstance(self.model, SentenceTransformer)
        vectors = self.model.encode(texts, normalize_embeddings=True)
        return vectors.tolist()  # type: ignore[no-any-return]


class ONNXBackend(EmbeddingBackend):
    def __init__(
        self,
        model_path: str = "data/models/BAAI__bge-m3",
        use_coreml: bool = False,
    ) -> None:
        import onnxruntime as rt
        from transformers import AutoTokenizer

        providers = (
            ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            if use_coreml
            else ["CPUExecutionProvider"]
        )
        self._session = rt.InferenceSession(f"{model_path}/model.onnx", providers=providers)
        self._tokenizer = AutoTokenizer.from_pretrained(model_path)  # type: ignore[no-untyped-call]
        logger.info("onnx backend ready", model_path=model_path, use_coreml=use_coreml)

    def encode(self, texts: list[str]) -> list[Sequence[float]]:
        import numpy as np

        enc = self._tokenizer(
            texts, padding=True, truncation=True, max_length=512, return_tensors="np"
        )
        input_names = {i.name for i in self._session.get_inputs()}
        feed = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]}
        if "token_type_ids" in input_names:
            feed["token_type_ids"] = enc.get("token_type_ids", np.zeros_like(enc["input_ids"]))
        outputs = self._session.run(["last_hidden_state"], feed)
        # Mean pooling over token dimension, then L2-normalize.
        hidden = outputs[0]  # [batch, seq_len, hidden_dim]
        mask = enc["attention_mask"][..., np.newaxis]  # [batch, seq_len, 1]
        vectors = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.maximum(norms, 1e-9)
        return vectors.tolist()  # type: ignore[no-any-return]


class OllamaBackend(EmbeddingBackend):
    _client: object
    _model: str

    def __init__(self, model_name: str = "nomic-embed-text") -> None:
        import ollama

        self._client = ollama.Client(host=str(settings.ollama_base_url))
        self._model = model_name
        logger.info("ollama backend ready", model=model_name)

    def encode(self, texts: list[str]) -> list[Sequence[float]]:
        import ollama

        assert isinstance(self._client, ollama.Client)
        return [self._client.embeddings(model=self._model, prompt=t).embedding for t in texts]
