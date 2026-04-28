"""
Ragas evaluation script for hybrid search.

Usage:
    uv run --group eval python scripts/run_ragas_eval.py
    uv run --group eval python scripts/run_ragas_eval.py --mode vector
    uv run --group eval python scripts/run_ragas_eval.py --mode fulltext
    uv run --group eval python scripts/run_ragas_eval.py --all   # все 3 режима
"""

import argparse
import os

os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
os.environ.setdefault("OLLAMA_HOST", "http://localhost:11434")

from pathlib import Path

import httpx
import mlflow
import pandas as pd
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import LLMContextPrecisionWithReference, LLMContextRecall
from ragas.testset import TestsetGenerator
from ragas.testset.graph import KnowledgeGraph, Node, NodeType

GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8001")
CORPUS_ID = os.getenv("EVAL_CORPUS_ID", "test-corpus")
TOP_K = 5
TESTSET_SIZE = 20
TESTSET_CACHE = Path(__file__).parent.parent / "evals" / "testset_generated.json"


def get_llm(model: str = "llama3.2:3b") -> LangchainLLMWrapper:
    from langchain_ollama import ChatOllama

    return LangchainLLMWrapper(ChatOllama(model=model, temperature=0))


def fetch_corpus_chunks() -> list[str]:
    """Забирает все чанки корпуса напрямую из /v1/search по широкому запросу."""
    seen: set[str] = set()
    chunks: list[str] = []
    queries = [
        "нейронные сети модели инференс",
        "квантизация оптимизация весов",
        "ONNX Runtime бэкенды платформы",
        "машинное обучение алгоритмы данные",
    ]
    for q in queries:
        resp = httpx.post(
            f"{GATEWAY_URL}/v1/search",
            json={"corpus_id": CORPUS_ID, "query": q, "top_k": 20, "mode": "vector"},
            timeout=60.0,
        )
        resp.raise_for_status()
        for r in resp.json()["results"]:
            if r["chunk_id"] not in seen:
                seen.add(r["chunk_id"])
                chunks.append(r["text"])
    return chunks


def generate_testset(llm: LangchainLLMWrapper) -> list[dict]:
    if TESTSET_CACHE.exists():
        import json
        print("Загружаю кешированный testset...")
        with open(TESTSET_CACHE) as f:
            return json.load(f)

    print("Генерирую testset из корпуса...")
    chunks = fetch_corpus_chunks()

    kg = KnowledgeGraph()
    for i, text in enumerate(chunks):
        kg.nodes.append(Node(id=str(i), type=NodeType.CHUNK, properties={"page_content": text}))

    generator = TestsetGenerator(llm=llm, knowledge_graph=kg)
    testset = generator.generate(testset_size=TESTSET_SIZE)

    rows = [
        {
            "question": s.user_input,
            "ground_truth": s.reference,
            "reference_contexts": s.reference_contexts or [],
        }
        for s in testset.samples
    ]

    import json
    TESTSET_CACHE.parent.mkdir(exist_ok=True)
    with open(TESTSET_CACHE, "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print(f"Testset сохранён в {TESTSET_CACHE}")
    return rows


def retrieve(query: str, mode: str) -> list[str]:
    resp = httpx.post(
        f"{GATEWAY_URL}/v1/search",
        json={"corpus_id": CORPUS_ID, "query": query, "top_k": TOP_K, "mode": mode},
        timeout=60.0,
    )
    resp.raise_for_status()
    return [r["text"] for r in resp.json()["results"]]


def build_dataset(testset: list[dict], mode: str) -> EvaluationDataset:
    samples = []
    for item in testset:
        contexts = retrieve(item["question"], mode)
        samples.append(
            SingleTurnSample(
                user_input=item["question"],
                retrieved_contexts=contexts,
                reference_contexts=item.get("reference_contexts") or [],
                response=item["ground_truth"],
            )
        )
    return EvaluationDataset(samples=samples)


def run_eval(mode: str, testset: list[dict], llm: LangchainLLMWrapper) -> dict[str, float]:
    print(f"\n=== mode: {mode} ===")
    dataset = build_dataset(testset, mode)

    metrics = [
        LLMContextPrecisionWithReference(llm=llm),
        LLMContextRecall(llm=llm),
    ]

    result = evaluate(dataset=dataset, metrics=metrics)
    scores = {
        "context_precision": float(result["LLMContextPrecisionWithReference"]),
        "context_recall": float(result["LLMContextRecall"]),
    }

    with mlflow.start_run(run_name=f"search_{mode}"):
        mlflow.log_param("mode", mode)
        mlflow.log_param("top_k", TOP_K)
        mlflow.log_param("corpus_id", CORPUS_ID)
        mlflow.log_param("n_questions", len(testset))
        mlflow.log_metrics(scores)

    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["vector", "fulltext", "hybrid"], default="hybrid")
    parser.add_argument("--all", action="store_true", help="Run all 3 modes")
    args = parser.parse_args()

    mlflow.set_experiment("orion-search-eval")

    gen_llm = get_llm("mistral:7b")   # генерация testset — нужна модель побольше
    eval_llm = get_llm("llama3.2:3b") # eval — достаточно маленькой
    testset = generate_testset(gen_llm)

    modes = ["vector", "fulltext", "hybrid"] if args.all else [args.mode]
    results = {}
    for mode in modes:
        results[mode] = run_eval(mode, testset, eval_llm)

    rows = [{"mode": m, **scores} for m, scores in results.items()]
    df = pd.DataFrame(rows).set_index("mode")
    print("\n=== Results ===")
    print(df.to_markdown())


if __name__ == "__main__":
    main()
